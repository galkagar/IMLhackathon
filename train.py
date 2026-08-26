import copy
import json
import math

import re
from pathlib import Path

import joblib
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from base_model import ImageNetSubset
from model import ModelArchitecture

DATA_ROOT = Path("../../dataset")
OUTPUT = Path("weights.joblib")
AUG_ROOT = DATA_ROOT / "augmentations"
HISTORY_OUTPUT = Path("history.json")
STRESS_TYPES = ("black_white", "color_jitter", "salt_pepper")
from torchvision import transforms

NUM_WORKERS = 6

IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_CLASSES = 20
EPOCHS = 70
LR = 1e-3
VAL_FRACTION = 0.1
SPLIT_SEED = 42
USE_JSD = True
LAMBDA_JSD = 12.0
JSD_BATCH_SIZE = 16

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

TRAIN_TRANSFORM = transforms.Compose([
    transforms.RandomResizedCrop(IMAGE_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.AugMix(
        severity=3,
        mixture_width=3,
        chain_depth=-1,
        alpha=1.0,
        all_ops=True,
    ),
    transforms.RandomGrayscale(p=0.25),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

VAL_TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

FINALIZE = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

AUGMIX = transforms.AugMix(
    severity=3,
    mixture_width=3,
    chain_depth=-1,
    alpha=1.0,
    all_ops=True,
)

AUG = transforms.Compose([
    AUGMIX,
    transforms.RandomGrayscale(p=0.25),
])


GEOMETRIC = transforms.Compose([
    transforms.RandomResizedCrop(IMAGE_SIZE),
    transforms.RandomHorizontalFlip(),
])

class AugMixTripleDataset(Dataset):
    """
    Returns (clean, augmix_view_1, augmix_view_2, label) per item.

    Wraps an ImageNetSubset constructed with transform=None, so __getitem__
    hands back a raw PIL image that this class can branch three ways.
    """

    def __init__(self, base: Dataset):
        self.base = base

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx):
        image, label = self.base[idx]

        # One shared crop/flip, then two independent AugMix draws.
        image = GEOMETRIC(image)

        return (
            FINALIZE(image),
            FINALIZE(AUG(image)),
            FINALIZE(AUG(image)),
            label,
        )


def jensen_shannon(
        log_p_clean: torch.Tensor,
        log_p_aug1: torch.Tensor,
        log_p_aug2: torch.Tensor,
) -> torch.Tensor:
    """
    Three-way JS divergence, computed entirely in log space.

        M = (p_clean + p_aug1 + p_aug2) / 3
        JS = [ KL(p_clean||M) + KL(p_aug1||M) + KL(p_aug2||M) ] / 3

    The mixture is the one place that genuinely needs an addition of
    probabilities, which would normally mean leaving log space. logsumexp
    does it without ever materializing the probabilities:

        log M = logsumexp(log p_i) - log 3

    Note F.kl_div(input, target) computes KL(target || exp(input)), so
    log_m goes in the INPUT slot to get KL(p_i || M).
    """
    stacked = torch.stack([log_p_clean, log_p_aug1, log_p_aug2])
    log_m = torch.logsumexp(stacked, dim=0) - math.log(3.0)

    return (
            F.kl_div(log_m, log_p_clean, reduction="batchmean", log_target=True)
            + F.kl_div(log_m, log_p_aug1, reduction="batchmean", log_target=True)
            + F.kl_div(log_m, log_p_aug2, reduction="batchmean", log_target=True)
    ) / 3.0

def load_datasets(
        data_root: Path,
        batch_size: int = BATCH_SIZE,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Build the train and validation DataLoaders.

    Args:
        data_root: folder containing data_root/train/<class>/*.jpg and
            data_root/validation/<class>/*.jpg
        batch_size: batch size for the training loader (val loader can use
            a larger fixed batch size since no gradients are tracked)

    Returns:
        (train_loader, val_loader)
    """
    # Same folder, two different transforms.
    train_full = ImageNetSubset(data_root, split="train", transform=TRAIN_TRANSFORM)
    val_full = ImageNetSubset(data_root, split="train", transform=VAL_TRANSFORM)

    n = len(train_full)
    generator = torch.Generator().manual_seed(SPLIT_SEED)
    perm = torch.randperm(n, generator=generator).tolist()

    n_val = int(n * VAL_FRACTION)
    val_indices = perm[:n_val]
    train_indices = perm[n_val:]

    probe_indices = train_indices[:len(val_indices)]  # same size as val
    probe_dataset = Subset(val_full, probe_indices)  # note: val_full = clean transform
    probe_loader = DataLoader(probe_dataset, batch_size=64, shuffle=False, num_workers=NUM_WORKERS, persistent_workers=True,)

    train_dataset = Subset(train_full, train_indices)
    val_dataset = Subset(val_full, val_indices)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=NUM_WORKERS, persistent_workers=True,)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=NUM_WORKERS, persistent_workers=True,)

    return train_loader, val_loader, probe_loader


def load_datasets_jsd(
        data_root,
        batch_size: int = JSD_BATCH_SIZE,
        val_fraction: float = 0.1,
        split_seed: int = 42,
        val_transform=None,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Same split logic as load_datasets, but the training loader yields
    triples. Uses the identical split_seed so the validation set is
    unchanged and the two runs stay comparable.
    """
    raw = ImageNetSubset(data_root, split="train", transform=None)
    val_full = ImageNetSubset(data_root, split="train", transform=val_transform)

    n = len(raw)
    generator = torch.Generator().manual_seed(split_seed)
    perm = torch.randperm(n, generator=generator).tolist()

    n_val = int(n * val_fraction)
    val_indices = perm[:n_val]
    train_indices = perm[n_val:]

    probe_indices = train_indices[:n_val]
    probe_loader = DataLoader(
        Subset(val_full, probe_indices), batch_size=64, shuffle=False, num_workers=NUM_WORKERS, persistent_workers=True,
    )

    train_dataset = AugMixTripleDataset(Subset(raw, train_indices))
    val_dataset = Subset(val_full, val_indices)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=NUM_WORKERS, persistent_workers=True, )
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=NUM_WORKERS, persistent_workers=True,)

    return train_loader, val_loader, probe_loader

def source_stem(augmented_filename: str, aug_type: str) -> str:
    """
    Recover the original training image's stem from an augmented filename.

        01_hf0007_aa2d1d4962c4ca4845eb_black_white.jpg
        ->  hf0007_aa2d1d4962c4ca4845eb

    Strips the leading NN_ index and the trailing _<aug_type> suffix.
    """
    stem = Path(augmented_filename).stem
    stem = re.sub(r"^\d+_", "", stem)  # drop "01_"
    suffix = f"_{aug_type}"
    if stem.endswith(suffix):
        stem = stem[: -len(suffix)]  # drop "_black_white"
    return stem

def training_stems(train_loader: DataLoader) -> set[str]:
    ds = train_loader.dataset
    if isinstance(ds, AugMixTripleDataset):
        ds = ds.base           # -> Subset
    base = ds.dataset          # -> ImageNetSubset
    return {Path(base.samples[i][0]).stem for i in ds.indices}


def load_stress_loaders(
        aug_root: Path = AUG_ROOT,
        aug_types: tuple[str, ...] = STRESS_TYPES,
        batch_size: int = 64,
) -> dict[str, DataLoader]:
    """
    Build one evaluation DataLoader per corruption folder.

    These are for MEASUREMENT only — never train on a corruption type you
    intend to use as a robustness benchmark, or the number means nothing.
    """
    loaders: dict[str, DataLoader] = {}

    for aug_type in aug_types:
        folder = aug_root / aug_type
        if not folder.is_dir():
            print(f"[stress] skipping missing folder: {folder}")
            continue

        dataset = ImageNetSubset(aug_root, split=aug_type, transform=VAL_TRANSFORM)
        loaders[aug_type] = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    return loaders


def report_overlap(
        stress_loaders: dict[str, DataLoader],
        train_stems: set[str],
) -> None:
    """
    How many stress images were derived from images the model trained on.

    These corruption folders are generated from the train split, so some of
    their sources sit in your training set. Those samples inflate the stress
    score. Reporting the fraction keeps you honest about it.

    train_stems: {Path(p).stem for p, _ in <your training Subset's samples>}
    """
    for aug_type, loader in stress_loaders.items():
        samples = loader.dataset.samples
        seen = sum(
            1 for path, _ in samples
            if source_stem(Path(path).name, aug_type) in train_stems
        )
        total = len(samples)
        print(f"[stress] {aug_type}: {seen}/{total} sources were in training "
              f"({seen / total:.0%} optimistic)")


def evaluate_all(
        model: torch.nn.Module,
        val_loader: DataLoader,
        stress_loaders: dict[str, DataLoader],
        evaluate_fn,
        device: torch.device,
) -> dict[str, float]:
    """
    Clean accuracy plus one number per corruption type.

    `evaluate_fn` is your existing evaluate(model, loader, device).

    The gap between clean and stress accuracy is your robustness measure —
    and since the graded test set is half out-of-distribution, closing that
    gap is worth as much as raising the clean number.
    """
    results = {"clean": evaluate_fn(model, val_loader, device)}

    for aug_type, loader in stress_loaders.items():
        results[aug_type] = evaluate_fn(model, loader, device)

    print("\n--- accuracy ---")
    for name, acc in results.items():
        gap = ""
        if name != "clean":
            gap = f"  (gap {results['clean'] - acc:+.4f})"
        print(f"  {name:<14} {acc:.4f}{gap}")

    stress_only = [v for k, v in results.items() if k != "clean"]
    if stress_only:
        mean_stress = sum(stress_only) / len(stress_only)
        # Rough proxy for the graded score: test set is evenly split between
        # in-domain and out-of-domain samples.
        print(f"  {'mean stress':<14} {mean_stress:.4f}")
        print(f"  {'~final score':<14} {0.5 * results['clean'] + 0.5 * mean_stress:.4f}")

    return results

def train_one_epoch(
        model: nn.Module,
        loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        device: torch.device,
) -> tuple[float, list[float]]:
    """
    Run one full pass over the training data, updating model weights.

    Args:
        model: the network being trained
        loader: training DataLoader
        optimizer: e.g. torch.optim.Adam(model.parameters(), lr=...)
        criterion: loss function, e.g. nn.CrossEntropyLoss()
        device: cpu or cuda

    Returns:
        average training loss over the epoch
    """
    model.train() # sets training-mode boolean value to True

    batch_losses = []
    running_loss = 0.0
    n_samples = 0

    for x,y in loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        logits = model(x) # __call__ makes it identical to forward func
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * x.size(0)
        n_samples += x.size(0) # Will most of the time adds batch size except for the last batch
        batch_losses.append(loss.item())
    return running_loss / n_samples, batch_losses


def train_one_epoch_jsd(
        model: nn.Module,
        loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        device: torch.device,
        lambda_jsd: float = LAMBDA_JSD,
) -> tuple[float, list[float], float]:
    """
    One epoch with the AugMix consistency loss.

    Returns (avg total loss, per-batch losses, avg JSD term) — tracking the
    JSD separately tells you whether the consistency penalty is actually
    shrinking over training, which is the thing you care about.
    """
    model.train()

    batch_losses = []
    running_loss = 0.0
    running_jsd = 0.0
    n_samples = 0

    for x_clean, x_aug1, x_aug2, y in loader:
        x_clean = x_clean.to(device)
        x_aug1 = x_aug1.to(device)
        x_aug2 = x_aug2.to(device)
        y = y.to(device)

        batch_n = x_clean.size(0)

        # One concatenated forward pass rather than three separate ones.
        # This also matters for BatchNorm: all three views contribute to the
        # same batch statistics, which is what the official implementation
        # does.
        x_all = torch.cat([x_clean, x_aug1, x_aug2], dim=0)

        optimizer.zero_grad()
        logits_all = model(x_all)
        logits_clean, logits_aug1, logits_aug2 = logits_all.chunk(3, dim=0)

        # Classification loss uses the CLEAN view only.
        loss_ce = criterion(logits_clean, y)

        # Consistency across all three.
        jsd = jensen_shannon(
            F.log_softmax(logits_clean, dim=1),
            F.log_softmax(logits_aug1, dim=1),
            F.log_softmax(logits_aug2, dim=1),
        )

        loss = loss_ce + lambda_jsd * jsd
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * batch_n
        running_jsd += jsd.item() * batch_n
        n_samples += batch_n
        batch_losses.append(loss.item())

    return running_loss / n_samples, batch_losses, running_jsd / n_samples

def evaluate(
        model: nn.Module,
        loader: DataLoader,
        device: torch.device,
) -> float:
    """
    Compute classification accuracy on a DataLoader, no gradient updates.

    Args:
        model: the network being evaluated
        loader: validation (or train, for sanity-checking) DataLoader
        device: cpu or cuda

    Returns:
        accuracy as a float in [0, 1]
    """
    model.eval() # sets evaluation-mode boolean value to True

    correct, total = 0, 0

    with torch.no_grad():
        for x,y in loader:
            x, y = x.to(device), y.to(device)

            logits = model(x)
            preds = logits.argmax(dim=1)

            correct += (preds == y).sum().item()
            total += y.size(0)

    return correct / total if total else 0.0



def train(
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        probe_loader: DataLoader,
        epochs: int,
        lr: float,
        device: torch.device,
) -> tuple[nn.Module, dict[str, list[float]]]:
    """
    Outer training loop: calls train_one_epoch + evaluate each epoch,
    keeps track of (and returns) the best-performing weights seen.

    Args:
        model: freshly-instantiated ModelArchitecture
        train_loader: training DataLoader
        val_loader: validation DataLoader
        epochs: number of passes over the training data
        lr: learning rate for the optimizer
        device: cpu or cuda

    Returns:
        model, loaded with its best validation-accuracy state_dict
    """

    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    history = {"train_loss": [], "val_acc": [], "train_acc": [],
               "batch_losses": [], "jsd": []}
    best_val_acc = -1.0
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(epochs):
        if USE_JSD:
            train_loss, batch_losses, jsd_val = train_one_epoch_jsd(
                model, train_loader, optimizer, criterion, device
            )
            history["jsd"].append(jsd_val)
        else:
            train_loss , batch_losses = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_acc = evaluate(model, val_loader, device)

        history["train_loss"].append(train_loss)
        history["val_acc"].append(val_acc)
        history["batch_losses"].append(batch_losses)
        train_acc = evaluate(model, probe_loader, device)
        history["train_acc"].append(train_acc)

        print(f"epoch {epoch + 1}/{epochs}  loss {train_loss:.4f}  "
              f"train_acc {train_acc:.4f}  val_acc {val_acc:.4f}  "
              f"gap {train_acc - val_acc:+.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())
        scheduler.step()
    model.load_state_dict(best_state)
    return model, history

def main():
    """
    Full training pipeline.

    This script must create weights.joblib.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"Using {device}  |  USE_JSD={USE_JSD}")

    if USE_JSD:
        train_loader, val_loader, probe_loader = load_datasets_jsd(DATA_ROOT, val_transform=VAL_TRANSFORM)
    else:
        train_loader, val_loader , probe_loader = load_datasets(DATA_ROOT, batch_size=BATCH_SIZE)

    stress_loaders = load_stress_loaders()
    if stress_loaders:
        report_overlap(stress_loaders, training_stems(train_loader))

    model = ModelArchitecture(num_classes=NUM_CLASSES)

    model, history = train(
        model, train_loader, val_loader,probe_loader,
        epochs=EPOCHS, lr=LR, device=device,
    )

    results = evaluate_all(model, val_loader, stress_loaders, evaluate, device)
    history["final"] = results

    state_dict = model.cpu().state_dict()
    joblib.dump(state_dict, OUTPUT)
    print(f"\nSaved trained weights to {OUTPUT}")

    with open(HISTORY_OUTPUT, "w") as f:
        json.dump(history, f, indent=4)
    print(f"Saved training history to {HISTORY_OUTPUT}")


if __name__ == "__main__":
    main()