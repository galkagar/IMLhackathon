#!/usr/bin/env python3
"""
train_soup.py — trains a "model soup" and writes out weights.joblib.

Drop this file next to your existing model.py / base_model.py / labels.py.
It does NOT modify train.py, model.py, or predict.py — it just imports
ModelArchitecture from your model.py, same as everything else in this repo.

IMPORTANT: model.py currently ships as a placeholder with all weights forced
to zero (see ModelArchitecture._initialize_dummy_weights). Swap in your real
architecture with normal random init before running this script — training
several runs from an all-zero init isn't meaningful.

--------------------------------------------------------------------------
How this implements "model soups" (step by step):

  Step 1. Build ONE model, capture its randomly-initialized weights.
          Every run below starts from this exact same init. This is what
          keeps the runs "mode connected" so that averaging their weights
          later actually works (see model-soups / linear-mode-connectivity).

  Step 2. Train N copies of the model from that shared init, varying only
          the random seed (which changes data shuffling order and any
          random augmentation) and optionally a couple of hyperparameters
          (learning rate / epochs) per run.

  Step 3. Evaluate each trained run on a held-out validation split.

  Step 4. Feed all (state_dict, val_accuracy) pairs into greedy_soup()
          (soup.py), which merges them by weight-averaging, keeping only
          the checkpoints that actually help.

  Step 5. Save the merged weights to weights.joblib — same format your
          existing train.py / predict.py already use.
--------------------------------------------------------------------------

Run:
  python train_soup.py
"""

from __future__ import annotations

import copy
from pathlib import Path

import joblib
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

from base_model import ImageNetSubset
from model import ModelArchitecture
from soup import average_state_dicts, greedy_soup


# ── editable config ─────────────────────────────────────────────────────────
DATA_ROOT = Path("../../dataset")          # expects DATA_ROOT/train/<class>/*.jpg
                                      # and DATA_ROOT/validation/<class>/*.jpg
CHECKPOINT_DIR = Path("soup_checkpoints")
OUTPUT_WEIGHTS = Path("weights.joblib")

NUM_CLASSES = 20
N_RUNS = 4            # how many models to train from the shared init
EPOCHS_PER_RUN = 5
BATCH_SIZE = 32
LR = 1e-3
SEEDS = [0, 1, 2, 3]  # one seed per run — must have length == N_RUNS
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_SIZE = 224
# ─────────────────────────────────────────────────────────────────────────────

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
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

VAL_TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def build_shared_init() -> dict[str, torch.Tensor]:
    """Step 1: one randomly-initialized model, weights captured for reuse."""
    model = ModelArchitecture(num_classes=NUM_CLASSES)
    init_state = copy.deepcopy(model.state_dict())
    return init_state


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader) -> float:
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        preds = model(x).argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)
    return correct / total if total else 0.0


def train_one_run(
    run_id: int,
    seed: int,
    init_state: dict[str, torch.Tensor],
    train_dataset,
    val_loader: DataLoader,
    epochs: int = EPOCHS_PER_RUN,
    lr: float = LR,
) -> tuple[dict[str, torch.Tensor], float]:
    """
    Step 2 + 3: train one model from the shared init, varying only the seed
    (-> data shuffling order), then evaluate it on the validation split.
    """
    torch.manual_seed(seed)

    model = ModelArchitecture(num_classes=NUM_CLASSES)
    model.load_state_dict(init_state)   # <-- shared init, not a fresh random one
    model.to(DEVICE)

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    best_state = copy.deepcopy(model.state_dict())
    best_val_acc = 0.0

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * x.size(0)

        train_loss = running_loss / len(train_dataset)
        val_acc = evaluate(model, val_loader)
        print(
            f"[run {run_id}] epoch {epoch + 1}/{epochs} "
            f"train_loss={train_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())

    return best_state, best_val_acc


def main() -> None:
    assert len(SEEDS) == N_RUNS, "SEEDS must have exactly N_RUNS entries"

    CHECKPOINT_DIR.mkdir(exist_ok=True)

    print("Loading datasets...")
    train_dataset = ImageNetSubset(DATA_ROOT, split="train", transform=TRAIN_TRANSFORM)
    val_dataset = ImageNetSubset(DATA_ROOT, split="validation", transform=VAL_TRANSFORM)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

    print("\nStep 1: building shared initialization...")
    init_state = build_shared_init()
    joblib.dump(init_state, CHECKPOINT_DIR / "init.joblib")

    print("\nStep 2+3: training runs from the shared init...")
    candidates: list[tuple[dict[str, torch.Tensor], float]] = []
    for run_id, seed in enumerate(SEEDS):
        state, val_acc = train_one_run(
            run_id=run_id,
            seed=seed,
            init_state=init_state,
            train_dataset=train_dataset,
            val_loader=val_loader,
        )
        joblib.dump(state, CHECKPOINT_DIR / f"run_{run_id}.joblib")
        candidates.append((state, val_acc))
        print(f"[run {run_id}] finished, best val_acc={val_acc:.4f}\n")

    print("Individual run accuracies:")
    for i, (_, acc) in enumerate(candidates):
        print(f"  run {i}: {acc:.4f}")

    # Baseline for comparison: uniform average of ALL runs (average soup).
    avg_state = average_state_dicts([state for state, _ in candidates])
    avg_model = ModelArchitecture(num_classes=NUM_CLASSES)
    avg_model.load_state_dict(avg_state)
    avg_model.to(DEVICE)
    avg_acc = evaluate(avg_model, val_loader)
    print(f"\nAverage soup (all {N_RUNS} runs): val_acc={avg_acc:.4f}")

    # Step 4: greedy soup — only keep runs that help the merge.
    def evaluate_fn(state_dict: dict[str, torch.Tensor]) -> float:
        model = ModelArchitecture(num_classes=NUM_CLASSES)
        model.load_state_dict(state_dict)
        model.to(DEVICE)
        return evaluate(model, val_loader)

    print("\nStep 4: building greedy soup...")
    merged_state, used_indices = greedy_soup(candidates, evaluate_fn)
    print(f"Greedy soup used runs: {used_indices}")

    final_model = ModelArchitecture(num_classes=NUM_CLASSES)
    final_model.load_state_dict(merged_state)
    final_model.to(DEVICE)
    final_acc = evaluate(final_model, val_loader)
    print(f"Greedy soup: val_acc={final_acc:.4f}")

    # Step 5: pick the best of {best single run, average soup, greedy soup}
    # and save it in the exact format predict.py expects.
    best_label, best_state_dict, best_acc = max(
        [
            ("best single run", max(candidates, key=lambda c: c[1])[0], max(a for _, a in candidates)),
            ("average soup", avg_state, avg_acc),
            ("greedy soup", merged_state, final_acc),
        ],
        key=lambda item: item[2],
    )
    print(f"\nSaving best option: {best_label} (val_acc={best_acc:.4f}) -> {OUTPUT_WEIGHTS}")
    joblib.dump(best_state_dict, OUTPUT_WEIGHTS)


if __name__ == "__main__":
    main()
