#!/usr/bin/env python3
"""
report.py — turn a finished training run into readable diagnostics.

Place this next to train.py in submissions/my_team/ and run:
    python report.py

Reads:
    history.json     (written by train.py)
    weights.joblib   (written by train.py)

Writes:
    report_curves.png       training loss + validation accuracy per epoch
    report_batch_loss.png   per-batch loss, if train.py stored it
    report_confusion.png    confusion matrix on the validation split
    report_per_class.png    per-class accuracy, sorted worst-first

The confusion matrix is the most useful one here. labels.py deliberately
includes visually similar groups (two parrots, two waterfowl, four wading
birds), so the interesting question isn't just "how many did I get right"
but "which species am I mixing up, and are they the ones I'd expect?"
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # write files, don't try to open a window
import matplotlib.pyplot as plt
import torch

from labels import IDX_TO_NAME
from model import ModelArchitecture
from train import DATA_ROOT, BATCH_SIZE, NUM_CLASSES, load_datasets


HISTORY_PATH = Path("history.json")
WEIGHTS_PATH = Path("weights.joblib")


# ── curves ───────────────────────────────────────────────────────────────────

def plot_curves(history: dict, output: Path = Path("report_curves.png")) -> None:
    """
    Training loss and validation accuracy against epoch, on one figure with
    two y-axes. The shape of these two lines together is what tells you
    whether you are underfitting, converging, or overfitting.
    """
    train_loss = history["train_loss"]
    val_acc = history.get("val_acc") or history.get("val_loss")  # tolerate old key
    epochs = range(1, len(train_loss) + 1)

    fig, ax_loss = plt.subplots(figsize=(9, 5))

    ax_loss.plot(epochs, train_loss, marker="o", color="tab:red", label="train loss")
    ax_loss.set_xlabel("epoch")
    ax_loss.set_ylabel("training loss", color="tab:red")
    ax_loss.tick_params(axis="y", labelcolor="tab:red")

    ax_acc = ax_loss.twinx()
    ax_acc.plot(epochs, val_acc, marker="s", color="tab:blue", label="val accuracy")
    ax_acc.set_ylabel("validation accuracy", color="tab:blue")
    ax_acc.tick_params(axis="y", labelcolor="tab:blue")
    ax_acc.set_ylim(0, 1)

    # Mark the best epoch — this is the checkpoint train.py actually saved.
    best_epoch = max(range(len(val_acc)), key=lambda i: val_acc[i])
    ax_acc.axvline(best_epoch + 1, linestyle="--", color="gray", linewidth=1)
    ax_acc.annotate(
        f"best: epoch {best_epoch + 1}\nval acc {val_acc[best_epoch]:.3f}",
        xy=(best_epoch + 1, val_acc[best_epoch]),
        xytext=(6, -28),
        textcoords="offset points",
        fontsize=9,
    )

    # Chance level for 20 balanced classes — anything near this line is noise.
    ax_acc.axhline(1 / NUM_CLASSES, linestyle=":", color="gray", linewidth=1)
    ax_acc.annotate("chance (5%)", xy=(1, 1 / NUM_CLASSES), xytext=(4, 4),
                    textcoords="offset points", fontsize=8, color="gray")

    plt.title("Training loss vs. validation accuracy")
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print(f"wrote {output}")


def plot_batch_losses(history: dict, output: Path = Path("report_batch_loss.png")) -> None:
    """
    Per-batch loss across the whole run, if train.py recorded it.

    Smooth downward drift is healthy. Violent spikes usually mean the
    learning rate is too high. A flat line means nothing is being learned.
    """
    batches = history.get("batch_losses")
    if not batches:
        print("no batch_losses in history.json — skipping batch-loss plot")
        return

    # history["batch_losses"] is a list-of-lists (one list per epoch).
    flat = [loss for epoch_losses in batches for loss in epoch_losses]

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(flat, linewidth=0.6, color="tab:red", alpha=0.6)
    ax.set_xlabel("batch (cumulative across epochs)")
    ax.set_ylabel("loss")
    ax.set_title("Per-batch training loss")

    # Epoch boundaries, so you can see where each pass ended.
    boundary = 0
    for epoch_losses in batches[:-1]:
        boundary += len(epoch_losses)
        ax.axvline(boundary, color="gray", linewidth=0.5, alpha=0.5)

    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print(f"wrote {output}")


# ── confusion matrix ─────────────────────────────────────────────────────────

@torch.no_grad()
def compute_confusion(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    num_classes: int = NUM_CLASSES,
) -> torch.Tensor:
    """
    Build a [num_classes, num_classes] count matrix where entry (t, p) is
    the number of images whose true label was t and predicted label was p.

    The diagonal is correct predictions; everything off-diagonal is a
    specific, named mistake.
    """
    model.eval()
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)

    for x, y in loader:
        x = x.to(device)
        preds = model(x).argmax(dim=1).cpu()

        for true_label, pred_label in zip(y, preds):
            confusion[true_label.item(), pred_label.item()] += 1

    return confusion


def plot_confusion(
    confusion: torch.Tensor,
    output: Path = Path("report_confusion.png"),
) -> None:
    """
    Row-normalized confusion matrix. Rows are true classes, columns are
    predictions, so each row sums to 1 and a perfect model is a clean
    diagonal.
    """
    counts = confusion.float()
    row_totals = counts.sum(dim=1, keepdim=True).clamp(min=1)
    normalized = (counts / row_totals).numpy()

    names = [IDX_TO_NAME[i] for i in range(len(normalized))]

    fig, ax = plt.subplots(figsize=(11, 9))
    image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)

    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=90, fontsize=8)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Confusion matrix (row-normalized) on validation split")

    # Annotate only the meaningful cells; 400 numbers would be unreadable.
    for i in range(len(names)):
        for j in range(len(names)):
            value = normalized[i, j]
            if value >= 0.10:
                ax.text(
                    j, i, f"{value:.2f}",
                    ha="center", va="center", fontsize=6,
                    color="white" if value > 0.5 else "black",
                )

    fig.colorbar(image, ax=ax, fraction=0.046, label="fraction of true class")
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print(f"wrote {output}")


def plot_per_class_accuracy(
    confusion: torch.Tensor,
    output: Path = Path("report_per_class.png"),
) -> None:
    """
    Per-class accuracy, sorted worst-first — shows immediately which
    species the model is failing on.
    """
    counts = confusion.float()
    correct = counts.diag()
    totals = counts.sum(dim=1).clamp(min=1)
    accuracy = (correct / totals).tolist()

    pairs = sorted(
        ((IDX_TO_NAME[i], acc) for i, acc in enumerate(accuracy)),
        key=lambda pair: pair[1],
    )
    names = [name for name, _ in pairs]
    values = [acc for _, acc in pairs]

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(names, values, color="tab:blue")
    ax.axvline(1 / len(accuracy), linestyle=":", color="gray", linewidth=1)
    ax.set_xlim(0, 1)
    ax.set_xlabel("accuracy")
    ax.set_title("Per-class accuracy (worst first, dotted line = chance)")
    ax.tick_params(axis="y", labelsize=8)

    for i, value in enumerate(values):
        ax.text(value + 0.01, i, f"{value:.2f}", va="center", fontsize=7)

    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print(f"wrote {output}")


# ── text summary ─────────────────────────────────────────────────────────────

def print_top_confusions(confusion: torch.Tensor, top_n: int = 10) -> None:
    """
    The single most useful text output: which specific pairs of species
    the model mixes up most often.
    """
    counts = confusion.clone()
    counts.fill_diagonal_(0)  # ignore correct predictions

    flat = counts.flatten()
    top_values, top_indices = flat.topk(min(top_n, flat.numel()))

    print(f"\nTop {top_n} confusions (true -> predicted):")
    for value, index in zip(top_values.tolist(), top_indices.tolist()):
        if value == 0:
            continue
        true_idx = index // confusion.size(1)
        pred_idx = index % confusion.size(1)
        print(f"  {value:4d}  {IDX_TO_NAME[true_idx]:<26} -> {IDX_TO_NAME[pred_idx]}")


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if HISTORY_PATH.exists():
        with open(HISTORY_PATH) as f:
            history = json.load(f)
        plot_curves(history)
        plot_batch_losses(history)
    else:
        print(f"{HISTORY_PATH} not found — skipping curve plots")

    if not WEIGHTS_PATH.exists():
        print(f"{WEIGHTS_PATH} not found — skipping confusion matrix")
        return

    _, val_loader, _ = load_datasets(DATA_ROOT, batch_size=BATCH_SIZE)

    model = ModelArchitecture(num_classes=NUM_CLASSES)
    model.load_state_dict(joblib.load(WEIGHTS_PATH))
    model.to(device)

    confusion = compute_confusion(model, val_loader, device)

    overall = confusion.diag().sum().item() / confusion.sum().item()
    print(f"\nOverall validation accuracy: {overall:.4f}")

    plot_confusion(confusion)
    plot_per_class_accuracy(confusion)
    print_top_confusions(confusion)


if __name__ == "__main__":
    main()
