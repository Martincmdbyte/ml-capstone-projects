from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from data import ORGANS, find_slices, prepare_arrays, sample_slices, split_patients
from evaluate import evaluate_test
from model import as_tensor, build_model, mask_loss, segment


DATA = Path("data/uw-madison-gi-tract-image-segmentation")
OUTPUT = Path("outputs")
EPOCHS = 8
BATCH = 24
TRAIN_PER_PATIENT = 130
VALIDATION_PER_PATIENT = 90
SEED = 42


@torch.inference_mode()
def validation_dice(model, images, masks, device):
    model.eval()
    totals = np.zeros((3, masks.shape[1]), dtype=float)
    for start in range(0, len(images), BATCH):
        batch = images[start:start + BATCH]
        expected = masks[start:start + BATCH].astype(bool)
        predicted = segment(model, as_tensor(batch, device, True)).sigmoid().cpu().numpy() >= 0.5
        axes = (0, 2, 3)
        totals[0] += (predicted & expected).sum(axis=axes)
        totals[1] += predicted.sum(axis=axes)
        totals[2] += expected.sum(axis=axes)
    return (2 * totals[0] / np.maximum(totals[1] + totals[2], 1)).mean()


def main():
    data = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else EPOCHS
    organs = ORGANS
    if epochs < 1:
        raise ValueError("Use at least one epoch.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    groups = split_patients(find_slices(data))
    train = sample_slices(groups["train"], TRAIN_PER_PATIENT)
    validation = sample_slices(groups["validation"], VALIDATION_PER_PATIENT)
    print("Patient counts", {key: len({row[1] for row in group}) for key, group in groups.items()}, flush=True)
    print(f"{len(train):,} training, {len(validation):,} validation, {len(groups['test']):,} test slices", flush=True)
    train_x, train_y = prepare_arrays(train, organs, OUTPUT / "train_arrays.npz")
    valid_x, valid_y = prepare_arrays(validation, organs, OUTPUT / "validation_arrays.npz")

    model = build_model(len(organs)).to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    rng = np.random.default_rng(SEED)
    best_score = -1
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(train_x))
        losses = []
        for start in range(0, len(order), BATCH):
            ids = order[start:start + BATCH]
            images = as_tensor(train_x[ids], device, True)
            masks = as_tensor(train_y[ids], device, False)
            loss = mask_loss(segment(model, images), masks)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        score = validation_dice(model, valid_x, valid_y, device)
        history.append((epoch, np.mean(losses), score))
        print(f"Epoch {epoch}/{epochs} | loss {np.mean(losses):.4f} | validation Dice {score:.4f}", flush=True)
        if score > best_score:
            best_score = score
            torch.save({"organs": organs, "weights": model.state_dict()}, OUTPUT / "model.pt")

    pd.DataFrame(history, columns=["epoch", "training_loss", "validation_dice"]).to_csv(
        OUTPUT / "training.csv", index=False,
    )
    splits = [("train", train), ("validation", validation), ("test", groups["test"])]
    pd.DataFrame([
        (name, len({row[1] for row in group}), len(group)) for name, group in splits
    ], columns=["split", "patients", "slices_used"]).to_csv(OUTPUT / "split_summary.csv", index=False)
    best = torch.load(OUTPUT / "model.pt", map_location=device, weights_only=True)
    model.load_state_dict(best["weights"])
    evaluate_test(model, groups["test"], organs, device, OUTPUT)


if __name__ == "__main__":
    main()
