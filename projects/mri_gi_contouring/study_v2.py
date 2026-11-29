from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from data import ORGANS, find_slices, prepare_arrays, sample_slices, split_patients
from evaluate import evaluate_test
from model import as_tensor, build_model, mask_loss, segment
from study import BATCH, DATA, SEED, TRAIN_PER_PATIENT, VALIDATION_PER_PATIENT, validation_dice


def main():
    data = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA
    original = Path("outputs")
    output = original / "v2"
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    rng = np.random.default_rng(SEED + 1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    groups = split_patients(find_slices(data))
    train = sample_slices(groups["train"], TRAIN_PER_PATIENT)
    valid = sample_slices(groups["validation"], VALIDATION_PER_PATIENT)
    images, masks = prepare_arrays(train, ORGANS, original / "train_arrays.npz")
    valid_images, valid_masks = prepare_arrays(valid, ORGANS, original / "validation_arrays.npz")
    checkpoint = torch.load(original / "model.pt", map_location=device, weights_only=True)
    if checkpoint["organs"] != ORGANS:
        raise ValueError("Run the three-organ version 1 study first.")
    model = build_model(len(ORGANS)).to(device=device, memory_format=torch.channels_last)
    model.load_state_dict(checkpoint["weights"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00035)
    best = validation_dice(model, valid_images, valid_masks, device)
    torch.save(checkpoint, output / "model.pt")
    history = [(0, best)]

    for epoch in range(1, 3):
        model.train()
        order = rng.permutation(len(train))
        for start in range(0, len(order), BATCH):
            rows = order[start:start + BATCH]
            batch = as_tensor(images[rows], device, True)
            target = as_tensor(masks[rows], device, False)
            # Vary contrast while preserving the position of each organ.
            batch = batch.pow(float(rng.uniform(0.8, 1.25)))
            optimizer.zero_grad()
            loss = mask_loss(segment(model, batch), target)
            loss.backward()
            optimizer.step()
        score = validation_dice(model, valid_images, valid_masks, device)
        history.append((epoch, score))
        print(f"Fine-tuning epoch {epoch}: validation Dice {score:.4f}", flush=True)
        if score > best:
            best = score
            torch.save({"organs": ORGANS, "weights": model.state_dict()}, output / "model.pt")

    pd.DataFrame(history, columns=["extra_epoch", "validation_dice"]).to_csv(output / "training.csv", index=False)
    checkpoint = torch.load(output / "model.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["weights"])
    evaluate_test(model, groups["test"], ORGANS, device, output)


if __name__ == "__main__":
    main()
