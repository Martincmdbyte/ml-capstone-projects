import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt
import torch

from data import ORGANS, decode_mask, image_input, read_image
from model import as_tensor, segment


def at_original_size(mask, width, height):
    image = Image.fromarray(mask.astype(np.uint8))
    return np.array(image.resize((width, height), Image.Resampling.NEAREST), dtype=bool)


def boundary_error(predicted, expected, sx, sy):
    # Crop to the two contours so the distance transform does less work.
    y, x = np.where(predicted | expected)
    box = np.s_[y.min():y.max() + 1, x.min():x.max() + 1]
    a = predicted[box]
    b = expected[box]
    edge_a = a & ~binary_erosion(a)
    edge_b = b & ~binary_erosion(b)
    dist_a = distance_transform_edt(~edge_a, sampling=(sy, sx))[edge_b]
    dist_b = distance_transform_edt(~edge_b, sampling=(sy, sx))[edge_a]
    return 0.5 * (dist_a.mean() + dist_b.mean())


def plot_results(table, output):
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.5, 3.8))
    organs = table["organ"].str.replace("_", " ")
    left.bar(organs, table["mean_patient_dice"], color="#4c78a8")
    left.set(ylim=(0, 1), ylabel="Mean patient Dice")
    x = np.arange(len(organs))
    right.bar(x - 0.18, table["miss_rate"], 0.34, label="Missed positive slice")
    right.bar(x + 0.18, table["false_positive_rate"], 0.34, label="False contour on empty slice")
    right.set(xticks=x, xticklabels=organs, ylim=(0, 1), ylabel="Fraction of eligible slices")
    right.legend(fontsize=8)
    for ax in (left, right):
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
    fig.suptitle("Contour overlap and failure modes on held-out MRI cases")
    fig.tight_layout()
    fig.savefig(output / "contour_metrics.png", dpi=130)
    plt.close(fig)


@torch.inference_mode()
def evaluate_test(model, records, organs, device, output):
    model.eval()
    counts, distances, worst = {}, {}, {}
    channels = [ORGANS.index(organ) for organ in organs]
    for start in range(0, len(records), 24):
        group = records[start:start + 24]
        originals = [read_image(row[0]) for row in group]
        images = np.stack([image_input(image) for image in originals])[:, None]
        coarse = segment(model, as_tensor(images, device, True)).sigmoid().cpu().numpy() >= 0.5
        for raw, predictions, record in zip(originals, coarse, group):
            _, case, w, h, sx, sy, codes = record
            for organ, index, mask in zip(organs, channels, predictions):
                predicted = at_original_size(mask, w, h)
                expected = decode_mask(codes[index], w, h).astype(bool)
                pred_area, target_area = int(predicted.sum()), int(expected.sum())
                overlap = int((predicted & expected).sum())
                key = (organ, case)
                summary = counts.setdefault(key, np.zeros(7, dtype=float))
                summary += [
                    overlap, pred_area, target_area, target_area > 0, target_area == 0,
                    target_area > 0 and pred_area == 0, target_area == 0 and pred_area > 0,
                ]
                if pred_area and target_area:
                    distance = boundary_error(predicted, expected, sx, sy)
                    distances.setdefault(key, []).append(distance)
                if target_area:
                    dice = 2 * overlap / (pred_area + target_area)
                    if organ not in worst or dice < worst[organ][0]:
                        worst[organ] = (dice, raw.copy(), predicted, expected)
        if (start + 24) % (24 * 80) == 0:
            print(f"Evaluated {min(start + 24, len(records)):,} test slices", flush=True)

    results = []
    for organ in organs:
        cases = [key for key in counts if key[0] == organ]
        values = [counts[key] for key in cases]
        _, _, _, positive, negative, missed, extra = np.sum(values, axis=0).astype(int)
        dice = [2 * v[0] / (v[1] + v[2]) for v in values if v[1] + v[2] > 0]
        matched = [np.median(distances[key]) for key in cases if key in distances]
        results.append((organ, len(dice), np.mean(dice), len(matched),
                        np.median(matched) if matched else np.nan,
                        positive, missed, negative, extra, missed / max(positive, 1), extra / max(negative, 1)))
    table = pd.DataFrame(results, columns=[
        "organ", "patients_with_dice", "mean_patient_dice", "patients_with_boundary_comparison",
        "median_surface_distance_mm", "positive_slices", "missed_slices",
        "negative_slices", "false_positive_slices", "miss_rate", "false_positive_rate",
    ])
    table.to_csv(output / "metrics.csv", index=False)
    plot_results(table, output)
    save_examples(worst, output)
    print(table.to_string(index=False))


def save_examples(worst, output):
    if not worst:
        return
    fig, axes = plt.subplots(1, len(worst), figsize=(4 * len(worst), 3.7), squeeze=False)
    for ax, (organ, (dice, image, predicted, expected)) in zip(axes[0], worst.items()):
        ax.imshow(image, cmap="gray")
        if expected.any():
            ax.contour(expected, levels=[0.5], colors=["#69d088"], linewidths=1)
        if predicted.any():
            ax.contour(predicted, levels=[0.5], colors=["#ff8d65"], linewidths=1)
        ax.set_title(f"{organ.replace('_', ' ')} · slice Dice {dice:.2f}")
        ax.axis("off")
    fig.suptitle("Local review · Reference in green · Prediction in orange")
    fig.tight_layout()
    fig.savefig(output / "review_examples.png", dpi=130)
    plt.close(fig)
