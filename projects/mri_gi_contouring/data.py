from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


ORGANS = ["stomach", "small_bowel", "large_bowel"]
SIZE = 96


def find_slices(root):
    rows = pd.read_csv(root / "train.csv").fillna({"segmentation": ""})
    labels = rows.pivot(index="id", columns="class", values="segmentation")
    records = []
    for path in sorted((root / "train").rglob("*.png")):
        _, index, width, height, sx, sy = path.stem.split("_")
        scan_day = path.parents[1].name
        case = scan_day.split("_")[0]
        key = f"{scan_day}_slice_{index}"
        codes = labels.loc[key, ORGANS].tolist()
        records.append((path, case, int(width), int(height), float(sx), float(sy), codes))
    if not records or len(records) != len(labels):
        raise ValueError("Expected one PNG per labeled slice. Check train.csv and the train/ folder.")
    return records


def split_patients(records):
    patients = sorted({row[1] for row in records})
    rng = np.random.default_rng(42)
    rng.shuffle(patients)
    n_test = max(1, round(len(patients) * 0.20))
    n_validation = max(1, round(len(patients) * 0.15))
    groups = {
        "test": set(patients[:n_test]),
        "validation": set(patients[n_test:n_test + n_validation]),
        "train": set(patients[n_test + n_validation:]),
    }
    if not groups["train"]:
        raise ValueError("At least three patient cases are needed.")
    return {key: [row for row in records if row[1] in people] for key, people in groups.items()}


def sample_slices(records, limit):
    rng = np.random.default_rng(19)
    by_patient = {}
    for row in records:
        by_patient.setdefault(row[1], []).append(row)
    selected = []
    for rows in by_patient.values():
        indexes = rng.permutation(len(rows))
        # Keep both slices with organs and slices where all masks are empty.
        positive = [i for i in indexes if any(rows[i][-1])]
        negative = [i for i in indexes if not any(rows[i][-1])]
        chosen = positive[:round(0.7 * limit)] + negative[:round(0.3 * limit)]
        if len(chosen) < limit:
            seen = set(chosen)
            chosen.extend(i for i in indexes if i not in seen)
        selected.extend(rows[i] for i in chosen[:limit])
    return selected


def decode_mask(code, width, height):
    mask = np.zeros(width * height, dtype=np.uint8)
    runs = np.fromstring(code, sep=" ", dtype=int)
    for start, count in zip(runs[::2], runs[1::2]):
        start -= 1
        mask[start:start + count] = 1
    return mask.reshape(height, width)


def read_image(path):
    with Image.open(path) as png:
        return np.array(png)


def normalize_slice(image):
    low, high = np.percentile(image, [1, 99])
    scaled = (image.astype(np.float32) - low) / max(high - low, 1)
    return (255 * np.clip(scaled, 0, 1)).astype(np.uint8)


def image_input(image):
    uint8 = normalize_slice(image)
    return np.array(Image.fromarray(uint8).resize((SIZE, SIZE), Image.Resampling.BILINEAR))


def prepare_arrays(records, organs, cache):
    channels = [ORGANS.index(organ) for organ in organs]
    if cache.exists():
        with np.load(cache, allow_pickle=False) as result:
            names = [str(row[0].resolve()) for row in records]
            if result["organs"].tolist() == organs and result["names"].tolist() == names:
                return result["images"], result["masks"]

    images = np.empty((len(records), 1, SIZE, SIZE), dtype=np.uint8)
    masks = np.empty((len(records), len(organs), SIZE, SIZE), dtype=np.uint8)
    for i, (path, _, w, h, _, _, codes) in enumerate(records):
        images[i, 0] = image_input(read_image(path))
        for output, index in enumerate(channels):
            mask = Image.fromarray(decode_mask(codes[index], w, h))
            masks[i, output] = np.array(mask.resize((SIZE, SIZE), Image.Resampling.NEAREST))
        if (i + 1) % 2000 == 0:
            print(f"Prepared {i + 1:,} of {len(records):,} slices", flush=True)
    np.savez(cache, organs=organs, names=[str(row[0].resolve()) for row in records], images=images, masks=masks)
    return images, masks
