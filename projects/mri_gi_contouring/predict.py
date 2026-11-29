from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

from data import image_input, read_image
from evaluate import at_original_size
from model import as_tensor, build_model, segment


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python predict.py path/to/slice.png [path/to/model.pt]")
    source = Path(sys.argv[1])
    weights = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("outputs/model.pt")
    saved = torch.load(weights, map_location="cpu", weights_only=True)
    model = build_model(len(saved["organs"]))
    model.load_state_dict(saved["weights"])
    model.eval()

    image = read_image(source)
    height, width = image.shape
    with torch.inference_mode():
        small = image_input(image)[None, None]
        probabilities = segment(model, as_tensor(small, "cpu", True)).sigmoid().numpy()[0]

    output = Path("outputs/prediction")
    output.mkdir(parents=True, exist_ok=True)
    for organ, probability in zip(saved["organs"], probabilities):
        mask = at_original_size(probability >= 0.5, width, height)
        Image.fromarray(255 * mask.astype(np.uint8)).save(output / f"{organ}.png")
    print(f"Saved {len(saved['organs'])} masks to {output}")


if __name__ == "__main__":
    main()
