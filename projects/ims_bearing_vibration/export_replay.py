from pathlib import Path
import sys

import numpy as np

from vibration import read_snapshot


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python export_replay.py path/to/snapshot [channel 1–4]")
    channel = int(sys.argv[2]) - 1 if len(sys.argv) > 2 else 0
    all_channels = read_snapshot(Path(sys.argv[1]))
    if not 0 <= channel < all_channels.shape[1]:
        raise ValueError("The requested channel is absent from this snapshot.")
    samples = all_channels[:, channel]
    centered_rms = np.sqrt(np.mean((samples - samples.mean()) ** 2))
    output = Path("esp32_replay/replay_samples.h")
    with output.open("w", encoding="utf-8") as header:
        header.write("#pragma once\n\nconst float replay_samples[] = {\n")
        for start in range(0, len(samples), 10):
            line = ", ".join(f"{sample:.6f}f" for sample in samples[start:start + 10])
            header.write(f"    {line},\n")
        header.write("};\n")
    print(f"Saved {len(samples):,} samples to {output}")
    print(f"Centered RMS in Python: {centered_rms:.6f}")


if __name__ == "__main__":
    main()
