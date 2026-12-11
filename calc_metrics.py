import argparse
from pathlib import Path

import torch
import torchaudio

from src.metrics import UTMOSMetric


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio_dir", type=Path, required=True)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    utmos = UTMOSMetric(device)

    scores = []
    for path in sorted(args.audio_dir.glob("*.wav")):
        audio, sr = torchaudio.load(path)
        scores.append(utmos(audio.mean(0, keepdim=True).to(device), sr))
        print(f"{path.stem}: {scores[-1]:.3f}")

    print(f"UTMOS - {sum(scores) / len(scores):.3f}")


if __name__ == "__main__":
    main()
