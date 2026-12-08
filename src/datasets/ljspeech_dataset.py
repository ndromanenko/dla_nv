import random
from pathlib import Path

import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset


class LJSpeechDataset(Dataset):
    def __init__(self, data_dir, part, segment_size=None, val_size=100, seed=42):
        with open(Path(data_dir, "metadata.csv"), encoding="utf-8") as f:
            rows = [line.rstrip("\n").split("|") for line in f]

        random.Random(seed).shuffle(rows)
        rows = rows[val_size:] if part == "train" else rows[:val_size]

        self.items = [(Path(data_dir, "wavs", f"{row[0]}.wav"), row[2]) for row in rows]
        self.segment_size = segment_size

    def __len__(self):
        return len(self.items)

    def __getitem__(self, ind):
        path, text = self.items[ind]
        audio, _ = torchaudio.load(path)

        if self.segment_size is not None:
            if audio.shape[-1] < self.segment_size:
                audio = F.pad(audio, (0, self.segment_size - audio.shape[-1]))
            start = random.randint(0, audio.shape[-1] - self.segment_size)
            audio = audio[:, start : start + self.segment_size]

        return {"audio": audio, "text": text, "audio_path": str(path)}
