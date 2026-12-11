from pathlib import Path

import torchaudio
from torch.utils.data import Dataset


class CustomDirDataset(Dataset):
    def __init__(self, data_dir, sample_rate=22050):
        self.paths = sorted(Path(data_dir, "transcriptions").glob("*.txt"))
        self.audio_dir = Path(data_dir, "gt_audio")
        self.sample_rate = sample_rate

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, ind):
        path = self.paths[ind]
        item = {"name": path.stem, "text": path.read_text().strip()}

        audio_path = self.audio_dir / f"{path.stem}.wav"
        if audio_path.exists():
            audio, sr = torchaudio.load(audio_path)
            item["audio"] = torchaudio.functional.resample(
                audio.mean(0), sr, self.sample_rate
            )

        return item
