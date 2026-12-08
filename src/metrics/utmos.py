import torch
import torchaudio.functional as AF
from utmos_pytorch import UTMOSScoreTorch


class UTMOSMetric:
    def __init__(self, device):
        self.model = UTMOSScoreTorch(device=device)

    @torch.no_grad()
    def __call__(self, audio, sample_rate):
        audio = AF.resample(audio, sample_rate, 16000)
        return self.model.score(audio).mean().item()
