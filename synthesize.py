import warnings
from pathlib import Path

import hydra
import torch
import torchaudio
from hydra.utils import instantiate
from speechbrain.inference.TTS import Tacotron2
from tqdm.auto import tqdm

from src.transforms.mel import MelSpectrogram, MelSpectrogramConfig


@hydra.main(version_base=None, config_path="src/configs", config_name="synthesize")
def main(config):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    generator = instantiate(config.model.generator)
    checkpoint = torch.load(config.checkpoint, map_location="cpu")
    generator.load_state_dict(checkpoint["generator"])
    generator.to(device).eval()

    mel_spectrogram = MelSpectrogram(MelSpectrogramConfig()).to(device)
    tacotron2 = Tacotron2.from_hparams(
        source="speechbrain/tts-tacotron2-ljspeech",
        savedir="pretrained/tacotron2",
        overrides={"max_decoder_steps": config.max_decoder_steps},
        run_opts={"device": device},
    )

    if config.text is not None:
        items = [{"name": "text", "text": config.text}]
    else:
        items = instantiate(config.datasets.test)

    save_dir = Path(config.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for item in tqdm(items):
            if config.resynthesize:
                mel = mel_spectrogram(item["audio"].unsqueeze(0).to(device))
            else:
                mel, _, _ = tacotron2.encode_text(item["text"])

            audio = generator(mel.to(device)).squeeze(0).cpu()
            torchaudio.save(
                save_dir / f"{item['name']}.wav", audio, mel_spectrogram.config.sr
            )


if __name__ == "__main__":
    main()
