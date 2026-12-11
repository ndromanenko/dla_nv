import warnings
from itertools import chain

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from src.datasets.data_utils import get_dataloaders
from src.metrics import UTMOSMetric
from src.trainer import Trainer
from src.transforms.mel import MelSpectrogram, MelSpectrogramConfig
from src.utils.init_utils import set_random_seed, setup_saving_and_logging

warnings.filterwarnings("ignore", category=UserWarning)


@hydra.main(version_base=None, config_path="src/configs", config_name="hifigan")
def main(config):
    set_random_seed(config.trainer.seed)

    project_config = OmegaConf.to_container(config)
    logger = setup_saving_and_logging(config)
    writer = instantiate(config.writer, logger, project_config)

    if config.trainer.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = config.trainer.device

    dataloaders = get_dataloaders(config)

    generator = instantiate(config.model.generator).to(device)
    mpd = instantiate(config.model.mpd).to(device)
    msd = instantiate(config.model.msd).to(device)
    logger.info(generator)

    mel = MelSpectrogram(MelSpectrogramConfig()).to(device)
    utmos = UTMOSMetric(device)

    optimizer_g = instantiate(config.optimizer, params=generator.parameters())
    optimizer_d = instantiate(
        config.optimizer, params=chain(mpd.parameters(), msd.parameters())
    )
    lr_scheduler_g = instantiate(config.lr_scheduler, optimizer=optimizer_g)
    lr_scheduler_d = instantiate(config.lr_scheduler, optimizer=optimizer_d)

    trainer = Trainer(
        generator=generator,
        mpd=mpd,
        msd=msd,
        mel=mel,
        utmos=utmos,
        optimizer_g=optimizer_g,
        optimizer_d=optimizer_d,
        lr_scheduler_g=lr_scheduler_g,
        lr_scheduler_d=lr_scheduler_d,
        config=config,
        device=device,
        dataloaders=dataloaders,
        epoch_len=config.trainer.get("epoch_len"),
        logger=logger,
        writer=writer,
        skip_oom=config.trainer.get("skip_oom", True),
    )

    trainer.train()


if __name__ == "__main__":
    main()
