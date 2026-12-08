from itertools import repeat

from hydra.utils import instantiate

from src.datasets.collate import collate_fn
from src.utils.init_utils import set_worker_seed


def inf_loop(dataloader):
    for loader in repeat(dataloader):
        yield from loader


def get_dataloaders(config):
    dataloaders = {}
    for part in config.datasets.keys():
        dataset = instantiate(config.datasets[part])

        dataloaders[part] = instantiate(
            config.dataloader[part],
            dataset=dataset,
            collate_fn=collate_fn,
            drop_last=(part == "train"),
            shuffle=(part == "train"),
            worker_init_fn=set_worker_seed,
        )

    return dataloaders
