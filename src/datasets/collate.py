from torch.nn.utils.rnn import pad_sequence


def collate_fn(dataset_items: list[dict]):
    audio = pad_sequence(
        [item["audio"].squeeze(0) for item in dataset_items], batch_first=True
    )

    return {
        "audio": audio.unsqueeze(1),
        "text": [item["text"] for item in dataset_items],
        "audio_path": [item["audio_path"] for item in dataset_items],
    }
