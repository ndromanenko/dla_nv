# HiFi-GAN: нейронный вокодер

<p align="center">
  <a href="#ссылки">Ссылки</a> •
  <a href="#установка">Установка</a> •
  <a href="#обучение">Обучение</a> •
  <a href="#синтез">Синтез</a>
</p>

## Ссылки

- [Отчёт](https://www.comet.com/niki-romanenko/hifigan/reports/ToOaDO9aEt31nXH0nlPiiExDr)
- [Логи обучения в CometML](https://www.comet.com/niki-romanenko/hifigan)
- [Модель](https://huggingface.co/romanenko02/hifigan) — скачивается скриптом `uv run python download_model.py` в `checkpoints/hifigan_seg32k.pth`
- [Тестовые данные](https://drive.google.com/file/d/1ciW0ftC28mdDpbvDrB443aTIAAIlSjBV/view?usp=sharing)

## Установка

```bash
git clone https://github.com/ndromanenko/dla_nv.git
cd dla_nv
pip install uv
uv python install 3.12
uv sync --python 3.12 --locked
```

## Обучение

Датасет [LJSpeech](https://keithito.com/LJ-Speech-Dataset/) распаковать в `data/LJSpeech-1.1`.

```bash
uv run comet login
uv run train.py writer.run_name=hifigan_seg32k datasets.train.segment_size=32768 dataloader.train.batch_size=16 trainer.n_epochs=150
```

## Синтез

Инференс показан в `demo.ipynb`: загрузите ноутбук в Google Colab с GPU и запускайте ячейки по порядку.

Папка с данными в формате CustomDir (`gt_audio` нужен только для ресинтеза):

```
DATA_DIR
├── transcriptions   # UtteranceID.txt
└── gt_audio         # UtteranceID.wav
```

```bash
# чекпоинт в checkpoints/hifigan_seg32k.pth
uv run python download_model.py

# текст -> Tacotron2 -> HiFi-GAN, файлы <UtteranceID>.wav в save_dir
uv run synthesize.py datasets.test.data_dir=<DATA_DIR> save_dir=data/synthesized

# текст из командной строки, файл text.wav
uv run synthesize.py 'text="Hello, world."'

# ресинтез по gt_audio
uv run synthesize.py datasets.test.data_dir=<DATA_DIR> resynthesize=True

# UTMOS по папке с аудио
uv run calc_metrics.py --audio_dir data/synthesized
```

Для фраз длиннее ~35 с увеличьте `max_decoder_steps` (по умолчанию 3000).
