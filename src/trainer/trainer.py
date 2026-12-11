from itertools import chain

import torch.nn.functional as F

from src.logger.utils import plot_spectrogram
from src.loss.hifigan_loss import (
    discriminator_loss,
    feature_matching_loss,
    generator_loss,
)
from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer


class Trainer(BaseTrainer):
    def process_batch(self, batch, metrics: MetricTracker):
        batch = self.move_batch_to_device(batch)
        audio = batch["audio"]

        mel = self.mel(audio.squeeze(1))
        audio_fake = self.generator(mel)[..., : audio.shape[-1]]
        mel_fake = self.mel(audio_fake.squeeze(1))
        mel_loss = F.l1_loss(mel_fake, mel)

        batch.update(
            mel=mel, audio_fake=audio_fake, mel_fake=mel_fake, mel_loss=mel_loss
        )

        if not self.is_train:
            metrics.update("mel_loss", mel_loss.item())
            metrics.update(
                "utmos", self.utmos(audio_fake.squeeze(1), self.mel.config.sr)
            )
            return batch

        self.optimizer_d.zero_grad()
        loss_d = 0
        for discriminator in (self.mpd, self.msd):
            real_scores, _ = discriminator(audio)
            fake_scores, _ = discriminator(audio_fake.detach())
            loss_d = loss_d + discriminator_loss(real_scores, fake_scores)
        loss_d.backward()
        grad_norm_d = self._get_grad_norm(
            chain(self.mpd.parameters(), self.msd.parameters())
        )
        self.optimizer_d.step()

        self.optimizer_g.zero_grad()
        adv_loss = 0
        fm_loss = 0
        for discriminator in (self.mpd, self.msd):
            _, real_features = discriminator(audio)
            fake_scores, fake_features = discriminator(audio_fake)
            adv_loss = adv_loss + generator_loss(fake_scores)
            fm_loss = fm_loss + feature_matching_loss(real_features, fake_features)

        loss_g = (
            adv_loss
            + self.config.loss_weights.fm * fm_loss
            + self.config.loss_weights.mel * mel_loss
        )
        loss_g.backward()
        grad_norm_g = self._get_grad_norm(self.generator.parameters())
        self.optimizer_g.step()

        batch.update(loss_d=loss_d, loss_g=loss_g, adv_loss=adv_loss, fm_loss=fm_loss)

        for loss_name in self.config.writer.loss_names:
            metrics.update(loss_name, batch[loss_name].item())
        metrics.update("grad_norm_g", grad_norm_g)
        metrics.update("grad_norm_d", grad_norm_d)

        return batch

    def _log_batch(self, batch_idx, batch, mode="train"):
        sample_rate = self.mel.config.sr
        self.writer.add_audio("audio", batch["audio"][0], sample_rate=sample_rate)
        self.writer.add_audio(
            "audio_fake", batch["audio_fake"][0], sample_rate=sample_rate
        )
        self.writer.add_image("mel", plot_spectrogram(batch["mel"][0].detach().cpu()))
        self.writer.add_image(
            "mel_fake", plot_spectrogram(batch["mel_fake"][0].detach().cpu())
        )
