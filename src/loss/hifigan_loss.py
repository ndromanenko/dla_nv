import torch
import torch.nn.functional as F


def discriminator_loss(real_scores, fake_scores):
    loss = 0

    for real, fake in zip(real_scores, fake_scores):
        loss_real = ((real - 1) ** 2).mean()
        loss_fake = (fake ** 2).mean()

        loss += loss_real + loss_fake

    return loss


def generator_loss(fake_scores):
    loss = 0

    for fake in fake_scores:
        loss += ((fake - 1) ** 2).mean()

    return loss


def feature_matching_loss(real_features, fake_features):
    loss = 0

    for real_maps, fake_maps in zip(real_features, fake_features):
        for real, fake in zip(real_maps, fake_maps):
            loss += F.l1_loss(fake, real.detach())

    return loss
