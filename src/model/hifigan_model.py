import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import parametrize
from torch.nn.utils.parametrizations import spectral_norm, weight_norm


class ResBlock(nn.Module):
    def __init__(self, channels, kernel_size, negative_slope, dilations):
        super().__init__()

        self.leaky_relu = nn.LeakyReLU(negative_slope)

        self.convs_1 = nn.ModuleList(
            [
                weight_norm(
                    nn.Conv1d(
                        channels,
                        channels,
                        kernel_size,
                        dilation=d,
                        padding=d * (kernel_size - 1) // 2,
                    )
                )
                for d in dilations
            ]
        )

        self.convs_2 = nn.ModuleList(
            [
                weight_norm(
                    nn.Conv1d(
                        channels,
                        channels,
                        kernel_size,
                        dilation=1,
                        padding=(kernel_size - 1) // 2,
                    )
                )
                for _ in dilations
            ]
        )

    def forward(self, x):
        for conv1, conv2 in zip(self.convs_1, self.convs_2):
            z = self.leaky_relu(x)
            z = conv1(z)

            z = self.leaky_relu(z)
            z = conv2(z)

            x = x + z

        return x


class MRF(nn.Module):
    def __init__(self, channels, kernel_sizes, negative_slope, dilations):
        super().__init__()

        self.resblocks = nn.ModuleList(
            [ResBlock(channels, k, negative_slope, dilations) for k in kernel_sizes]
        )

    def forward(self, x):
        outputs = []

        for resblock in self.resblocks:
            outputs.append(resblock(x))

        outputs = torch.stack(outputs, dim=0)

        return outputs.mean(dim=0)


class Generator(nn.Module):
    def __init__(
        self,
        n_filters,
        kernel_size,
        upsample_kernel_sizes,
        resblock_kernel_sizes,
        hidden_channels,
        negative_slope,
        dilations,
    ):
        super().__init__()

        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.conv_pre = weight_norm(
            nn.Conv1d(
                in_channels=n_filters,
                out_channels=hidden_channels,
                kernel_size=kernel_size,
                dilation=1,
                padding=(kernel_size - 1) // 2,
            )
        )
        self.conv_post = weight_norm(
            nn.Conv1d(
                in_channels=hidden_channels // (2 ** len(upsample_kernel_sizes)),
                out_channels=1,
                kernel_size=kernel_size,
                dilation=1,
                padding=(kernel_size - 1) // 2,
            )
        )
        self.tanh = nn.Tanh()

        self.upsamples = nn.ModuleList()
        self.mrfs = nn.ModuleList()

        for i, k in enumerate(upsample_kernel_sizes):
            in_channels = hidden_channels // (2**i)
            out_channels = hidden_channels // (2 ** (i + 1))

            self.upsamples.append(
                weight_norm(
                    nn.ConvTranspose1d(
                        in_channels=in_channels,
                        out_channels=out_channels,
                        kernel_size=k,
                        stride=k // 2,
                        padding=k // 4,
                    )
                )
            )

            self.mrfs.append(
                MRF(out_channels, resblock_kernel_sizes, negative_slope, dilations)
            )

    def forward(self, x):
        x = self.conv_pre(x)

        for upsample, mrf in zip(self.upsamples, self.mrfs):
            x = self.leaky_relu(x)
            x = upsample(x)
            x = mrf(x)

        x = self.leaky_relu(x)
        x = self.conv_post(x)
        x = self.tanh(x)

        return x

    def remove_weight_norm(self):
        for module in self.modules():
            if parametrize.is_parametrized(module, "weight"):
                parametrize.remove_parametrizations(module, "weight")


class PeriodDiscriminator(nn.Module):
    def __init__(self, channels, kernel_sizes, strides, period, negative_slope):
        super().__init__()

        self.period = period
        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.convs = nn.ModuleList()

        for in_c, out_c, k, s in zip(
            channels[:-1], channels[1:], kernel_sizes, strides
        ):
            self.convs.append(
                weight_norm(
                    nn.Conv2d(
                        in_channels=in_c,
                        out_channels=out_c,
                        kernel_size=(k, 1),
                        stride=(s, 1),
                        padding=((k - 1) // 2, 0),
                    )
                )
            )

        self.conv_post = weight_norm(
            nn.Conv2d(
                in_channels=channels[-1],
                out_channels=1,
                kernel_size=(3, 1),
                stride=(1, 1),
                padding=(1, 0),
            )
        )

    def forward(self, x):
        B, C, T = x.shape

        if T % self.period != 0:
            pad = self.period - T % self.period
            x = F.pad(x, (0, pad))
            T = T + pad

        x = x.reshape(B, C, T // self.period, self.period)

        feature_maps = []

        for conv in self.convs:
            x = conv(x)
            x = self.leaky_relu(x)

            feature_maps.append(x)

        x = self.conv_post(x)
        feature_maps.append(x)

        return x, feature_maps


class MPD(nn.Module):
    def __init__(self, channels, kernel_sizes, strides, periods, negative_slope):
        super().__init__()

        self.discriminators = nn.ModuleList(
            [
                PeriodDiscriminator(
                    channels=channels,
                    kernel_sizes=kernel_sizes,
                    strides=strides,
                    period=p,
                    negative_slope=negative_slope,
                )
                for p in periods
            ]
        )

    def forward(self, x):
        all_scores = []
        all_feature_maps = []

        for discriminator in self.discriminators:
            scores, feature_maps = discriminator(x)

            all_scores.append(scores)
            all_feature_maps.append(feature_maps)

        return all_scores, all_feature_maps


class ScaleDiscriminator(nn.Module):
    def __init__(
        self,
        channels,
        kernel_sizes,
        strides,
        groups,
        negative_slope,
        use_spectral_norm=False,
    ):
        super().__init__()

        norm = spectral_norm if use_spectral_norm else weight_norm

        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.convs = nn.ModuleList()

        for in_c, out_c, k, s, g in zip(
            channels[:-1], channels[1:], kernel_sizes, strides, groups
        ):
            self.convs.append(
                norm(
                    nn.Conv1d(
                        in_channels=in_c,
                        out_channels=out_c,
                        kernel_size=k,
                        stride=s,
                        padding=(k - 1) // 2,
                        groups=g,
                    )
                )
            )

        self.conv_post = norm(
            nn.Conv1d(
                in_channels=channels[-1],
                out_channels=1,
                kernel_size=3,
                stride=1,
                padding=1,
            )
        )

    def forward(self, x):
        feature_maps = []

        for conv in self.convs:
            x = conv(x)
            x = self.leaky_relu(x)

            feature_maps.append(x)

        x = self.conv_post(x)
        feature_maps.append(x)

        return x, feature_maps


class MSD(nn.Module):
    def __init__(self, channels, kernel_sizes, strides, groups, negative_slope):
        super().__init__()

        self.discriminators = nn.ModuleList(
            [
                ScaleDiscriminator(
                    channels=channels,
                    kernel_sizes=kernel_sizes,
                    strides=strides,
                    groups=groups,
                    negative_slope=negative_slope,
                    use_spectral_norm=(i == 0),
                )
                for i in range(3)
            ]
        )

        self.avg_pool = nn.AvgPool1d(kernel_size=4, stride=2, padding=1)

    def forward(self, x):
        all_scores = []
        all_feature_maps = []

        for i, discriminator in enumerate(self.discriminators):
            if i > 0:
                x = self.avg_pool(x)

            scores, feature_maps = discriminator(x)

            all_scores.append(scores)
            all_feature_maps.append(feature_maps)

        return all_scores, all_feature_maps
