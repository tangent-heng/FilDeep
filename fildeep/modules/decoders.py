import torch
import torch.nn as nn


class CharacteristicLineDecoder(nn.Module):
    """CLD: decode processor tokens back to the final characteristic line."""

    def __init__(self, dim=3, seq_length=60, emb_dim=64, output_length=300):
        super().__init__()
        self.dim = dim
        self.seq_length = seq_length
        self.output_length = output_length
        points_per_region = output_length // seq_length

        self.re_emb_nn = nn.Conv1d(emb_dim, dim, 1)
        self.re_local_region_nn = nn.ModuleList(
            [nn.Conv1d(1, points_per_region, 1) for _ in range(seq_length)]
        )
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, tokens):
        regions = list(torch.chunk(tokens, self.seq_length, dim=1))
        for index, region_layer in enumerate(self.re_local_region_nn):
            regions[index] = self.relu(region_layer(regions[index])).transpose(1, 2)
        line = torch.cat(regions, dim=2)
        return self.sigmoid(self.re_emb_nn(line))


class CrossSectionDecoder(nn.Module):
    """CSD: reconstruct cross-section SDF images from CSE features."""

    def __init__(self):
        super().__init__()
        hiddens = [512 // 2**index for index in range(8)]
        front_layers = []

        for index in range(len(hiddens) - 1):
            front_layers.append(
                nn.Sequential(
                    nn.ConvTranspose2d(
                        hiddens[index],
                        hiddens[index + 1],
                        kernel_size=4,
                        stride=2,
                        padding=1,
                    ),
                    nn.BatchNorm2d(hiddens[index + 1]),
                    nn.ReLU(),
                )
            )

        self.decoder_front = nn.Sequential(*front_layers)
        self.decoder_rear = nn.Sequential(
            nn.ConvTranspose2d(hiddens[-1], hiddens[-1], kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(hiddens[-1]),
            nn.ReLU(),
            nn.Conv2d(hiddens[-1], out_channels=1, kernel_size=1, stride=1),
            nn.Sigmoid(),
        )

    def forward(self, section_feature):
        section = self.decoder_front(section_feature)
        section = nn.functional.interpolate(section, scale_factor=(2, 1), mode="bilinear")
        return self.decoder_rear(section)
