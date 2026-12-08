"""The networks and the losses of the EfficientAD worker (``ano-efficientad``), torch.

EfficientAD (Batzner et al., WACV 2024) has three small convolutional networks that read a 256 x 256 image:

- the **teacher**, a patch description network (PDN) distilled from a large network trained on ImageNet; its
  pretrained weights are kept as they are (``pdn``);
- the **student**, a PDN of the same shape with twice the output channels, trained on the Normal images to
  reproduce the teacher's output; the first half of its channels imitates the teacher, the second half the
  autoencoder;
- the **autoencoder**, trained to reproduce the teacher's output through a bottleneck (``autoencoder``); it
  catches the logical anomalies the student, which only sees small patches, cannot.

A defect makes the student (or the autoencoder) disagree with the teacher. ``hard_loss`` is the loss on the
hardest 0.1% of the elements of the Normal patches (as in the paper) and the penalty on other images keeps
the student from imitating the teacher outside the Normal ones.

The module imports torch, so it runs in the ML Python only. The layers of ``PDN`` are named as in the files
of the authors, so their weights load by name.
"""

import torch
from torch import nn

OUT_CHANNELS = 384
SIZE = 256  # the side of the input the networks are built for
HARD_QUANTILE = 0.999  # the patches whose distance is above this quantile train the student ("hard mining")
PAD = 3  # padding of the first two convolutions, so the map is the input over 4 (64 x 64)


class PDN(nn.Module):  # type: ignore[misc,unused-ignore]
    """The patch description network, with the layer names of the authors' files (``conv1`` ...).

    Args:
        model: ``small`` (four convolutions, a 256 x 256 image gives ``(out_channels, 64, 64)``) or
            ``medium`` (six).
        out_channels: the output channels (the teacher has 384, the student twice that).

    Raises:
        ValueError: for another model.
    """

    def __init__(self, model: str, out_channels: int = OUT_CHANNELS) -> None:
        super().__init__()
        if model not in ("small", "medium"):
            raise ValueError(f"unknown PDN: {model}")
        self.medium = model == "medium"
        wide, deep = (256, 512) if self.medium else (128, 256)
        self.conv1 = nn.Conv2d(3, wide, 4, padding=PAD)
        self.conv2 = nn.Conv2d(wide, deep, 4, padding=PAD)
        self.pool = nn.AvgPool2d(2, 2, padding=1)
        if self.medium:
            self.conv3 = nn.Conv2d(deep, deep, 1)
            self.conv4 = nn.Conv2d(deep, deep, 3, padding=1)
            self.conv5 = nn.Conv2d(deep, OUT_CHANNELS, 4)
            self.conv6 = nn.Conv2d(OUT_CHANNELS, out_channels, 1)
        else:
            self.conv3 = nn.Conv2d(deep, deep, 3, padding=1)
            self.conv4 = nn.Conv2d(deep, out_channels, 4)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Describe the patches of an image.

        Args:
            image: ``(B, 3, 256, 256)``.

        Returns:
            ``(B, out_channels, 64, 64)``.
        """
        x = self.pool(torch.relu(self.conv1(image)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = torch.relu(self.conv3(x))
        if not self.medium:
            small: torch.Tensor = self.conv4(x)
            return small
        x = torch.relu(self.conv5(torch.relu(self.conv4(x))))
        medium: torch.Tensor = self.conv6(x)
        return medium


def pdn(model: str, out_channels: int = OUT_CHANNELS) -> PDN:
    """Build the patch description network.

    Args:
        model: ``small`` or ``medium``.
        out_channels: the output channels.

    Returns:
        The network.
    """
    return PDN(model, out_channels)


def conv_up(size: int, channels: int, kernel: int, padding: int, dropout: bool) -> nn.Sequential:
    """Build one decoder block: bilinear resize, convolution, ReLU and optional dropout.

    Args:
        size: the side the block resizes to.
        channels: input and output channels of the convolution.
        kernel: its kernel.
        padding: its padding.
        dropout: whether to add dropout (0.2).

    Returns:
        The block.
    """
    layers: list[nn.Module] = [
        nn.Upsample(size=size, mode="bilinear"),
        nn.Conv2d(channels, channels, kernel, padding=padding),
        nn.ReLU(inplace=True),
    ]
    if dropout:
        layers.append(nn.Dropout(0.2))
    return nn.Sequential(*layers)


def autoencoder(out_channels: int = OUT_CHANNELS) -> nn.Sequential:
    """Build the autoencoder: six strided convolutions to a 1 x 1 code, then a decoder back to 64 x 64.

    Args:
        out_channels: the output channels (those of the teacher).

    Returns:
        The network: a 256 x 256 image gives ``(out_channels, 64, 64)``.
    """
    encoder = [
        nn.Conv2d(3, 32, 4, stride=2, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(32, 32, 4, stride=2, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(32, 64, 4, stride=2, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(64, 64, 4, stride=2, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(64, 64, 4, stride=2, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(64, 64, 8),
    ]
    decoder = [
        conv_up(3, 64, 4, 2, True),
        conv_up(8, 64, 4, 2, True),
        conv_up(15, 64, 4, 2, True),
        conv_up(32, 64, 4, 2, True),
        conv_up(63, 64, 4, 2, True),
        conv_up(127, 64, 4, 2, True),
        nn.Upsample(size=SIZE // 4, mode="bilinear"),
        nn.Conv2d(64, 64, 3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(64, out_channels, 3, padding=1),
    ]
    return nn.Sequential(*encoder, *decoder)


def hard_loss(teacher: torch.Tensor, student: torch.Tensor) -> torch.Tensor:
    """Give the loss of the student on the hardest patches of the Normal image.

    Args:
        teacher: ``(B, C, h, w)``, the normalised output of the teacher.
        student: ``(B, C, h, w)``, the part of the student's output that imitates the teacher.

    Returns:
        The mean squared distance over the elements at or above the ``HARD_QUANTILE`` of the distances.
    """
    distance = (teacher - student) ** 2
    threshold = torch.quantile(distance.flatten(), HARD_QUANTILE)
    return distance[distance >= threshold].mean()


def maps(teacher: torch.Tensor, student: torch.Tensor, ae: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Give the two disagreement maps of an image.

    Args:
        teacher: ``(B, C, h, w)``, the normalised output of the teacher.
        student: ``(B, 2C, h, w)``, the output of the student.
        ae: ``(B, C, h, w)``, the output of the autoencoder.

    Returns:
        ``(student map, autoencoder map)``, each ``(B, h, w)``: the student's distance to the teacher, and
        the student's (second half) distance to the autoencoder.
    """
    channels = teacher.shape[1]
    local = ((teacher - student[:, :channels]) ** 2).mean(dim=1)
    logical = ((ae - student[:, channels:]) ** 2).mean(dim=1)
    return local, logical
