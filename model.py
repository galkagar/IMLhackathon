import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """
    Standard two-convolution residual block.

        out = ReLU( F(x) + shortcut(x) )
        F(x) = BN(Conv(ReLU(BN(Conv(x)))))

    The skip connection is the point. Without it, gradients have to survive
    multiplication through every layer on the way back, and deep stacks of
    plain convolutions get harder to train the deeper they go. The addition
    gives gradients a path straight through, so depth stops being a
    liability. That is what lets this network be ~4x deeper than the
    previous one and still converge.

    When the block changes channel count or spatial size, the shortcut
    cannot be an identity — the shapes do not match — so a 1x1 convolution
    projects x to the right shape. That is the only job of `self.shortcut`.
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3,
            stride=stride, padding=1, bias=False,   # bias is redundant before BN
        )
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3,
            stride=1, padding=1, bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU(inplace=True)

        # Identity shortcut when shapes already match, 1x1 projection when not.
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        out = out + identity          # the residual connection
        return self.relu(out)


class ModelArchitecture(nn.Module):
    """
    Compact residual CNN for 20-class bird classification, trained from
    scratch.

    Design notes:

    * The stem downsamples early (224 -> 112 -> 56) because convolution cost
      scales with H*W, so full-resolution layers burn most of a naive
      network's compute for the least capacity. One full convolution is kept
      at 112 as a compromise: enough processing at meaningful resolution to
      not discard fine detail immediately, without paying the ruinous price
      of working at 224.

    * Four stages of two residual blocks each, doubling channels and halving
      resolution per stage: 56 -> 28 -> 14 -> 7, and 32 -> 64 -> 128 -> 256.
      Capacity lives at low resolution, where channels are cheap in FLOPs.

    * Result: ~2.8M parameters (vs ~425k before) at roughly 0.75x the
      multiply-accumulates. More capacity AND less compute per image, which
      is the whole reason for the restructure.

    Input:  [batch, 3, 224, 224]
    Output: [batch, 20] logits
    """

    def __init__(self, num_classes: int = 20, dropout: float = 0.2):
        super().__init__()

        # 224 -> 112 -> (one full conv here) -> 56
        #
        # The stride-2 conv gets off 224x224 immediately, because a single
        # 3x3 conv at that resolution with 32 channels costs ~462M MACs —
        # more than this entire network. But dropping straight to 56 throws
        # away detail before anything has looked at it, so we spend one full
        # convolution at 112 first. That costs ~116M and is the difference
        # between 0.59x and 0.75x the old network's compute.
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(kernel_size=2),
        )

        self.stage1 = nn.Sequential(          # 56x56, 32 ch
            ResidualBlock(32, 32),
            ResidualBlock(32, 32),
        )
        self.stage2 = nn.Sequential(          # 28x28, 64 ch
            ResidualBlock(32, 64, stride=2),
            ResidualBlock(64, 64),
        )
        self.stage3 = nn.Sequential(          # 14x14, 128 ch
            ResidualBlock(64, 128, stride=2),
            ResidualBlock(128, 128),
        )
        self.stage4 = nn.Sequential(          # 7x7, 256 ch
            ResidualBlock(128, 256, stride=2),
            ResidualBlock(256, 256),
        )

        # Global average pool collapses 256x7x7 -> 256, one number per
        # learned feature, discarding where in the image it fired.
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """
        Kaiming init for conv layers (calibrated for ReLU), plus the standard
        residual trick: zero the final BatchNorm scale in every block so each
        block starts as an identity function. The network then begins
        training as if it were shallow and grows into its depth, which makes
        early epochs noticeably better behaved.
        """
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1.0)
                nn.init.constant_(module.bias, 0.0)

        for module in self.modules():
            if isinstance(module, ResidualBlock):
                nn.init.constant_(module.bn2.weight, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return self.classifier(x)