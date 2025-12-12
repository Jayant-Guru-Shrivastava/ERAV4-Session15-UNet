import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class Down(nn.Module):
    """Downscaling with MaxPool or Strided Convolution then DoubleConv"""
    def __init__(self, in_channels, out_channels, mode='maxpool'):
        super().__init__()
        if mode == 'maxpool':
            self.down = nn.Sequential(
                nn.MaxPool2d(2),
                DoubleConv(in_channels, out_channels)
            )
        elif mode == 'strided_conv':
            self.down = nn.Sequential(
                nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=1, bias=False), # Strided Conv
                nn.BatchNorm2d(in_channels),
                nn.ReLU(inplace=True),
                DoubleConv(in_channels, out_channels)
            )
        else:
            raise ValueError(f"Unknown downsample mode: {mode}")

    def forward(self, x):
        return self.down(x)

class Up(nn.Module):
    """Upscaling then DoubleConv"""
    def __init__(self, in_channels, out_channels, mode='transpose'):
        super().__init__()

        # if bilinear, use the normal convolutions to reduce the number of channels
        if mode == 'transpose':
             self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
             self.conv = DoubleConv(in_channels, out_channels)
        elif mode == 'upsampling':
            self.up = nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
                nn.Conv2d(in_channels, in_channels // 2, kernel_size=1, padding=0, bias=False) # reduce channels
            )
            self.conv = DoubleConv(in_channels, out_channels)
        else:
             raise ValueError(f"Unknown upsample mode: {mode}")

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # input is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        # if you have padding issues, see
        # https://github.com/HaiyongJiang/U-Net-Pytorch-Unstructured-Buggy/commit/0e854509c2cea854e247a9c615f175f76fbb2e3a
        # https://github.com/xiaopeng-liao/Pytorch-UNet/commit/8ebac70e633bac59fc22bb5195e513d5832fb3bd
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self, n_channels, n_classes, downsample_mode='maxpool', upsample_mode='transpose'):
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.downsample_mode = downsample_mode
        self.upsample_mode = upsample_mode

        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128, mode=downsample_mode)
        self.down2 = Down(128, 256, mode=downsample_mode)
        self.down3 = Down(256, 512, mode=downsample_mode)
        self.down4 = Down(512, 1024, mode=downsample_mode)
        
        # Determine in_channels for up blocks
        # Down4 outputs 1024 channels. 
        # Up4 takes 1024, concats with down3 (512) -> should handle correctly.
        # My Up block logic:
        #   transpose/upsample reduces 1024 -> 512
        #   cat with 512 -> 1024
        #   DoubleConv(1024, 512)
        
        self.up1 = Up(1024, 512, mode=upsample_mode)
        self.up2 = Up(512, 256, mode=upsample_mode)
        self.up3 = Up(256, 128, mode=upsample_mode)
        self.up4 = Up(128, 64, mode=upsample_mode)
        self.outc = OutConv(64, n_classes)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return logits
