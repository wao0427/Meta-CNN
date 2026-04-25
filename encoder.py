"""
CNN 编码器（ResNet / Res2Net 骨干）
"""

import math
import torch
import torch.nn as nn

try:
    import timm
except ImportError:
    timm = None
import torchvision.models as models


class SimpleResNetEncoder(nn.Module):
    def __init__(self, backbone='resnet34', pretrained=True):
        super().__init__()
        # 兼容新旧版本的torchvision
        try:
            # 新版本使用weights参数
            if backbone == 'resnet34':
                if pretrained:
                    base = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
                else:
                    base = models.resnet34(weights=None)
                self.out_channels = [64, 64, 128, 256, 512]
            elif backbone == 'resnet50':
                if pretrained:
                    base = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
                else:
                    base = models.resnet50(weights=None)
                self.out_channels = [64, 256, 512, 1024, 2048]
            else:
                raise ValueError(f"Unsupported backbone: {backbone}")
        except AttributeError:
            # 旧版本使用pretrained参数
            if backbone == 'resnet34':
                base = models.resnet34(pretrained=pretrained)
                self.out_channels = [64, 64, 128, 256, 512]
            elif backbone == 'resnet50':
                base = models.resnet50(pretrained=pretrained)
                self.out_channels = [64, 256, 512, 1024, 2048]
            else:
                raise ValueError(f"Unsupported backbone: {backbone}")
        
        self.layer0 = nn.Sequential(base.conv1, base.bn1, base.relu)
        self.pool = base.maxpool
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4

    def forward(self, x):
        c1 = self.layer0(x)         # 1/2
        x = self.pool(c1)           # 1/4
        c2 = self.layer1(x)         # 1/4
        c3 = self.layer2(c2)        # 1/8
        c4 = self.layer3(c3)        # 1/16
        c5 = self.layer4(c4)        # 1/32 (不直接用在 decoder 中)
        # 返回 [c1, c2, c3, c4]，通道数依次为 64, 64, 128, 256 (resnet34)
        # 或 64, 256, 512, 1024 (resnet50)
        # 使用 1/16 而不是 1/32，保留更多中高层语义信息，对复杂形状/中尺度息肉更友好
        return [c1, c2, c3, c4]


class Bottle2neck(nn.Module):
    """
    Res2Net 核心模块：层内多尺度特征提取
    
    作用（解决瓶颈3-鲁棒性有限）：
    - 将通道划分为多个子分支（scale 个分支）
    - 通过层内残差连接（prev + cur）实现自适应多尺度特征组合
    - 在几乎不增加参数的情况下显著扩大有效感受野
    - 提高网络对不同尺度息肉的适应能力
    """
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, base_width=26, scale=4, stype='normal'):
        super().__init__()
        if scale < 2:
            raise ValueError("Res2Net scale must be >=2")
        width = int(math.floor(planes * (base_width / 64.0)))
        self.conv1 = nn.Conv2d(inplanes, width * scale, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width * scale)
        self.convs = nn.ModuleList([
            nn.Conv2d(width, width, kernel_size=3, stride=stride if i == 0 else 1, padding=1, bias=False)
            for i in range(scale - 1)
        ])
        self.bns = nn.ModuleList([nn.BatchNorm2d(width) for _ in range(scale - 1)])
        self.conv3 = nn.Conv2d(width * scale, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.scale = scale
        self.width = width
        self.stride = stride
        self.stype = stype
        self.pool = nn.AvgPool2d(kernel_size=3, stride=stride, padding=1) if stride > 1 else None

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        spx = torch.chunk(out, self.scale, dim=1)
        outputs = []
        for i in range(self.scale):
            if i == 0:
                sp = spx[i]
            else:
                prev = outputs[-1]
                cur = spx[i]
                if self.stype == 'stage' and self.pool is not None:
                    # align spatial sizes when the block downsamples
                    cur = self.pool(cur)
                sp = prev + cur

            if i == self.scale - 1:
                outputs.append(sp)
            else:
                sp = self.convs[i](sp)
                sp = self.bns[i](sp)
                sp = self.relu(sp)
                outputs.append(sp)

        out = torch.cat(outputs, dim=1)
        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)
        return out


class Res2NetEncoder(nn.Module):
    """
    Res2Net-50 encoder (deep stem, avg-down) compatible with official weights.
    
    作用（解决瓶颈3-鲁棒性与泛化能力有限）：
    - Res2Net 的核心模块 Bottle2neck 实现了层内的多尺度特征提取
    - 通过将通道划分为多个子分支，并通过层内残差连接实现自适应多尺度特征组合
    - 在几乎不增加参数的情况下显著扩大有效感受野
    - 能够显著提高网络对不同尺度息肉的适应能力，是提升鲁棒性的基础
    """

    def __init__(self, layers=(3, 4, 6, 3), base_width=26, scale=4, weights_path=None):
        super().__init__()
        self.inplanes = 64
        self.base_width = base_width
        self.scale = scale

        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
        )
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(64, layers[0])
        self.layer2 = self._make_layer(128, layers[1], stride=2)
        self.layer3 = self._make_layer(256, layers[2], stride=2)
        self.layer4 = self._make_layer(512, layers[3], stride=2)

        if weights_path:
            state = torch.load(weights_path, map_location='cpu', weights_only=False)
            if 'state_dict' in state:
                state = state['state_dict']
            state = {k.replace('module.', ''): v for k, v in state.items()}
            self.load_state_dict(state, strict=False)

    def _make_layer(self, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * Bottle2neck.expansion:
            downsample = nn.Sequential(
                nn.Identity() if stride == 1 else nn.AvgPool2d(kernel_size=stride, stride=stride, ceil_mode=True),
                nn.Conv2d(self.inplanes, planes * Bottle2neck.expansion, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(planes * Bottle2neck.expansion),
            )

        layers = []
        layers.append(
            Bottle2neck(
                self.inplanes, planes, stride=stride, downsample=downsample,
                base_width=self.base_width, scale=self.scale, stype='stage'
            )
        )
        self.inplanes = planes * Bottle2neck.expansion
        for _ in range(1, blocks):
            layers.append(
                Bottle2neck(
                    self.inplanes, planes, base_width=self.base_width, scale=self.scale, stype='normal'
                )
            )
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        c1 = self.relu(x)          # 1/2
        x = self.maxpool(c1)       # 1/4
        c2 = self.layer1(x)        # 1/4
        c3 = self.layer2(c2)       # 1/8
        c4 = self.layer3(c3)       # 1/16
        c5 = self.layer4(c4)       # 1/32 (不直接用在 decoder 中)
        # 返回 [c1, c2, c3, c4]，通道数依次为 64, 256, 512, 1024 (Res2Net-50)
        # 使用 1/16 而不是 1/32，保留更多中高层语义信息，对复杂形状/中尺度息肉更友好
        return [c1, c2, c3, c4]

