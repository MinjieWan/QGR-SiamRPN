from __future__ import annotations

import inspect

import torch
import torch.nn as nn


def _build_torchvision_mobilenet_v2(pretrained: bool = False) -> nn.Module:
    from torchvision import models as tv_models

    sig = inspect.signature(tv_models.mobilenet_v2)
    if "weights" in sig.parameters:
        weights = tv_models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        return tv_models.mobilenet_v2(weights=weights)
    return tv_models.mobilenet_v2(pretrained=pretrained)


class TruncatedMobileNetV2(nn.Module):
    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        base = _build_torchvision_mobilenet_v2(pretrained=pretrained)
        self.features = nn.Sequential(*list(base.features.children())[:14])
        self.features[0][0].padding = (0, 0)
        self._dw(2).padding = (0, 0)
        self._dw(4).padding = (0, 0)
        self._set_dw(7, stride=1, dilation=1, padding=1)
        for index in range(8, 14):
            self._set_dw(index, stride=1, dilation=2, padding=2)
        self.out_channels = 96

    def _dw(self, index: int) -> nn.Conv2d:
        for layer in self.features[index].modules():
            if isinstance(layer, nn.Conv2d) and layer.kernel_size == (3, 3) and layer.groups == layer.in_channels:
                return layer
        raise RuntimeError(f"MobileNetV2 block {index} has no depthwise convolution")

    def _set_dw(self, index: int, *, stride: int, dilation: int, padding: int) -> None:
        layer = self._dw(index)
        layer.stride = (stride, stride)
        layer.dilation = (dilation, dilation)
        layer.padding = (padding, padding)
        if hasattr(self.features[index], "stride"):
            self.features[index].stride = stride

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.features(image)
