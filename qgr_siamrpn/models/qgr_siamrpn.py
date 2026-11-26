from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import TruncatedMobileNetV2


class Neck(nn.Module):
    def __init__(self, in_channels: int = 96, out_channels: int = 256) -> None:
        super().__init__()
        self.projection = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        feature = self.projection(feature)
        if feature.size(-1) < 20:
            left = (feature.size(-1) - 7) // 2
            feature = feature[:, :, left : left + 7, left : left + 7]
        return feature


def xcorr_depthwise(search: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    batch, channels = kernel.shape[:2]
    search = search.reshape(1, batch * channels, *search.shape[-2:])
    kernel = kernel.reshape(batch * channels, 1, *kernel.shape[-2:])
    output = F.conv2d(search, kernel, groups=batch * channels)
    return output.reshape(batch, channels, *output.shape[-2:])


class DepthwiseXCorrHead(nn.Module):
    def __init__(self, channels: int, output_channels: int) -> None:
        super().__init__()
        self.kernel = nn.Sequential(
            nn.Conv2d(channels, channels, 3, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.search = nn.Sequential(
            nn.Conv2d(channels, channels, 3, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, output_channels, 1),
        )

    def encode(self, template: torch.Tensor) -> torch.Tensor:
        return self.kernel(template)

    def correlate(self, encoded: torch.Tensor, search: torch.Tensor) -> torch.Tensor:
        if encoded.size(0) == 1 and search.size(0) > 1:
            encoded = encoded.expand(search.size(0), -1, -1, -1)
        return self.head(xcorr_depthwise(self.search(search), encoded))

    def forward(self, template: torch.Tensor, search: torch.Tensor) -> torch.Tensor:
        return self.correlate(self.encode(template), search)


class BaseSiamRPN(nn.Module):
    architecture = "qgr_siamrpn_base"
    exemplar_size = 127
    instance_size = 255
    score_size = 25
    stride = 8

    def __init__(
        self, anchor_num: int = 5, neck_channels: int = 256, pretrained_backbone: bool = False
    ) -> None:
        super().__init__()
        self.anchor_num = int(anchor_num)
        self.backbone = TruncatedMobileNetV2(pretrained=pretrained_backbone)
        self.neck = Neck(self.backbone.out_channels, neck_channels)
        self.cls_head = DepthwiseXCorrHead(neck_channels, 2 * self.anchor_num)
        self.loc_head = DepthwiseXCorrHead(neck_channels, 4 * self.anchor_num)
        self._cls_kernel: Optional[torch.Tensor] = None
        self._loc_kernel: Optional[torch.Tensor] = None

    def extract(self, image: torch.Tensor) -> torch.Tensor:
        return self.neck(self.backbone(image))

    def template(self, exemplar: torch.Tensor) -> None:
        feature = self.extract(exemplar)
        self._cls_kernel = self.cls_head.encode(feature)
        self._loc_kernel = self.loc_head.encode(feature)

    temple = template

    def forward(self, template_or_search: torch.Tensor, search: Optional[torch.Tensor] = None):
        if search is not None:
            zf, xf = self.extract(template_or_search), self.extract(search)
            cls = self.cls_head(zf, xf)
            loc = self.loc_head(zf, xf)
        else:
            if self._cls_kernel is None or self._loc_kernel is None:
                raise RuntimeError("Call model.template(exemplar) before search-only forward")
            xf = self.extract(template_or_search)
            cls = self.cls_head.correlate(self._cls_kernel, xf)
            loc = self.loc_head.correlate(self._loc_kernel, xf)
        if cls.shape[-2:] != (self.score_size, self.score_size):
            raise RuntimeError(f"Unexpected response size: {tuple(cls.shape[-2:])}")
        return loc, cls


class QGRSiamRPN(BaseSiamRPN):
    architecture = "qgr_siamrpn"

    def __init__(self, anchor_num: int = 5, neck_channels: int = 256) -> None:
        super().__init__(anchor_num=anchor_num, neck_channels=neck_channels)
        self.quality_head = DepthwiseXCorrHead(neck_channels, self.anchor_num)
        self._quality_kernel: Optional[torch.Tensor] = None

    def template(self, exemplar: torch.Tensor) -> None:
        feature = self.extract(exemplar)
        self._cls_kernel = self.cls_head.encode(feature)
        self._loc_kernel = self.loc_head.encode(feature)
        self._quality_kernel = self.quality_head.encode(feature)

    temple = template

    def forward_quality(
        self, template_or_search: torch.Tensor, search: Optional[torch.Tensor] = None
    ):
        if search is not None:
            zf, xf = self.extract(template_or_search), self.extract(search)
            cls = self.cls_head(zf, xf)
            loc = self.loc_head(zf, xf)
            quality = self.quality_head(zf, xf)
        else:
            if self._quality_kernel is None:
                raise RuntimeError("Call model.template(exemplar) before search-only forward")
            xf = self.extract(template_or_search)
            cls = self.cls_head.correlate(self._cls_kernel, xf)
            loc = self.loc_head.correlate(self._loc_kernel, xf)
            quality = self.quality_head.correlate(self._quality_kernel, xf)
        if quality.shape[-2:] != (self.score_size, self.score_size):
            raise RuntimeError(f"Unexpected quality response: {tuple(quality.shape[-2:])}")
        return loc, cls, quality

    def forward(self, template_or_search: torch.Tensor, search: Optional[torch.Tensor] = None):
        return super().forward(template_or_search, search)


class NoQualityWrapper(QGRSiamRPN):
    def template(self, exemplar: torch.Tensor) -> None:
        BaseSiamRPN.template(self, exemplar)

    temple = template

    def forward_quality(self, *args, **kwargs):
        raise RuntimeError("Quality head execution is disabled in this ablation preset")
