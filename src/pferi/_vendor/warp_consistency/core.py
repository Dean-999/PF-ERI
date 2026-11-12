"""Restricted pixel-coordinate warp core adapted from DenseMatching."""

# Modified from PruneTruong/DenseMatching on 2026-11-03 at the commit recorded in provenance.json.
# This LGPL-2.1 single-scale subset keeps pixel-coordinate sampling and geometric visibility only.

import torch
import torch.nn.functional as F


def _pixel_mapping(flow):
    height, width = flow.shape[-2:]
    y, x = torch.meshgrid(
        torch.arange(height, device=flow.device, dtype=flow.dtype),
        torch.arange(width, device=flow.device, dtype=flow.dtype),
        indexing="ij",
    )
    return torch.stack((x, y), dim=0).unsqueeze(0) + flow


def in_view_mask(flow):
    """Return whether flow's pixel-coordinate destinations lie inside its image."""
    mapping = _pixel_mapping(flow)
    height, width = flow.shape[-2:]
    return (
        (mapping[:, 0] >= 0)
        & (mapping[:, 0] <= width - 1)
        & (mapping[:, 1] >= 0)
        & (mapping[:, 1] <= height - 1)
    )


def warp(image, flow, *, padding_mode="zeros"):
    """Sample image at pixel coordinates ``(x, y) + flow[:, (x, y)]``."""
    height, width = image.shape[-2:]
    mapping = _pixel_mapping(flow).permute(0, 2, 3, 1)
    normalized_grid = torch.stack(
        (
            2 * mapping[..., 0] / (width - 1) - 1,
            2 * mapping[..., 1] / (height - 1) - 1,
        ),
        dim=-1,
    )
    return F.grid_sample(
        image,
        normalized_grid,
        mode="bilinear",
        padding_mode=padding_mode,
        align_corners=True,
    )
