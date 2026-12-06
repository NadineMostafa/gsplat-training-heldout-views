"""Photometric loss for fitting splats to native-resolution RGB."""

import torch
from torch.nn import functional as F


def foreground_loss(
    depth: torch.Tensor, alpha: torch.Tensor, pixels: torch.Tensor, reference: torch.Tensor,
) -> torch.Tensor:
    """Penalize opacity where rendered depth falls far in front of a COLMAP track."""
    x, y = pixels.unbind(dim=-1)
    relative_depth = depth[0, y, x] / reference
    return (alpha[0, y, x] * (1 - 2 * relative_depth).relu().square()).mean()


class PhotometricLoss(torch.nn.Module):
    """Mix L1 and valid-window SSIM with the gsplat example's 80/20 weights."""

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        offsets = torch.arange(-5, 6, dtype=torch.float32, device=device)
        weights = torch.exp(-0.5 * (offsets / 1.5).square())
        self.register_buffer("window", weights / weights.sum())

    def forward(self, rgb: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # A channel is an independent sample, so all five moment images can
        # share the same separable Gaussian filter.
        x = rgb.movedim(-1, 1)
        y = target.movedim(-1, 1)
        moments = torch.cat((x, y, x.square(), y.square(), x * y), dim=1)
        moments = moments.flatten(0, 1).unsqueeze(1)
        moments = F.conv2d(moments, self.window.view(1, 1, 1, 11))
        moments = F.conv2d(moments, self.window.view(1, 1, 11, 1))
        moments = moments.view(x.shape[0], 5 * x.shape[1], *moments.shape[-2:])
        mean_x, mean_y, xx, yy, xy = moments.chunk(5, dim=1)
        mean_xx, mean_yy, mean_xy = mean_x.square(), mean_y.square(), mean_x * mean_y
        c1, c2 = 0.01**2, 0.03**2
        ssim = ((2 * mean_xy + c1) * (2 * (xy - mean_xy) + c2)) / (
            (mean_xx + mean_yy + c1) * (xx - mean_xx + yy - mean_yy + c2)
        )
        return 0.8 * F.l1_loss(rgb, target) + 0.2 * (1 - ssim.mean())
