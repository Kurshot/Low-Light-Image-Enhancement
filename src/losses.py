"""Training loss for v2:   L = L1 + lambda * (1 - SSIM)

- L1 (mean absolute error) compares every pixel with the target; it drives overall
  brightness and colour to the right values.
- SSIM compares local brightness, contrast and structure; (1 - SSIM) is 0 for a perfect
  match. It penalises blur and noise that L1 alone tolerates.
- lambda balances the two terms (lambda = 0 means plain L1).

SSIM here uses the same settings as the evaluation metric (src/metrics.py): 11x11
Gaussian window, sigma = 1.5, K1 = 0.01, K2 = 0.03, data range 1, averaged over RGB.
It is written in PyTorch so it is differentiable. Unlike skimage it only uses windows
that lie completely inside the image ('valid'), so values can differ slightly at the
borders; the reported metrics always come from src/metrics.py.
"""
import torch
import torch.nn.functional as F

_WINDOWS = {}


def _gaussian_window(device, dtype, size=11, sigma=1.5):
    key = (device, dtype, size, sigma)
    if key not in _WINDOWS:
        coords = torch.arange(size, dtype=torch.float64) - (size - 1) / 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g = g / g.sum()
        w = (g[:, None] @ g[None, :]).to(device=device, dtype=dtype)
        _WINDOWS[key] = w.expand(3, 1, size, size).contiguous()
    return _WINDOWS[key]


def ssim(pred, target, reduce=True):
    """SSIM of (B, 3, H, W) tensors in [0, 1]. Returns the mean, or one value per image."""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    w = _gaussian_window(pred.device, pred.dtype)

    def blur(x):
        return F.conv2d(x, w, groups=3)

    mu_x, mu_y = blur(pred), blur(target)
    sxx = blur(pred * pred) - mu_x ** 2
    syy = blur(target * target) - mu_y ** 2
    sxy = blur(pred * target) - mu_x * mu_y
    s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    per_image = s.mean(dim=(1, 2, 3))
    return per_image.mean() if reduce else per_image


class L1SSIMLoss(torch.nn.Module):
    def __init__(self, lambda_ssim=0.5):
        super().__init__()
        self.lambda_ssim = float(lambda_ssim)

    def forward(self, pred, target):
        """Returns (total loss, dict of the parts for logging)."""
        l1 = F.l1_loss(pred, target)
        if self.lambda_ssim == 0:
            return l1, {"l1": float(l1.detach()), "ssim": float("nan")}
        s = ssim(pred.float(), target.float())  # SSIM in float32 even under mixed precision
        total = l1 + self.lambda_ssim * (1 - s)
        return total, {"l1": float(l1.detach()), "ssim": float(s.detach())}
