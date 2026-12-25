"""v2: a compact U-Net that maps a low-light image directly to the enhanced image.

Architecture (default: base_channels=32, depth=3)
  Encoder   : at every level two 3x3 convolutions (+ LeakyReLU), then 2x2 max-pooling
              halves the resolution. Channels: 32 -> 64 -> 128 -> bottleneck 256.
              Deeper levels see a larger part of the scene (larger receptive field).
  Global    : the bottleneck features are averaged over the WHOLE image, passed through
  context     a small 2-layer MLP and added back to every position. This gives each pixel
              information about the scene as a whole (e.g. "how dark is the entire image"),
              which a purely local network cannot see. v1's main failure was a single
              brightness target for every image; this branch lets v2 adapt it per image.
  Decoder   : 2x2 transposed convolutions double the resolution again; at each level the
              encoder features of the same resolution are concatenated (skip connections),
              so fine detail (edges, texture) lost by pooling is recovered.
  Output    : 1x1 convolution to 3 channels and a sigmoid, so the output is always in [0, 1].

No normalization layers (BatchNorm depends on batch statistics, and our batches range from
4 full images to ~60 small crops; leaving it out keeps the comparison between crop sizes fair).

The image is reflect-padded to a multiple of 2**depth and the output cropped back, so any
input size works (600x400 needs no padding with depth 3).

The common interface `enhance(image, cfg)` (float32 RGB, (H, W, 3), [0, 1]) loads the
checkpoint named in cfg once and then runs the model on the CPU by default.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1),
        nn.LeakyReLU(0.2, inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1),
        nn.LeakyReLU(0.2, inplace=True),
    )


class UNet(nn.Module):
    def __init__(self, base_channels=32, depth=3, global_context=True):
        super().__init__()
        self.depth = depth
        chs = [base_channels * 2 ** i for i in range(depth + 1)]  # e.g. [32, 64, 128, 256]
        self.encoders = nn.ModuleList()
        c_prev = 3
        for c in chs[:-1]:
            self.encoders.append(_conv_block(c_prev, c))
            c_prev = c
        self.bottleneck = _conv_block(chs[-2], chs[-1])
        self.global_context = global_context
        if global_context:
            self.global_mlp = nn.Sequential(
                nn.Linear(chs[-1], chs[-1]),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Linear(chs[-1], chs[-1]),
            )
        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for i in range(depth, 0, -1):
            self.ups.append(nn.ConvTranspose2d(chs[i], chs[i - 1], 2, stride=2))
            self.decoders.append(_conv_block(2 * chs[i - 1], chs[i - 1]))
        self.head = nn.Conv2d(chs[0], 3, 1)

    def forward(self, x):
        h, w = x.shape[-2:]
        m = 2 ** self.depth
        ph, pw = (-h) % m, (-w) % m
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        skips = []
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.bottleneck(x)
        if self.global_context:
            g = self.global_mlp(x.mean(dim=(-2, -1)))  # (B, C): one summary vector per image
            x = x + g[:, :, None, None]
        for up, dec, skip in zip(self.ups, self.decoders, reversed(skips)):
            x = dec(torch.cat([up(x), skip], dim=1))
        out = torch.sigmoid(self.head(x))
        return out[..., :h, :w]


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def build_model(model_cfg):
    return UNet(
        base_channels=int(model_cfg.get("base_channels", 32)),
        depth=int(model_cfg.get("depth", 3)),
        global_context=bool(model_cfg.get("global_context", True)),
    )


def load_checkpoint(path, device="cpu"):
    """Rebuild the model from a checkpoint written by src/train_v2.py."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["model_cfg"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


# Loaded models are cached per checkpoint path, so enhance() does not reload for every image.
_CACHE = {}


def enhance(image, cfg):
    """Common interface: float32 RGB (H, W, 3) in [0, 1] -> enhanced image, same format."""
    import numpy as np

    path = cfg["checkpoint"]
    device = cfg.get("device", "cpu")
    if (path, device) not in _CACHE:
        torch.set_num_threads(int(cfg.get("num_threads", torch.get_num_threads())))
        _CACHE[(path, device)] = load_checkpoint(path, device)[0]
    model = _CACHE[(path, device)]
    x = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32)).permute(2, 0, 1)[None].to(device)
    with torch.inference_mode():
        y = model(x)
    return y[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy().astype(np.float32)
