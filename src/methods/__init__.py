"""Method registry: turns a method name + config file into an enhance(image) function.

Every method is described by a section of a YAML config file. This keeps all
settings out of the code (ROADMAP rule 5): changing a parameter means editing
the config, not the source.
"""
from functools import partial

import yaml

from . import baselines, v1_classical

# name -> (function, list of required config keys)
#   A list means: pass those keys of the config section as keyword arguments.
#   SECTION means: pass the whole (nested) config section as the argument `cfg`.
SECTION = "section"


def _v2_enhance(image, cfg):
    """v2 (U-Net); imported on first use so that the classical methods do not need PyTorch."""
    from . import v2_unet

    return v2_unet.enhance(image, cfg)


_REGISTRY = {
    "v1": (v1_classical.enhance, SECTION),
    "v1_original": (v1_classical.enhance, SECTION),
    "v1_fixed": (v1_classical.enhance, SECTION),
    "v1_fixed_blotch": (v1_classical.enhance, SECTION),  # main method
    "v2": (_v2_enhance, SECTION),
    "identity": (baselines.identity, []),
    "gamma_fixed": (baselines.gamma, ["gamma"]),
    "gamma_tuned": (baselines.gamma, ["gamma"]),
    "clahe": (baselines.clahe, ["clip_limit", "tile_grid"]),
}

# Default config file for each method
DEFAULT_CONFIGS = {
    "v1": "configs/v1.yaml",
    "v1_original": "configs/v1_original.yaml",
    "v1_fixed": "configs/v1_fixed.yaml",
    "v1_fixed_blotch": "configs/v1_fixed_blotch.yaml",
    "v2": "configs/v2.yaml",
    "identity": "configs/baselines.yaml",
    "gamma_fixed": "configs/baselines.yaml",
    "gamma_tuned": "configs/baselines.yaml",
    "clahe": "configs/baselines.yaml",
}

# Config section to read, when it differs from the method name.
# configs/v1_original.yaml is a frozen copy of configs/v1.yaml and keeps its "v1" section.
SECTION_KEYS = {"v1_original": "v1"}

# The project's main method (marked in final tables and figures)
MAIN_METHOD = "v1_fixed_blotch"


def available_methods():
    return sorted(_REGISTRY)


def load_method_params(name, config_path=None):
    """Read the parameter dict of a method from its YAML config section."""
    if name not in _REGISTRY:
        raise KeyError(f"Unknown method '{name}'. Available: {available_methods()}")
    func, required = _REGISTRY[name]
    if not required:
        return {}
    config_path = config_path or DEFAULT_CONFIGS[name]
    with open(config_path) as f:
        cfg = yaml.safe_load(f) or {}
    params = cfg.get(SECTION_KEYS.get(name, name)) or {}
    if required == SECTION:
        if not params:
            raise ValueError(f"No '{SECTION_KEYS.get(name, name)}' section found in {config_path}")
        return {"cfg": params}
    missing = [k for k in required if params.get(k) is None]
    if missing:
        raise ValueError(
            f"Method '{name}' has no value for {missing} in {config_path}. "
            "If it is a tuned method, run its sweep first (scripts/sweep_baselines.py)."
        )
    return {k: params[k] for k in required}


def build_method(name, config_path=None):
    """Return (enhance_fn, params) where enhance_fn(image) -> image."""
    params = load_method_params(name, config_path)  # also validates the name
    func, _ = _REGISTRY[name]
    return partial(func, **params), params
