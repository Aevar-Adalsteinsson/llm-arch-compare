"""
config.py: loading the two kinds of YAML file.

    configs/harness.yaml        shared by every run (data, budgets, optimizer, eval)
    configs/models/<name>.yaml  one per architecture: which model, its shape,
                                and settings that do not affect fairness
                                (micro-batch size) or that you tune per model (lr)
"""

import hashlib
from pathlib import Path

import yaml

# The only training settings a model config may override. Everything else is
# fixed by the harness, so every model is trained the same way.
MODEL_OVERRIDABLE = {"lr"}


def load_yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def file_hash(path):
    """Short hash of a file's bytes, recorded in results to prove which
    harness config a run used."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def load_harness(path):
    cfg = load_yaml(path)
    cfg["hash"] = file_hash(path)
    cfg["path"] = str(path)
    # PyYAML reads some number formats as strings; make the types explicit.
    b, t = cfg["budget"], cfg["training"]
    b["target_params"] = int(b["target_params"])
    b["tolerance"] = float(b["tolerance"])
    b["flops_budget"] = float(b["flops_budget"])
    t["lr"] = float(t["lr"])
    return cfg


def load_model_config(path):
    cfg = load_yaml(path)
    for key in ("name", "model"):
        if key not in cfg:
            raise KeyError(f"{path}: model config needs a '{key}' entry")
    cfg.setdefault("run_name", Path(path).stem)
    cfg.setdefault("kwargs", {})
    cfg.setdefault("overrides", {})
    bad = set(cfg["overrides"]) - MODEL_OVERRIDABLE
    if bad:
        raise ValueError(f"{path}: these settings belong to the harness and cannot be "
                         f"overridden per model: {sorted(bad)}")
    return cfg


def training_settings(harness, model_cfg):
    """The harness's training settings with the model's allowed overrides applied."""
    settings = dict(harness["training"])
    for key, value in model_cfg["overrides"].items():
        settings[key] = float(value)
    return settings
