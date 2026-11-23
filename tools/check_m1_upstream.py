#!/usr/bin/env python3
"""Verify M1.1 pinned LeRobot source/API without requiring Torch.

Source-only checks use git and Python AST. --smoke additionally imports
the pinned ACT implementation and runs a small CPU forward pass; it never
downloads torchvision weights or touches a motor.
"""
from __future__ import annotations

import argparse
import ast
import importlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = ROOT / "configs" / "m1_upstream.lock.json"


def git(path: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(path), *args],
        check=False, capture_output=True, text=True,
    )
    if proc.returncode:
        raise RuntimeError(f"git -C {path} {' '.join(args)}: {proc.stderr.strip()}")
    return proc.stdout.strip()


def check_revision(path: Path, spec: dict, allow_dirty: bool = False) -> None:
    if not path.is_dir():
        raise RuntimeError(f"Missing {path}. Clone {spec['repository']} at {spec['commit']}")
    commit = git(path, "rev-parse", "HEAD")
    if commit != spec["commit"]:
        raise RuntimeError(
            f"{path}: expected {spec['commit']}, got {commit}. "
            "Use 'git checkout --detach <pinned-sha>'"
        )
    if not allow_dirty and git(path, "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError(f"{path} has uncommitted changes; source lock cannot be verified")


def module_classes(path: Path) -> dict[str, ast.ClassDef]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}


def required_instance_attributes(class_node: ast.ClassDef) -> set[str]:
    init = next(
        (n for n in class_node.body
         if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "__init__"),
        None,
    )
    if init is None:
        return set()
    return {
        node.attr for node in ast.walk(init)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name) and node.value.id == "self"
        and isinstance(node.ctx, ast.Store)
    }


def check_source(lerobot: Path, export_tools: Path, lock: dict) -> None:
    lspec, es = lock["lerobot"], lock["export_tools"]
    model_file = lerobot / lspec["source_path"]
    cfg_file = lerobot / lspec["configuration_path"]
    data_file = lerobot / lspec["dataset_path"]
    export_file = export_tools / es["source_path"]
    for path in (model_file, cfg_file, data_file, export_file):
        if not path.is_file():
            raise RuntimeError(f"Required source file missing: {path}")

    classes = module_classes(model_file)
    for class_name in (lspec["policy_class"], lspec["network_class"]):
        if class_name not in classes:
            raise RuntimeError(f"Missing {class_name} in {model_file}")
    act_attrs = required_instance_attributes(classes[lspec["network_class"]])
    missing = set(lock["required_act_attributes"]) - act_attrs
    if missing:
        raise RuntimeError(f"ACT source layout changed, missing attrs: {sorted(missing)}")

    cfg_classes = module_classes(cfg_file)
    cfg_class = cfg_classes.get(lspec["config_class"])
    if cfg_class is None:
        raise RuntimeError("ACTConfig not found in pinned configuration")
    cfg_fields = {
        node.target.id for node in cfg_class.body
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
    }
    absent = set(lock["required_config_fields"]) - cfg_fields
    if absent:
        raise RuntimeError(f"ACTConfig fields missing: {sorted(absent)}")

    dataset_tree = ast.parse(data_file.read_text(encoding="utf-8"))
    versions = [
        node.value.value for node in dataset_tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "CODEBASE_VERSION" for t in node.targets)
        and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
    ]
    if versions != [lspec["dataset_codebase_version"]]:
        raise RuntimeError(f"Dataset format expected {lspec['dataset_codebase_version']}; got {versions}")

    export_classes = module_classes(export_file)
    for key in ("vision_class", "head_class"):
        if es[key] not in export_classes:
            raise RuntimeError(f"Exporter lacks {es[key]}")
    for key in ("vision_class", "head_class"):
        if not any(isinstance(node, ast.FunctionDef) and node.name == "forward"
                   for node in export_classes[es[key]].body):
            raise RuntimeError(f"Exporter {es[key]} lacks forward()")


def smoke_cpu(lerobot: Path, arch: dict) -> dict:
    """Optional CPU-only initialization + forward. Requires installed fork dependencies."""
    sys.path.insert(0, str(lerobot))
    import torch
    from lerobot.common.policies.act.configuration_act import ACTConfig
    from lerobot.common.policies.act.modeling_act import ACT
    from lerobot.configs.types import FeatureType, PolicyFeature

    config = ACTConfig(
        input_features={
            arch["image_key"]: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
            arch["state_key"]: PolicyFeature(type=FeatureType.STATE, shape=(2,)),
        },
        output_features={
            arch["action_key"]: PolicyFeature(type=FeatureType.ACTION, shape=(2,)),
        },
        device="cpu",
        pretrained_backbone_weights=None,  # never try to download weights for the smoke test
        vision_backbone=arch["vision_backbone"],
        dim_model=arch["dim_model"],
        dim_feedforward=arch["dim_feedforward"],
        n_heads=arch["n_heads"],
        n_encoder_layers=arch["n_encoder_layers"],
        n_decoder_layers=arch["n_decoder_layers"],
        latent_dim=arch["latent_dim"],
        chunk_size=arch["chunk_size"],
        n_action_steps=arch["n_action_steps"],
        temporal_ensemble_coeff=arch["temporal_ensemble_coeff"],
        use_vae=arch["use_vae"],
    )
    torch.manual_seed(0)
    net = ACT(config).cpu().eval()
    with torch.inference_mode():
        image = torch.zeros(*arch["image_shape"], dtype=torch.float32)
        state = torch.zeros(*arch["state_shape"], dtype=torch.float32)
        feature = net.encoder_img_feat_input_proj(net.backbone(image)["feature_map"])
        actions, _ = net({
            "observation.images": [image], arch["state_key"]: state,
        })
    if list(feature.shape) != arch["visual_feature_shape"]:
        raise RuntimeError(f"Vision shape {list(feature.shape)} != {arch['visual_feature_shape']}")
    if list(actions.shape) != arch["action_chunk_shape"]:
        raise RuntimeError(f"Action shape {list(actions.shape)} != {arch['action_chunk_shape']}")
    if not bool(torch.isfinite(actions).all()):
        raise RuntimeError("Nonfinite ACT output")
    return {
        "torch": torch.__version__,
        "vision_feature_shape": list(feature.shape),
        "action_chunk_shape": list(actions.shape),
        "note": "Random weights, CPU only. This does not verify training, ONNX or BPU.",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lerobot", type=Path, default=ROOT / "external" / "lerobot")
    parser.add_argument("--export-tools", type=Path, default=ROOT / "external" / "rdk_LeRobot_tools")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="Allow uncommitted modifications (not reproducible)")
    parser.add_argument("--smoke", action="store_true",
                        help="Also import ACT and perform CPU forward (requires upstream dependencies)")
    args = parser.parse_args(argv)
    try:
        lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
        if lock.get("schema_version") != 1:
            raise RuntimeError("Unsupported source lock schema")
        check_revision(args.lerobot, lock["lerobot"], args.allow_dirty)
        check_revision(args.export_tools, lock["export_tools"], args.allow_dirty)
        check_source(args.lerobot, args.export_tools, lock)
        print("[PASS] Pinned Git revisions, ACT API, v2.1 dataset and export classes")
        if args.smoke:
            print(json.dumps(smoke_cpu(args.lerobot, lock["architecture"]), indent=2))
        else:
            print("[INFO] CPU forward not tested; add --smoke after installing pinned dependencies")
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
