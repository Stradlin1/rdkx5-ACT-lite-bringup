#!/bin/sh
# M1.1: pinned D-Robotics/lerobot uses python -m lerobot.scripts.train (no lerobot-train entry point).
# Example only: DO NOT TRAIN until M1.2 validates the RTX 5060 CUDA/torch compatibility.
# Usage: sh tools/train_act_example.sh /absolute/path/to/lerobot_dataset
set -eu
if [ "$#" -ne 1 ]; then echo 'Usage: sh tools/train_act_example.sh <dataset_root>' >&2; exit 2; fi
if ! python -c 'import lerobot.scripts.train' >/dev/null 2>&1; then
  echo 'Pinned D-Robotics/lerobot not importable; see docs/M1_1_UPSTREAM_LOCK.md' >&2
  exit 1
fi
python -m lerobot.scripts.train \
  --dataset.repo_id=local/rdk-x5-act \
  --dataset.root="$1" \
  --policy.type=act \
  --policy.device=cuda \
  --policy.vision_backbone=resnet18 \
  --policy.chunk_size=12 \
  --policy.n_action_steps=1 \
  --policy.temporal_ensemble_coeff=0.01 \
  --policy.dim_model=128 \
  --policy.dim_feedforward=512 \
  --policy.n_heads=4 \
  --policy.n_encoder_layers=2 \
  --policy.n_decoder_layers=1 \
  --policy.latent_dim=16 \
  --batch_size=8 \
  --steps=15000 \
  --output_dir=outputs/x5_act_mvp \
  --job_name=x5_act_mvp
