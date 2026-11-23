"""Adapt validated staging episodes to LeRobot Dataset v2.1 (NOT software v2.1).

Only run inside a LeRobot installation whose DATASET format declares v2.1.
Never attempt to hand-edit the codebase_version field of another format.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image


def _load_v21_class():
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset, CODEBASE_VERSION
    except ImportError:
        try:
            from lerobot.common.datasets.lerobot_dataset import LeRobotDataset, CODEBASE_VERSION
        except ImportError as e:
            raise RuntimeError("Install a v2.1 dataset-compatible LeRobot software release / D-Robotics fork") from e
    if str(CODEBASE_VERSION).lstrip("v") != "2.1":
        raise RuntimeError(f"LeRobot dataset format is {CODEBASE_VERSION!r}, not v2.1. Use v0.3.x / compatible D-Robotics fork.")
    return LeRobotDataset


def staging_episodes(root: Path):
    if (root / "samples.csv").exists():
        return [root]
    episodes = sorted(x for x in root.iterdir() if x.is_dir() and (x / "samples.csv").exists())
    if not episodes:
        raise ValueError(f"No samples.csv found in {root} or immediate subfolders")
    return episodes


def continuous_segments(rows: list[dict], fps: int = 20) -> list[list[dict]]:
    """Split missing-grid gaps instead of silently compressing recorded time.

    LeRobot derives timestamps from frame_index/fps. Concatenating samples with
    missing ticks would create bogus adjacent action targets for ACT chunks.
    """
    if not rows:
        return []
    period_ns = 1_000_000_000 // fps
    segments: list[list[dict]] = []
    current = [rows[0]]
    for row in rows[1:]:
        gap = int(row["t_ns"]) - int(current[-1]["t_ns"])
        if gap <= 0:
            raise ValueError("Non-increasing frame timestamps in samples.csv")
        if gap == period_ns:
            current.append(row)
        else:
            segments.append(current)
            current = [row]
    segments.append(current)
    return segments


def convert(root: Path, out: Path, repo_id: str, task: str = "lane_following", use_videos: bool = True,
            allow_nonzero_lag: bool = False, min_segment_frames: int = 12):
    """Convert each uninterrupted grid segment into its own LeRobot episode."""
    LeRobotDataset = _load_v21_class()   # Fail before any output files are created.
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite an existing dataset: {out}")
    if min_segment_frames < 1:
        raise ValueError("min_segment_frames must be positive")
    episodes = staging_episodes(root)
    features = {
        "observation.images.front": {"dtype": "video" if use_videos else "image",
                                     "shape": (3, 224, 224), "names": ["channel", "height", "width"]},
        "observation.state": {"dtype": "float32", "shape": (2,), "names": ["vx", "wz"]},
        "action": {"dtype": "float32", "shape": (2,), "names": ["linear_x", "angular_z"]},
    }
    # Validate all bags before creating the LeRobot dataset. Keep only continuous
    # segments long enough for one chunk; count, don't quietly hide, short clips.
    training_segments: list[tuple[Path, list[dict]]] = []
    skipped_frames = 0
    skipped_segments = 0
    for ep in episodes:
        meta = json.loads((ep / "summary.json").read_text(encoding="utf-8"))
        if meta["fps"] != 20:
            raise ValueError(f"Expected 20Hz for this MVP; {ep} is {meta['fps']}Hz")
        if meta.get("action_lead_ms", 0) and not allow_nonzero_lag:
            raise ValueError(f"Nonzero label shift in {ep}; must explicitly allow it after validation")
        with (ep / "samples.csv").open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for segment in continuous_segments(rows, fps=20):
            if len(segment) < min_segment_frames:
                skipped_frames += len(segment)
                skipped_segments += 1
                continue
            training_segments.append((ep, segment))
    if not training_segments:
        raise ValueError(f"No contiguous episodes with >= {min_segment_frames} valid frames. Check packet drops.")
    ds = LeRobotDataset.create(repo_id=repo_id, root=out, fps=20,
                               robot_type="rdk_x5_car", features=features,
                               use_videos=use_videos)
    total = 0
    for segment_idx, (ep, rows) in enumerate(training_segments):
        for row in rows:
            image_path = ep / row["image"]
            with Image.open(image_path) as img:
                rgb = np.asarray(img.convert("RGB"), dtype=np.uint8).copy()
            if rgb.shape != (224, 224, 3):
                raise ValueError(f"Invalid image {image_path}: {rgb.shape}")
            ds.add_frame({
                "observation.images.front": rgb,
                "observation.state": np.array([float(row["state_vx"]), float(row["state_wz"])], np.float32),
                "action": np.array([float(row["vx"]), float(row["wz"])], np.float32),
                "task": task,
            })
        ds.save_episode()
        print(f"Saved segment {segment_idx}: {ep.name}, {len(rows)} frames")
        total += len(rows)
    if callable(getattr(ds, "finalize", None)):
        ds.finalize()
    print(f"Dataset written to {out}; {len(training_segments)} segments, {total} frames; "
          f"skipped {skipped_segments} too-short segments ({skipped_frames} frames)")
    info_path = out / "meta" / "info.json"
    if not info_path.exists() or json.loads(info_path.read_text(encoding="utf-8")).get("codebase_version") != "v2.1":
        raise RuntimeError("Output metadata not v2.1; installation incompatible")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--staging", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--repo-id", default="local/rdk-x5-act")
    p.add_argument("--task", default="lane_following")
    p.add_argument("--images-not-video", action="store_true")
    p.add_argument("--allow-nonzero-lag", action="store_true")
    p.add_argument("--min-segment-frames", type=int, default=12)
    a = p.parse_args(argv)
    convert(a.staging, a.out, a.repo_id, a.task, not a.images_not_video,
            a.allow_nonzero_lag, a.min_segment_frames)


if __name__ == "__main__":
    main()
