"""Align camera, teleop Twist commands and optional odometry on a fixed time grid.

All timestamps are bag recording timestamps, in integer nanoseconds. Never mix ROS
header time with bag reception time unless the two clocks have been validated.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import asdict, dataclass
from typing import Sequence
import math

NSEC = 1_000_000_000


@dataclass(frozen=True)
class TimedControl:
    t_ns: int
    vx: float
    wz: float


@dataclass(frozen=True)
class AlignedSample:
    t_ns: int
    image_index: int
    image_t_ns: int
    cmd_t_ns: int
    vx: float
    wz: float
    state_vx: float
    state_wz: float
    state_t_ns: int | None

    def as_row(self, frame_name: str) -> dict:
        row = asdict(self)
        row.pop("image_index")
        return {"image": frame_name, **row}


@dataclass(frozen=True)
class AlignmentConfig:
    fps: int = 20
    max_image_skew_ms: float = 25.0
    max_command_age_ms: float = 200.0
    max_odom_age_ms: float = 200.0
    # Command sampled at camera timestamp + lead. Do not set nonzero until
    # measured human/teleop latency establishes that it improves alignment.
    action_lead_ms: float = 0.0
    state_mode: str = "zeros"  # "zeros" OR "odom", kept identical in training/deployment

    def __post_init__(self):
        if self.fps <= 0 or NSEC % self.fps:
            raise ValueError("fps must be a positive divisor of 1,000,000,000")
        if self.max_image_skew_ms < 0 or self.max_command_age_ms < 0 or self.max_odom_age_ms < 0:
            raise ValueError("max age/skew must be nonnegative")
        if self.state_mode not in {"zeros", "odom"}:
            raise ValueError("state_mode must be 'zeros' or 'odom'")


def _validate_monotonic(timestamps: Sequence[int], label: str) -> None:
    if any(b <= a for a, b in zip(timestamps, timestamps[1:])):
        raise ValueError(f"{label} timestamps must be strictly increasing; split the recording at resets")


def align_episode(
    image_timestamps_ns: Sequence[int],
    commands: Sequence[TimedControl],
    odometry: Sequence[TimedControl] = (),
    config: AlignmentConfig = AlignmentConfig(),
) -> tuple[list[AlignedSample], dict]:
    """Return synchronized samples and drop counters without loading image bytes.

    Nearest-image sampling may choose a frame up to max_image_skew_ms later than
    the grid time (offline only). Commands use zero-order hold at grid+lead.
    Stale commands and images are dropped, not silently filled with zeros.
    """
    imgs = list(image_timestamps_ns)
    cmds = list(commands)
    odoms = list(odometry)
    if not imgs:
        raise ValueError("No images found on chosen topic")
    if not cmds:
        raise ValueError("No control messages found on chosen topic")
    _validate_monotonic(imgs, "image")
    _validate_monotonic([x.t_ns for x in cmds], "command")
    _validate_monotonic([x.t_ns for x in odoms], "odom")
    if config.state_mode == "odom" and not odoms:
        raise ValueError("state_mode='odom' requires valid /odom messages")

    dt_ns = NSEC // config.fps
    first_tick = ((imgs[0] + dt_ns - 1) // dt_ns) * dt_ns
    cmd_ts = [x.t_ns for x in cmds]
    odom_ts = [x.t_ns for x in odoms]
    max_img = round(config.max_image_skew_ms * 1_000_000)
    max_cmd = round(config.max_command_age_ms * 1_000_000)
    max_odom = round(config.max_odom_age_ms * 1_000_000)
    cmd_lead = round(config.action_lead_ms * 1_000_000)
    drops = {"image_skew": 0, "duplicate_image": 0, "no_command": 0,
             "stale_command": 0, "no_odom": 0, "stale_odom": 0, "nonfinite": 0}
    samples: list[AlignedSample] = []
    t = first_tick
    while t <= imgs[-1]:
        pos = bisect_left(imgs, t)
        candidates = [i for i in (pos - 1, pos) if 0 <= i < len(imgs)]
        if not candidates:
            drops["image_skew"] += 1
            t += dt_ns
            continue
        im_idx = min(candidates, key=lambda i: (abs(imgs[i] - t), imgs[i]))
        if abs(imgs[im_idx] - t) > max_img:
            drops["image_skew"] += 1
            t += dt_ns
            continue
        if samples and samples[-1].image_index == im_idx:
            # Reusing a frame is not a real 20 Hz camera sample.
            drops["duplicate_image"] += 1
            t += dt_ns
            continue
        label_t = t + cmd_lead
        ci = bisect_right(cmd_ts, label_t) - 1
        if ci < 0:
            drops["no_command"] += 1
            t += dt_ns
            continue
        c = cmds[ci]
        if label_t - c.t_ns > max_cmd:
            drops["stale_command"] += 1
            t += dt_ns
            continue
        state_vx, state_wz, state_t = 0.0, 0.0, None
        if config.state_mode == "odom":
            oi = bisect_right(odom_ts, t) - 1
            if oi < 0:
                drops["no_odom"] += 1
                t += dt_ns
                continue
            o = odoms[oi]
            if t - o.t_ns > max_odom:
                drops["stale_odom"] += 1
                t += dt_ns
                continue
            state_vx, state_wz, state_t = o.vx, o.wz, o.t_ns
        if not all(map(math.isfinite, (c.vx, c.wz, state_vx, state_wz))):
            drops["nonfinite"] += 1
            t += dt_ns
            continue
        samples.append(AlignedSample(t, im_idx, imgs[im_idx], c.t_ns,
                                     c.vx, c.wz, state_vx, state_wz, state_t))
        t += dt_ns
    summary = {
        "fps": config.fps,
        "candidate_grid_samples": max(0, (imgs[-1] - first_tick) // dt_ns + 1),
        "aligned_samples": len(samples),
        "dropped": drops,
        "max_image_offset_ms": max((abs(s.image_t_ns - s.t_ns) / 1e6 for s in samples), default=None),
        "max_command_age_ms": max(((s.t_ns + cmd_lead - s.cmd_t_ns) / 1e6 for s in samples), default=None),
        "state_mode": config.state_mode,
        "action_lead_ms": config.action_lead_ms,
    }
    return samples, summary
