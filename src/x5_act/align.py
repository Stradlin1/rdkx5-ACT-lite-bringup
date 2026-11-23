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


def grid_time_ns(tick_index: int, fps: int) -> int:
    """Round each rational grid tick to an integer ns without accumulating drift."""
    return (tick_index * NSEC + fps // 2) // fps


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
    fps: int = 30
    max_image_skew_ms: float = 25.0
    max_command_age_ms: float = 200.0
    max_odom_age_ms: float = 200.0
    # Command sampled at camera timestamp + lead. Do not set nonzero until
    # measured human/teleop latency establishes that it improves alignment.
    action_lead_ms: float = 0.0
    state_mode: str = "zeros"  # "zeros" OR "odom", kept identical in training/deployment

    def __post_init__(self):
        if isinstance(self.fps, bool) or not isinstance(self.fps, int) or not 1 <= self.fps <= NSEC:
            raise ValueError("fps must be a positive integer for nanosecond time grids")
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

    # For 30Hz, consecutive grid ticks alternate 33_333_333/33_333_334 ns.
    # Index the rational grid instead of repeatedly truncating the period.
    first_index = (imgs[0] * config.fps) // NSEC
    while grid_time_ns(first_index, config.fps) < imgs[0]:
        first_index += 1
    tick_index = first_index
    t = grid_time_ns(tick_index, config.fps)
    candidate_grid_samples = 0
    cmd_ts = [x.t_ns for x in cmds]
    odom_ts = [x.t_ns for x in odoms]
    max_img = round(config.max_image_skew_ms * 1_000_000)
    max_cmd = round(config.max_command_age_ms * 1_000_000)
    max_odom = round(config.max_odom_age_ms * 1_000_000)
    cmd_lead = round(config.action_lead_ms * 1_000_000)
    drops = {"image_skew": 0, "duplicate_image": 0, "no_command": 0,
             "stale_command": 0, "no_odom": 0, "stale_odom": 0, "nonfinite": 0}
    samples: list[AlignedSample] = []
    while t <= imgs[-1]:
        candidate_grid_samples += 1
        pos = bisect_left(imgs, t)
        candidates = [i for i in (pos - 1, pos) if 0 <= i < len(imgs)]
        if not candidates:
            drops["image_skew"] += 1
            tick_index += 1
            t = grid_time_ns(tick_index, config.fps)
            continue
        im_idx = min(candidates, key=lambda i: (abs(imgs[i] - t), imgs[i]))
        if abs(imgs[im_idx] - t) > max_img:
            drops["image_skew"] += 1
            tick_index += 1
            t = grid_time_ns(tick_index, config.fps)
            continue
        if samples and samples[-1].image_index == im_idx:
            # Reusing a frame cannot create a new sample at any target FPS.
            drops["duplicate_image"] += 1
            tick_index += 1
            t = grid_time_ns(tick_index, config.fps)
            continue
        label_t = t + cmd_lead
        ci = bisect_right(cmd_ts, label_t) - 1
        if ci < 0:
            drops["no_command"] += 1
            tick_index += 1
            t = grid_time_ns(tick_index, config.fps)
            continue
        c = cmds[ci]
        if label_t - c.t_ns > max_cmd:
            drops["stale_command"] += 1
            tick_index += 1
            t = grid_time_ns(tick_index, config.fps)
            continue
        state_vx, state_wz, state_t = 0.0, 0.0, None
        if config.state_mode == "odom":
            oi = bisect_right(odom_ts, t) - 1
            if oi < 0:
                drops["no_odom"] += 1
                tick_index += 1
                t = grid_time_ns(tick_index, config.fps)
                continue
            o = odoms[oi]
            if t - o.t_ns > max_odom:
                drops["stale_odom"] += 1
                tick_index += 1
                t = grid_time_ns(tick_index, config.fps)
                continue
            state_vx, state_wz, state_t = o.vx, o.wz, o.t_ns
        if not all(map(math.isfinite, (c.vx, c.wz, state_vx, state_wz))):
            drops["nonfinite"] += 1
            tick_index += 1
            t = grid_time_ns(tick_index, config.fps)
            continue
        samples.append(AlignedSample(t, im_idx, imgs[im_idx], c.t_ns,
                                     c.vx, c.wz, state_vx, state_wz, state_t))
        tick_index += 1
        t = grid_time_ns(tick_index, config.fps)
    summary = {
        "fps": config.fps,
        "candidate_grid_samples": candidate_grid_samples,
        "grid_period_ms": 1000.0 / config.fps,
        "aligned_samples": len(samples),
        "dropped": drops,
        "max_image_offset_ms": max((abs(s.image_t_ns - s.t_ns) / 1e6 for s in samples), default=None),
        "max_command_age_ms": max(((s.t_ns + cmd_lead - s.cmd_t_ns) / 1e6 for s in samples), default=None),
        "state_mode": config.state_mode,
        "action_lead_ms": config.action_lead_ms,
    }
    return samples, summary
