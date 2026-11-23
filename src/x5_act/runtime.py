"""Offline-validated ACT ensemble and fail-closed control rules.

Integration with ROS 2 must independently implement watchdog, hardware E-stop,
and a motor command timeout. These primitives do not publish /cmd_vel.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
import math
import numpy as np


class TemporalEnsembler:
    """Predict a chunk each tick; blend all overlapping predictions for this tick.

    LeRobot ACT's positive temporal coefficient weights older predictions more:
    oldest valid prediction has weight exp(-k*0), newest exp(-k*(N-1)).
    """

    def __init__(self, chunk_size: int = 12, coefficient: float = 0.01):
        if chunk_size <= 0 or not math.isfinite(coefficient):
            raise ValueError("Invalid chunk size or ensemble coefficient")
        self.chunk_size = int(chunk_size)
        self.coefficient = float(coefficient)
        self._chunks: deque[tuple[int, np.ndarray]] = deque(maxlen=chunk_size)
        self._last_tick: int | None = None

    def reset(self):
        self._chunks.clear()
        self._last_tick = None

    def update(self, tick: int, chunk: np.ndarray) -> np.ndarray:
        """Return float32 action [vx,wz] for the current control tick.

        No silent buffering across missing or non-monotonic ticks. The caller
        must drive this function once per fresh camera/control cycle.
        """
        arr = np.asarray(chunk, dtype=np.float32)
        if arr.shape != (self.chunk_size, 2):
            raise ValueError(f"chunk should be [{self.chunk_size},2], got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError("nonfinite action chunk")
        if self._last_tick is not None and tick != self._last_tick + 1:
            self.reset()
        self._chunks.append((tick, arr.copy()))
        self._last_tick = tick
        valid = [ch[tick - start] for start, ch in self._chunks
                 if 0 <= tick - start < self.chunk_size]
        n = len(valid)
        # chronological order: oldest first, matching LeRobot ACT's semantics
        weights = np.exp(-self.coefficient * np.arange(n, dtype=np.float64))
        return np.average(np.stack(valid), axis=0, weights=weights).astype(np.float32)


@dataclass(frozen=True)
class SafetyConfig:
    max_v: float = 0.25
    max_abs_w: float = 1.0
    max_accel: float = 0.5  # m/s^2 for forward velocity
    max_angular_accel: float = 2.0  # rad/s^2
    max_image_age_ms: float = 120.0
    max_deadman_age_ms: float = 150.0
    max_command_age_ms: float = 120.0
    control_hz: float = 20.0  # configurable, not coupled to camera FPS

    def __post_init__(self):
        if not math.isfinite(self.control_hz) or self.control_hz <= 0:
            raise ValueError("control_hz must be a finite positive number")


@dataclass(frozen=True)
class SafetySignals:
    enable: bool
    emergency_stop: bool
    proximity_clear: bool
    image_time_ns: int | None
    deadman_time_ns: int | None
    predicted_time_ns: int | None


class SafetyGate:
    """Last-resort software gate. Hardware E-stop and MCU watchdog are mandatory."""

    def __init__(self, config: SafetyConfig = SafetyConfig()):
        self.config = config
        self.last_v, self.last_w = 0.0, 0.0
        self.last_update_ns: int | None = None

    def reset(self):
        self.last_v = self.last_w = 0.0
        self.last_update_ns = None

    def filter(self, vx: float, wz: float, now_ns: int, signals: SafetySignals) -> tuple[float, float, str]:
        conf = self.config
        if not all(map(math.isfinite, (vx, wz))):
            self.reset()
            return 0.0, 0.0, "invalid_prediction"
        if signals.emergency_stop or not signals.enable or not signals.proximity_clear:
            self.reset()
            return 0.0, 0.0, "safety_interlock"
        ages = [
            (signals.image_time_ns, conf.max_image_age_ms, "stale_image"),
            (signals.deadman_time_ns, conf.max_deadman_age_ms, "stale_deadman"),
            (signals.predicted_time_ns, conf.max_command_age_ms, "stale_prediction"),
        ]
        for stamp, limit, reason in ages:
            if stamp is None or stamp > now_ns or now_ns - stamp > limit * 1e6:
                self.reset()
                return 0.0, 0.0, reason
        out_v = max(0.0, min(conf.max_v, float(vx)))
        out_w = max(-conf.max_abs_w, min(conf.max_abs_w, float(wz)))
        # First enable ramps from rest over one configured control cycle.
        dt = (1.0 / conf.control_hz if self.last_update_ns is None or now_ns <= self.last_update_ns
              else min((now_ns - self.last_update_ns) / 1e9, 0.25))
        max_dv = conf.max_accel * dt
        max_dw = conf.max_angular_accel * dt
        out_v = max(self.last_v - max_dv, min(self.last_v + max_dv, out_v))
        out_w = max(self.last_w - max_dw, min(self.last_w + max_dw, out_w))
        self.last_v, self.last_w = out_v, out_w
        self.last_update_ns = now_ns
        return out_v, out_w, "ok"
