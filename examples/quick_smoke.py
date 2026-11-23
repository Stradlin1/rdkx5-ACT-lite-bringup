"""Zero-hardware sanity check: ACT overlap + inverse normalization + SafetyGate."""
from time import monotonic_ns
import numpy as np

from x5_act.runtime import TemporalEnsembler, SafetyGate, SafetySignals
from x5_act.normalization import AffineNormalizer

ensemble = TemporalEnsembler(chunk_size=12, coefficient=0.01)
normalizer = AffineNormalizer(np.array([0.1, 0], np.float32),
                              np.array([0.05, 0.2], np.float32))
safety = SafetyGate()
for tick in range(3):
    # Dummy MODEL-space prediction. DO NOT interpret as a trained ACT.
    chunk = np.zeros((12, 2), dtype=np.float32)
    chunk[:, 1] = tick * 0.5
    physical_chunk = normalizer.unnormalize(chunk)
    action = ensemble.update(tick, physical_chunk)
    now = monotonic_ns()
    signals = SafetySignals(enable=True, emergency_stop=False, proximity_clear=True,
                            image_time_ns=now, deadman_time_ns=now, predicted_time_ns=now)
    vx, wz, status = safety.filter(float(action[0]), float(action[1]), now, signals)
    print(f"tick={tick}: output=({vx:.3f} m/s, {wz:.3f} rad/s) {status}")
