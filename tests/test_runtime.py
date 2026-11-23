import numpy as np
import pytest
from x5_act.runtime import TemporalEnsembler, SafetyGate, SafetyConfig, SafetySignals


def chunk(v, n=12):
    return np.full((n, 2), v, dtype=np.float32)


def test_ensemble_overlapping_predictions_equal_weight():
    en = TemporalEnsembler(3, 0)
    assert en.update(0, chunk(1, 3))[0] == pytest.approx(1)
    assert en.update(1, chunk(3, 3))[0] == pytest.approx(2)
    assert en.update(2, chunk(5, 3))[0] == pytest.approx(3)
    assert en.update(3, chunk(7, 3))[0] == pytest.approx(5)


def test_positive_coefficient_favors_oldest():
    en = TemporalEnsembler(3, 1)
    en.update(0, chunk(1, 3))
    val = en.update(1, chunk(3, 3))[0]
    assert 1 < val < 2


def test_ensemble_gap_flushes_and_invalid_rejected():
    en = TemporalEnsembler(12)
    en.update(0, chunk(1))
    assert en.update(2, chunk(4))[0] == 4
    with pytest.raises(ValueError):
        en.update(3, np.full((12, 2), float('nan')))
    with pytest.raises(ValueError):
        en.update(3, np.zeros((12, 3)))


def good_signals(t):
    return SafetySignals(True, False, True, t, t, t)


def test_safety_limits_and_ramps():
    s = SafetyGate(SafetyConfig(max_accel=0.5, max_angular_accel=2.0))
    t = 1_000_000_000
    v,w,reason = s.filter(9, -9, t, good_signals(t))
    assert reason == 'ok'
    assert v == pytest.approx(0.025)
    assert w == pytest.approx(-0.1)
    v,w,_ = s.filter(9,-9,t+50_000_000, good_signals(t+50_000_000))
    assert v == pytest.approx(0.05)
    assert w == pytest.approx(-0.2)


def test_safety_fail_closed_and_oversight():
    s = SafetyGate()
    t = 1_000_000_000
    assert s.filter(.2, 0, t, good_signals(t))[2] == 'ok'
    assert s.filter(.2, 0, t, SafetySignals(False, False, True, t, t, t)) == (0,0,'safety_interlock')
    assert s.filter(.2, 0, t, SafetySignals(True, True, True, t, t, t)) == (0,0,'safety_interlock')
    assert s.filter(.2, 0, t, SafetySignals(True, False, False, t, t, t)) == (0,0,'safety_interlock')
    assert s.filter(.2, 0, t, SafetySignals(True, False, True, t-200_000_000, t, t))[2] == 'stale_image'
    assert s.filter(.2, 0, t, SafetySignals(True, False, True, t, None, t))[2] == 'stale_deadman'
    assert s.filter(float('nan'),0,t,good_signals(t))[2] == 'invalid_prediction'
