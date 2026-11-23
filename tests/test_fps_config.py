"""Tests for variable-rate data alignment and 30Hz timestamp continuity."""
import csv
import json
import pytest
from PIL import Image

from x5_act.align import AlignmentConfig, TimedControl, align_episode, grid_time_ns
from x5_act.runtime import SafetyConfig, SafetyGate, SafetySignals
from x5_act import to_lerobot


@pytest.mark.parametrize("fps", [20, 24, 25, 30])
def test_rational_grid_keeps_all_frames(fps):
    ts = [grid_time_ns(i, fps) for i in range(90)]
    commands = [TimedControl(t, 0.1, 0.0) for t in ts]
    samples, info = align_episode(ts, commands, config=AlignmentConfig(fps=fps))
    assert info["fps"] == fps
    assert info["candidate_grid_samples"] == len(ts)
    assert [s.t_ns for s in samples] == ts
    assert len({s.image_index for s in samples}) == len(ts)
    assert [len(x) for x in to_lerobot.continuous_segments(
        [{"t_ns": str(t)} for t in ts], fps=fps)] == [len(ts)]


def test_30hz_continuity_and_no_drift():
    stamps = [grid_time_ns(i, 30) for i in [0, 1, 2, 4, 5]]
    segments = to_lerobot.continuous_segments(
        [{"t_ns": str(t)} for t in stamps], fps=30)
    assert [len(segment) for segment in segments] == [3, 2]
    assert grid_time_ns(30 * 3600, 30) == 3_600_000_000_000
    with pytest.raises(ValueError, match="not on a 30Hz grid"):
        to_lerobot.continuous_segments([{"t_ns": "10"}], fps=30)


def test_30hz_safety_first_step():
    gate = SafetyGate(SafetyConfig(control_hz=30, max_accel=0.6, max_angular_accel=3.0))
    t = 1_000_000_000
    signals = SafetySignals(True, False, True, t, t, t)
    v, w, status = gate.filter(1.0, 1.0, t, signals)
    assert status == "ok"
    assert v == pytest.approx(.6/30)
    assert w == pytest.approx(3/30)
    with pytest.raises(ValueError, match="control_hz"):
        SafetyConfig(control_hz=0)


def test_lerobot_infers_fps_and_rejects_mixed_staging(monkeypatch, tmp_path):
    class FakeDS:
        last_fps = None
        def __init__(self, root):
            self.root = root
            root.mkdir(parents=True)
        @classmethod
        def create(cls, **kw):
            cls.last_fps = kw["fps"]
            return cls(kw["root"])
        def add_frame(self, frame): pass
        def save_episode(self): pass
        def finalize(self):
            (self.root / "meta").mkdir()
            (self.root / "meta" / "info.json").write_text(
                json.dumps({"codebase_version":"v2.1"}))
    monkeypatch.setattr(to_lerobot, "_load_v21_class", lambda: FakeDS)
    root = tmp_path / "staging"
    def make(name, fps):
        ep = root / name
        (ep / "frames").mkdir(parents=True)
        Image.new("RGB", (224, 224)).save(ep / "frames" / "000000.png")
        (ep / "summary.json").write_text(json.dumps({"fps":fps}))
        with (ep / "samples.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=[
                "t_ns", "image", "vx", "wz", "state_vx", "state_wz"])
            w.writeheader()
            w.writerow({"t_ns":"0", "image":"frames/000000.png",
                        "vx":"0.1", "wz":"0", "state_vx":"0", "state_wz":"0"})
    make("a", 30)
    to_lerobot.convert(root, tmp_path / "ds", "local/test", min_segment_frames=1)
    assert FakeDS.last_fps == 30
    make("b", 25)
    with pytest.raises(ValueError, match="Mixed staging FPS"):
        to_lerobot.convert(root, tmp_path / "mixed", "local/test", min_segment_frames=1)
