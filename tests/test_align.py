from x5_act.align import AlignmentConfig, TimedControl, align_episode
import pytest

MS = 1_000_000

def test_exact_20_hz_alignment_and_zoh():
    images = [i * 50 * MS for i in range(6)]
    cmds = [TimedControl(i * 100 * MS, 0.1*i, -0.2*i) for i in range(4)]
    aligned, info = align_episode(images, cmds, config=AlignmentConfig(fps=20))
    assert len(aligned) == 6
    assert [round(s.vx, 2) for s in aligned] == [0, 0, 0.1, 0.1, 0.2, 0.2]
    assert info["dropped"]["stale_command"] == 0


def test_stale_and_missing_command_dropped():
    images = [0, 50*MS, 100*MS, 150*MS, 200*MS]
    cmds = [TimedControl(80*MS, 0.2, 0)]
    aligned, info = align_episode(images, cmds, config=AlignmentConfig(fps=20, max_command_age_ms=70))
    assert [s.t_ns for s in aligned] == [100*MS, 150*MS]
    assert info["dropped"]["no_command"] == 2
    assert info["dropped"]["stale_command"] == 1


def test_nearest_image_reject_large_jitter_and_reuse():
    images = [0, 100*MS, 200*MS]
    cmds = [TimedControl(0, 0, 0), TimedControl(100*MS, 0, 0), TimedControl(200*MS, 0, 0)]
    aligned, info = align_episode(images, cmds, config=AlignmentConfig(fps=20, max_image_skew_ms=25))
    assert len(aligned) == 3
    assert info["dropped"]["image_skew"] == 2


def test_odom_mode_and_missing_odom():
    images = [0, 50*MS, 100*MS]
    cmds = [TimedControl(0, .2, .1)]
    odoms = [TimedControl(0, .1, .05), TimedControl(95*MS, .12, .02)]
    result, _ = align_episode(images, cmds, odoms, AlignmentConfig(fps=20, state_mode="odom"))
    assert [(s.state_vx, s.state_wz) for s in result] == [(0.1,.05),(0.1,.05),(.12,.02)]
    with pytest.raises(ValueError):
        align_episode(images, cmds, config=AlignmentConfig(fps=20, state_mode="odom"))


def test_action_lead_is_explicit():
    images = [0, 50*MS, 100*MS]
    cmds = [TimedControl(0, 0, 0), TimedControl(40*MS, .3, .5)]
    result, _ = align_episode(images, cmds, config=AlignmentConfig(fps=20, action_lead_ms=50))
    assert [s.vx for s in result] == [.3,.3,.3]


def test_reject_time_reset():
    with pytest.raises(ValueError, match="strictly increasing"):
        align_episode([0, 50*MS, 0], [TimedControl(0,0,0)], config=AlignmentConfig(fps=20))
