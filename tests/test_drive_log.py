import math

import numpy as np

from floor_dirt.drive_log import Command, DriveLog, render_preview


def teleop_samples():
    """teleop처럼 같은 명령을 10 Hz로 반복: 대기 2초 → 직진 3초 → 제자리 왼쪽 회전 → 직진 → 정지."""
    out, t = [], 100.0
    for dur, v, w in [(2.0, 0.0, 0.0), (3.0, 0.1, 0.0), (math.pi / 2 / 0.5, 0.0, 0.5), (2.0, 0.1, 0.0), (1.0, 0.0, 0.0)]:
        for _ in range(int(round(dur * 10))):
            out.append((t, v, w))
            t += 0.1
    return out


def test_from_samples_drops_wait_and_repeats():
    log = DriveLog.from_samples(teleop_samples())
    assert log.commands[0].t == 0.0 and log.commands[0].v == 0.1       # 대기 2초는 버림
    assert [(c.v, c.w) for c in log.commands] == [(0.1, 0.0), (0.0, 0.5), (0.1, 0.0), (0.0, 0.0)]
    assert abs(log.duration - (3.0 + math.pi + 2.0)) < 0.15


def test_command_at_holds_previous():
    log = DriveLog([Command(0.0, 0.1, 0.0), Command(1.0, 0.0, 0.5), Command(2.0, 0.0, 0.0)])
    assert log.command_at(0.5) == (0.1, 0.0)
    assert log.command_at(1.0) == (0.0, 0.5)
    assert log.command_at(5.0) == (0.0, 0.0)


def test_stop_added_when_recording_ends_moving():
    log = DriveLog.from_samples([(0.0, 0.1, 0.0), (0.5, 0.1, 0.0), (1.0, 0.1, 0.0)])
    assert log.commands[-1] == Command(1.0, 0.0, 0.0)
    assert DriveLog.from_samples([(0.0, 0.0, 0.0)]).commands == []


def test_simulated_path_matches_driving():
    s = DriveLog.from_samples(teleop_samples()).summary()
    assert abs(s["distance_m"] - 0.5) < 0.03            # 0.3 m + 0.2 m
    assert abs(s["turn_deg"] - 90) < 5
    x, y, yaw = s["end"]
    assert abs(x - 0.3) < 0.03 and abs(y - 0.2) < 0.03 and abs(yaw - 90) < 5


def test_save_load_roundtrip_and_preview(tmp_path):
    log = DriveLog.from_samples(teleop_samples())
    p = str(tmp_path / "routes" / "box.csv")
    log.save(p)
    back = DriveLog.load(p)
    assert len(back.commands) == len(log.commands)
    np.testing.assert_allclose([c[:] for c in back.commands], [c[:] for c in log.commands], atol=1e-3)
    img = render_preview(back)
    assert img.shape == (500, 500, 3) and (img != 255).any()
