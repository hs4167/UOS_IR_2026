import math

import numpy as np

from floor_dirt.scan_fix import TWO_PI, resample_scan
from floor_dirt.wheel_odom import WheelOdometry

R, B = 0.033, 0.287


def _drive(od, steps, dl, dr, t0=0.0, dt=0.05, start=(0.0, 0.0)):
    left, right = start
    st = None
    for i in range(steps):
        left += dl
        right += dr
        st = od.update(left, right, t0 + (i + 1) * dt)
    return st, (left, right)


def test_first_sample_is_reference_only():
    """켜질 때 엔코더가 큰 누적 값이어도 자세가 튀지 않는다 (turtlebot3_node는 첫 값을 이동으로 계산)."""
    od = WheelOdometry(R, B)
    st = od.update(1234.5, -987.6, 10.0)
    assert (st.x, st.y, st.yaw) == (0.0, 0.0, 0.0)


def test_straight_and_velocity():
    od = WheelOdometry(R, B)
    od.update(0.0, 0.0, 0.0)
    st, _ = _drive(od, 100, 0.1, 0.1)                # 10 rad → 0.33 m, 5초
    assert abs(st.x - 0.33) < 1e-9 and abs(st.y) < 1e-12 and abs(st.yaw) < 1e-12
    assert abs(st.v - 0.066) < 1e-9 and abs(st.w) < 1e-12


def test_in_place_rotation_full_turn():
    """제자리 한 바퀴: 바퀴가 반대로 b·π/r 만큼 돌면 yaw가 360° 돌고 위치는 그대로."""
    od = WheelOdometry(R, B)
    od.update(5.0, 5.0, 0.0)
    wheel = B * math.pi / R                          # 한 바퀴에 필요한 바퀴 각도
    st, _ = _drive(od, 400, -wheel / 400, wheel / 400, start=(5.0, 5.0))
    assert abs(math.degrees(od.total_yaw) - 360.0) < 1e-6
    assert abs(st.yaw) < 1e-9 and math.hypot(st.x, st.y) < 1e-9
    assert st.w > 0                                  # 왼쪽 회전 = +


def test_huge_start_pose_does_not_freeze_rotation():
    """멈춤 현상의 원리: 자세 값이 아주 크면 작은 회전 증분이 더해지지 않는다. 우리 계산은 0에서 시작하고 yaw를 감아 둔다."""
    garbage = 1.0e18
    assert garbage + 0.01 == garbage                 # turtlebot3_node에서 yaw가 멈춘 이유
    od = WheelOdometry(R, B)
    od.update(0.0, 0.0, 0.0)
    for k in range(20000):                           # 아주 오래 돌려도 yaw는 −π~π 안
        od.update(-0.05 * (k + 1), 0.05 * (k + 1), 0.05 * (k + 1))
    assert -math.pi <= od.yaw <= math.pi and od.total_yaw > 100


def test_encoder_glitch_is_skipped():
    od = WheelOdometry(R, B)
    od.update(0.0, 0.0, 0.0)
    od.update(0.1, 0.1, 0.05)
    x = od.x
    st = od.update(500.0, 0.2, 0.10)                 # 왼쪽 값이 튐
    assert od.glitches == 1 and st.x == x
    st = od.update(500.1, 0.3, 0.15)                 # 그다음부터는 정상
    assert st.x > x
    od.update(float("nan"), 0.4, 0.2)
    assert od.glitches == 2


def test_resample_fixed_count_for_any_input_count():
    """점 개수가 235~245로 달라도 항상 240개, 같은 각도 간격."""
    for n in (235, 238, 240, 241, 243, 245):
        inc = (6.2813 - 0.0247) / (n - 1)
        ang = 0.0247 + inc * np.arange(n)
        r = (1.0 + 0.5 * np.cos(ang)).astype(np.float32)          # 각도에 따라 매끄럽게 변하는 거리
        out, a0, oinc = resample_scan(r, 0.0247, inc, 240)
        assert len(out) == 240 and a0 == 0.0 and abs(oinc - TWO_PI / 240) < 1e-12
        truth = 1.0 + 0.5 * np.cos(np.arange(240) * oinc)
        assert np.isfinite(out).all() and np.abs(out - truth).max() < 0.01, n


def test_resample_keeps_invalid_and_gaps():
    n = 240
    inc = TWO_PI / n
    r = np.full(n, 2.0, np.float32)
    r[100] = np.inf
    r[101] = 0.0
    out, _, _ = resample_scan(r, 0.0, inc, 240)
    assert np.isinf(out[100]) and out[101] == 0.0 and out[50] == 2.0
    half, _, _ = resample_scan(np.full(60, 1.0, np.float32), 0.0, inc, 240)   # 앞쪽 90°만 있는 스캔
    assert np.isfinite(half[:60]).all() and np.isinf(half[80:]).all()
    assert np.isinf(resample_scan(np.zeros(0), 0.0, inc, 240)[0]).all()


def test_robot_dimensions_in_config():
    """바퀴 치수는 config/params.yaml의 robot에서 읽는다 (보정할 때 이 값만 바꿈). 지금은 공식값."""
    from floor_dirt.config import load_params
    robot = load_params()["robot"]
    assert 0.28 <= robot["wheel_separation"] <= 0.31 and robot["wheel_radius"] == 0.033
    assert robot["scan_points"] == 240
    od = WheelOdometry(robot["wheel_radius"], robot["wheel_separation"])
    od.update(0.0, 0.0, 0.0)
    wheel = robot["wheel_separation"] * math.pi / robot["wheel_radius"]      # 한 바퀴에 필요한 바퀴 각도
    _drive(od, 200, -wheel / 200, wheel / 200)
    assert abs(math.degrees(od.total_yaw) - 360.0) < 1e-6
