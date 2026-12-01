import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from lidar_yaw_check import SIDES, wall_angle  # noqa: E402



def _scan_of_wall(dist, mount_deg, n=230, side_deg=0.0):
    """LiDAR가 mount_deg 돌아가 달린 로봇이 side_deg 쪽의 평행한 벽(dist m)을 본 스캔."""
    ang = np.linspace(-math.pi, math.pi, n, endpoint=False)
    world = ang + math.radians(mount_deg) - math.radians(side_deg)   # 그 벽 기준 실제 방향
    with np.errstate(divide="ignore"):
        r = np.where(np.cos(world) > 0.2, dist / np.cos(world), np.inf)
    r[np.random.RandomState(0).rand(n) < 0.05] = 0.0        # 빠진 점
    return r, -math.pi, 2 * math.pi / n


def test_aligned_lidar_reads_zero():
    r, a0, inc = _scan_of_wall(0.4, 0.0)
    w, near, n = wall_angle(r, a0, inc)
    assert abs(w) < 0.5 and abs(near) < 2.0 and n > 20


def test_rotated_lidar_detected():
    r, a0, inc = _scan_of_wall(0.4, 10.0)
    w, near, _ = wall_angle(r, a0, inc)
    assert abs(w + 10.0) < 0.7 and abs(near + 10.0) < 2.0     # LiDAR +10° → 벽이 −10° 방향에 보임


def test_back_and_right_walls():
    for side in ("back", "right"):
        r, a0, inc = _scan_of_wall(0.3, 10.0, side_deg=SIDES[side])
        w, near, _ = wall_angle(r, a0, inc, SIDES[side])
        assert abs(w + 10.0) < 0.7 and abs(near + 10.0) < 2.0, side
        r, a0, inc = _scan_of_wall(0.3, 0.0, side_deg=SIDES[side])
        w, _, _ = wall_angle(r, a0, inc, SIDES[side])
        assert abs(w) < 0.5, side


def test_nearest_ignores_closer_object_off_wall():
    """범위 끝에 벽보다 가까운 물체(모서리·다리)가 있어도 가장 가까운 점은 벽 위에서 찾는다."""
    r, a0, inc = _scan_of_wall(0.4, 0.0)
    ang = a0 + inc * np.arange(len(r))
    r[np.abs(ang - math.radians(-34)) < math.radians(1.5)] = 0.2
    w, near, _ = wall_angle(r, a0, inc)
    assert abs(w) < 0.5 and abs(near) < 2.0
