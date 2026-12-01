import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from lidar_yaw_check import wall_angle  # noqa: E402



def _scan_of_wall(dist, mount_deg, n=230):
    """LiDAR가 mount_deg 돌아가 달린 로봇이 정면 벽(수직, dist m)을 본 스캔."""
    ang = np.linspace(-math.pi, math.pi, n, endpoint=False)
    world = ang + math.radians(mount_deg)                   # 스캔 각도 → 로봇 기준 실제 방향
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
