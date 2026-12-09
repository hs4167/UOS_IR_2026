"""LiDAR 스캔을 항상 같은 점 개수·같은 각도 간격으로 바꾼다. ROS와 무관.

만든 이유 (docs/실험_기록.md 2026-12-02): LDS-02(ld08_driver)는 스캔마다 점 개수가 235~245개로 달라진다.
slam_toolbox는 처음 본 스캔의 개수(예: 240)와 다른 스캔을
  "LaserRangeScan contains 241 range readings, expected 240"
이라며 버린다. 실기 bag에서는 1213개 중 240개짜리가 205개(17%)뿐이라 스캔의 83%가 위치 계산에 쓰이지 못했다.
그래서 0 ~ 2π를 n칸으로 고정하고 각 칸에 가장 가까운 원래 점의 거리를 넣어 다시 내보낸다 (ros_nodes/robot_fix.py).
"""

import math
from typing import Tuple

import numpy as np

TWO_PI = 2.0 * math.pi


def resample_scan(ranges, angle_min, angle_increment, n_out=240, max_gap=1.5):
    # type: (np.ndarray, float, float, int, float) -> Tuple[np.ndarray, float, float]
    """(n_out개 거리, angle_min=0, angle_increment=2π/n_out).

    출력 k번째 각도 = k × 2π/n_out. 가장 가까운 입력 점의 거리를 쓴다 (벽 가장자리에서 가짜 중간값이 생기지 않게 보간 안 함).
    입력 점이 max_gap × 입력 간격보다 멀면 그 칸은 inf (측정 없음).
    """
    r = np.asarray(ranges, dtype=np.float32)
    out_inc = TWO_PI / n_out
    out = np.full(n_out, np.inf, np.float32)
    if len(r) == 0 or angle_increment == 0:
        return out, 0.0, out_inc
    ang_out = np.arange(n_out) * out_inc
    idx = np.round((ang_out - angle_min) / angle_increment).astype(np.int64)
    err = np.abs(angle_min + idx * angle_increment - ang_out)
    idx_w = idx % len(r)
    # 한 바퀴를 도는 스캔이면 끝과 처음이 이어지므로 감아서 찾는다
    full_turn = abs(len(r) * angle_increment) > TWO_PI * 0.9
    ok = (err <= max_gap * abs(angle_increment)) & (((idx >= 0) & (idx < len(r))) | full_turn)
    out[ok] = r[idx_w[ok]]
    return out, 0.0, out_inc
