#!/usr/bin/env python3
"""LiDAR 장착 각도 확인: 로봇 몸체 면과 평행한 평평한 벽을 스캔에서 찾아, 스캔상 벽이 몇 도 돌아가 보이는지 출력.

로봇의 한 면(앞·뒤·왼쪽·오른쪽)을 벽과 평행하게 두고(양 끝에서 벽까지 거리를 같게, 20~60 cm), robot.sh를 켠 뒤:
  ./scripts/lidar_yaw_check.sh --side back right      (뒤쪽·오른쪽 벽, conda test1001)
  ./scripts/lidar_yaw_check.sh                        (기본: 앞쪽 벽)
각 벽에서 잰 값이 0° 근처면 LiDAR가 로봇과 맞게 달린 것, 여러 벽에서 비슷하게 ±몇 도면 그만큼 돌아가 달린 것.
"""

import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


SIDES = {"front": 0.0, "left": 90.0, "back": 180.0, "right": -90.0}   # 로봇 기준 벽 방향 [deg], 왼쪽 +


def wall_angle(ranges, angle_min, angle_inc, side_deg=0.0, fov_deg=35.0, iters=5):
    # type: (np.ndarray, float, float, float, float, int) -> tuple
    """side_deg 방향(로봇 기준) ±fov 안 점으로 벽 직선을 맞춰
    (벽을 향한 방향 − side_deg [deg], 가장 가까운 점 방향 − side_deg [deg], 쓴 점 수).
    로봇 면과 평행한 벽이면 둘 다 0°여야 한다."""
    r = np.asarray(ranges, dtype=np.float64)
    a = angle_min + angle_inc * np.arange(len(r)) - math.radians(side_deg)   # 그 벽이 '정면'이 되게 돌림
    a = np.arctan2(np.sin(a), np.cos(a))
    ok = np.isfinite(r) & (r > 0.1) & (np.abs(a) < math.radians(fov_deg))
    x, y = r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])
    if len(x) < 5:
        return None
    keep = np.ones(len(x), bool)
    for _ in range(iters):                       # 벽에서 먼 점(박스 모서리·다른 물체)은 빼고 다시 맞춤
        k, c = np.polyfit(y[keep], x[keep], 1)
        res = np.abs(x - (k * y + c))
        new = res < max(0.02, 2.5 * np.median(res[keep]))
        if new.sum() < 5 or (new == keep).all():
            break
        keep = new
    near = a[ok][keep][np.argmin(r[ok][keep])]   # 벽으로 판단된 점 중에서만 (다른 물체·모서리 제외)
    return -math.degrees(math.atan(k)), math.degrees(near), int(keep.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scans", type=int, default=10, help="평균낼 스캔 수")
    ap.add_argument("--side", nargs="+", choices=sorted(SIDES), default=["front"],
                    help="로봇 몸체와 평행한 벽이 있는 쪽 (여러 개 가능: --side back right)")
    ap.add_argument("--fov", type=float, default=35.0, help="그 방향 ±몇 도 안의 점으로 벽을 맞출지")
    args = ap.parse_args()

    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import LaserScan

    rclpy.init()
    node = rclpy.create_node("lidar_yaw_check")
    scans = []
    node.create_subscription(LaserScan, "/scan", lambda m: scans.append(m), qos_profile_sensor_data)
    print("[yaw_check] /scan {}개 받는 중...".format(args.scans), flush=True)
    while len(scans) < args.scans and rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.5)
    node.destroy_node()
    rclpy.shutdown()
    print("[yaw_check] frame_id {}, 스캔 {}개".format(scans[0].header.frame_id, len(scans)))
    vals = []
    for side in args.side:
        res = [wall_angle(m.ranges, m.angle_min, m.angle_increment, SIDES[side], args.fov) for m in scans]
        res = [x for x in res if x is not None]
        if not res:
            print("[yaw_check] {:<5}: ±{}° 안에 점이 없습니다 (벽이 그쪽 20~60 cm에 있나요?)".format(side, args.fov))
            continue
        w = float(np.median([x[0] for x in res]))
        n = float(np.median([x[1] for x in res]))
        vals.append(w)
        print("[yaw_check] {:<5} 벽: 벽을 향한 방향 {:+.1f}°, 가장 가까운 점 방향 {:+.1f}° (벽 점 약 {}개)".format(
            side, w, n, int(np.median([x[2] for x in res]))))
    if not vals:
        raise SystemExit(1)
    m = float(np.mean(vals))
    print("[yaw_check] → 0° 근처면 LiDAR 정렬 정상. 벽들이 비슷하게 X°면 스캔이 X° 돌아가 보이는 것")
    print("[yaw_check]   평균 {:+.1f}° → LiDAR가 약 {:+.1f}° 돌아가 달림 (왼쪽 +)".format(m, -m))


if __name__ == "__main__":
    main()
