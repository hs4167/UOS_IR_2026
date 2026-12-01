#!/usr/bin/env python3
"""LiDAR 장착 각도 확인: 로봇 정면을 평평한 벽에 수직으로 두고 실행하면, 스캔에서 본 벽이 몇 도 기울었는지 출력.

로봇 앞면 양 끝에서 벽까지 거리를 같게 맞추고(30~50 cm), robot.sh를 켠 뒤:
  ./scripts/lidar_yaw_check.sh            (conda test1001)
벽 기울기·가장 가까운 점 방향이 0° 근처면 LiDAR가 정면과 맞게 달린 것. ±몇 도면 그만큼 돌아가 있는 것.
"""

import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def wall_angle(ranges, angle_min, angle_inc, fov_deg=35.0, iters=5):
    # type: (np.ndarray, float, float, float, int) -> tuple
    """정면 ±fov 안 점으로 벽 직선(x = k*y + c)을 맞춰 (벽 수직 방향 [deg], 가장 가까운 점 방향 [deg], 쓴 점 수).

    벽 수직 방향 = 스캔에서 본 '벽을 똑바로 향하는 방향'. 정면 벽이면 0°여야 한다 (가장 가까운 점 방향과 같은 뜻)."""
    r = np.asarray(ranges, dtype=np.float64)
    a = angle_min + angle_inc * np.arange(len(r))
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
    near = a[ok][np.argmin(r[ok])]
    return -math.degrees(math.atan(k)), math.degrees(near), int(keep.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scans", type=int, default=10, help="평균낼 스캔 수")
    ap.add_argument("--fov", type=float, default=35.0, help="정면 ±몇 도 안의 점으로 벽을 맞출지")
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
    res = [wall_angle(s.ranges, s.angle_min, s.angle_increment, args.fov) for s in scans]
    res = [x for x in res if x is not None]
    if not res:
        raise SystemExit("[yaw_check] 정면 ±{}° 안에 점이 없습니다. 벽을 로봇 앞 30~50 cm에 두세요".format(args.fov))
    w = np.median([x[0] for x in res])
    n = np.median([x[1] for x in res])
    print("[yaw_check] frame_id {}, 스캔 {}개, 벽 점 약 {}개".format(scans[0].header.frame_id, len(res), int(np.median([x[2] for x in res]))))
    print("[yaw_check] 벽을 향한 방향 (직선 맞춤) {:+.1f}°".format(w))
    print("[yaw_check] 가장 가까운 점 방향       {:+.1f}°".format(n))
    print("[yaw_check] → 둘 다 0° 근처면 LiDAR 정렬 정상.")
    print("[yaw_check]   둘 다 비슷하게 X°면 스캔이 X° 돌아가 보이는 것 = LiDAR가 {:+.1f}° 돌아가 달림 (왼쪽 +)".format(-w))


if __name__ == "__main__":
    main()
