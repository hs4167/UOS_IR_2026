#!/usr/bin/env python3
"""조종 명령 녹화: teleop이 내보내는 /cmd_vel을 시각과 함께 routes/<이름>.csv로 저장한다.

젯슨 전용, conda test1001 + Foxy. 실행: ./scripts/drive_record.sh <이름>
teleop.sh로 주행하는 동안 켜 두고, 주행이 끝나 멈춘 뒤 Ctrl+C → 저장.
첫 번째 움직이는 명령부터 기록한다 (그 전 대기 시간은 버림).
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from floor_dirt.config import REPO_ROOT  # noqa: E402
from floor_dirt.drive_log import DriveLog, render_preview  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", help="경로 이름 → routes/<이름>.csv")
    ap.add_argument("--topic", default="/cmd_vel")
    ap.add_argument("--force", action="store_true", help="같은 이름이 있으면 덮어쓰기")
    args = ap.parse_args()

    path = os.path.join(REPO_ROOT, "routes", args.name + ".csv")
    if os.path.exists(path) and not args.force:
        raise SystemExit("이미 있습니다: {} (덮어쓰려면 --force)".format(path))

    import rclpy
    from geometry_msgs.msg import Twist

    rclpy.init()
    node = rclpy.create_node("drive_recorder")
    samples = []

    def on_cmd(msg):
        samples.append((time.monotonic(), float(msg.linear.x), float(msg.angular.z)))

    node.create_subscription(Twist, args.topic, on_cmd, 10)
    print("[drive_record] {} 녹화 중 → {} (teleop으로 주행, 끝나면 멈춘 뒤 Ctrl+C)".format(args.topic, path), flush=True)
    last_print = time.monotonic()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.2)
            if time.monotonic() - last_print > 5.0:
                moving = DriveLog.from_samples(samples)
                print("[drive_record] 명령 {}개 수신, 출발 후 {:.0f}초".format(len(samples), moving.duration), flush=True)
                last_print = time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    log = DriveLog.from_samples(samples)
    if not log.commands:
        raise SystemExit("[drive_record] 움직이는 명령을 받지 못했습니다. teleop.sh가 켜져 있었는지 확인하세요")
    log.save(path)
    import cv2
    cv2.imwrite(os.path.join(REPO_ROOT, "routes", args.name + ".png"), render_preview(log))
    s = log.summary()
    print("[drive_record] 저장: {} | {}초, 명령 변화 {}개, 이동 약 {} m, 회전 합 {}° (명령 기준 계산)".format(
        path, s["duration_s"], s["commands"], s["distance_m"], s["turn_deg"]))
    print("[drive_record] 경로 미리보기: routes/{}.png".format(args.name))


if __name__ == "__main__":
    main()
