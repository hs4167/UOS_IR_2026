#!/usr/bin/env python3
"""조종 명령 재생: routes/<이름>.csv의 /cmd_vel을 녹화 때와 같은 시각에 다시 내보낸다.

젯슨 전용, conda test1001 + Foxy. 실행: ./scripts/drive_play.sh <이름>

- 로봇을 녹화를 시작했을 때와 같은 출발 위치·방향에 둔다 (열린 루프 재생이라 출발 차이가 그대로 경로 차이).
- teleop.sh는 꺼야 한다 (teleop도 /cmd_vel을 계속 보내 명령이 섞임). 켜져 있으면 시작하지 않는다.
- Ctrl+C를 누르면 즉시 정지 명령을 보낸다. 끝나면 정지.
- 명령은 20 Hz로 계속 보낸다 (직전 명령 유지).
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from floor_dirt.config import REPO_ROOT  # noqa: E402
from floor_dirt.drive_log import DriveLog  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", help="routes/<이름>.csv")
    ap.add_argument("--topic", default="/cmd_vel")
    ap.add_argument("--rate", type=float, default=20.0, help="명령 송신 주기 [Hz]")
    ap.add_argument("--countdown", type=float, default=3.0, help="출발 전 대기 [s]")
    ap.add_argument("--force", action="store_true", help="다른 /cmd_vel 발행자(teleop)가 있어도 실행")
    args = ap.parse_args()

    path = args.name if args.name.endswith(".csv") else os.path.join(REPO_ROOT, "routes", args.name + ".csv")
    log = DriveLog.load(path)
    if not log.commands:
        raise SystemExit("빈 경로 파일입니다: {}".format(path))
    s = log.summary()

    import rclpy
    from geometry_msgs.msg import Twist

    rclpy.init()
    node = rclpy.create_node("drive_player")
    pub = node.create_publisher(Twist, args.topic, 10)

    def send(v, w):
        msg = Twist()
        msg.linear.x, msg.angular.z = float(v), float(w)
        pub.publish(msg)

    def stop():
        for _ in range(5):
            send(0.0, 0.0)
            time.sleep(0.02)

    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < 1.0:                     # 발행자 목록이 퍼질 시간
            rclpy.spin_once(node, timeout_sec=0.1)
        others = node.count_publishers(args.topic) - 1
        if others > 0 and not args.force:
            raise SystemExit("[drive_play] {}에 다른 발행자가 {}개 있습니다 (teleop.sh가 켜져 있나요?). "
                             "끄고 다시 실행하세요 (무시하려면 --force)".format(args.topic, others))
        print("[drive_play] {} | {}초, 이동 약 {} m, 회전 합 {}°".format(path, s["duration_s"], s["distance_m"], s["turn_deg"]))
        print("[drive_play] 로봇이 녹화 시작 때와 같은 출발 위치·방향인지 확인하세요. {:.0f}초 후 출발 (멈추려면 Ctrl+C)"
              .format(args.countdown), flush=True)
        time.sleep(args.countdown)
        start = time.monotonic()
        period = 1.0 / args.rate
        last_print = start
        while True:
            t = time.monotonic() - start
            if t > log.duration:
                break
            v, w = log.command_at(t)
            send(v, w)
            if time.monotonic() - last_print >= 5.0:
                print("[drive_play] {:.0f} / {:.0f}초".format(t, log.duration), flush=True)
                last_print = time.monotonic()
            time.sleep(max(0.0, period - ((time.monotonic() - start) - t)))
        stop()
        print("[drive_play] 완료 (정지)", flush=True)
    except KeyboardInterrupt:
        stop()
        print("\n[drive_play] 중단 (정지 명령 보냄)", flush=True)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
