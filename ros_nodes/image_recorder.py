#!/usr/bin/env python3
"""사진만 녹화 (위치 없이 시각만): 웹캠 직접 읽기 → data/<run>/raw/frames + images.csv. 젯슨 전용, conda test1001 + Foxy.

scripts/record_raw.sh가 rosbag(/scan, /odom, /tf)과 함께 실행한다. 위치 추정은 켜지 않는다.
위치는 주행 후 scripts/localize_offline.sh가 bag을 재생하며 계산해 사진에 붙인다 (floor_dirt/offline_pose.py).
시각은 grab 직후 ROS 시각이라 bag 메시지 시각과 같은 시계다.
"""

import argparse
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from floor_dirt.camera_settings import load_settings, open_webcam  # noqa: E402
from floor_dirt.config import REPO_ROOT  # noqa: E402
from floor_dirt.offline_pose import ImageLogWriter  # noqa: E402
from floor_dirt.recording import DirectGrabber, RateGate  # noqa: E402
from floor_dirt.tegralog import TegrastatsLogger, format_summary  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="data/<run> (사진은 <out>/raw/에 저장)")
    ap.add_argument("--rate", type=float, default=3.0, help="초당 저장 장수")
    args = ap.parse_args()

    import rclpy

    cfg_path = os.path.join(REPO_ROOT, "config", "camera_settings.yaml")
    cfg = load_settings(cfg_path) if os.path.exists(cfg_path) else {}
    try:
        cap, device, warns = open_webcam(cfg)
    except RuntimeError as e:
        raise SystemExit("[image_record] {}".format(e))
    for w in warns:
        print("[image_record] 카메라 설정 경고:", w, flush=True)
    for _ in range(10):
        cap.grab()

    rclpy.init()
    node = rclpy.create_node("image_recorder")
    log = ImageLogWriter(args.out)
    tlog = TegrastatsLogger(os.path.join(args.out, "raw", "tegrastats.log")).start()
    lock = threading.Lock()

    def clock():
        now = node.get_clock().now()
        return now.nanoseconds * 1e-9, now

    def on_frame(t, _ros_t, img):
        with lock:
            log.write(t, img)

    grabber = DirectGrabber(cap, clock, RateGate(args.rate), on_frame)
    stop = threading.Event()

    def cam_loop():
        while not stop.is_set():
            if not grabber.poll():
                time.sleep(0.02)

    th = threading.Thread(target=cam_loop, daemon=True)
    th.start()
    print("[image_record] 사진 녹화 시작: {} → {}/raw ({} 장/s). 종료: Ctrl+C".format(device, args.out, args.rate),
          flush=True)
    last = time.monotonic()
    try:
        while True:
            time.sleep(0.5)
            if time.monotonic() - last >= 5.0:
                print("[image_record] 저장 {}장 | 웹캠 {} 프레임".format(log.n, grabber.grabbed), flush=True)
                last = time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        th.join(timeout=1.0)
        cap.release()
        log.close()
        print("[image_record] " + format_summary(tlog.stop()), flush=True)
        print("[image_record] 종료: {}장 → {}/raw".format(log.n, args.out), flush=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
