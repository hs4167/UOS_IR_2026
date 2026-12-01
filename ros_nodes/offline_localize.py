#!/usr/bin/env python3
"""주행 후 위치 계산: raw/bag(/scan, /odom, /tf)을 천천히 재생하며 slam_toolbox 위치 추정 → 사진마다 지도 위치.

scripts/localize_offline.sh가 slam_toolbox(localization 모드, use_sim_time)와 함께 실행한다. 젯슨 conda test1001 + Foxy.

- Foxy의 `ros2 bag play`는 /clock을 내지 않아서, 이 노드가 bag을 직접 읽어 /clock과 메시지를 같이 낸다
  (bag의 SQLite 파일을 파이썬 기본 sqlite3로 읽음 — rosbag2_py 불필요).
  slam_toolbox는 bag 시각을 '현재 시각'으로 보고 녹화 때와 똑같은 순서로 계산한다. --speed로 느리게 재생할 수 있다.
- bag의 /tf_static은 쓰지 않고 base_footprint → base_scan(LiDAR 위치, params exclusion.lidar_origin)만 직접 낸다.
- 재생이 끝나면 쌓인 TF로 각 사진 시각의 map → base_footprint를 구해 data/<run>/ 데이터셋을 만든다.
- 실제 로봇과 섞이지 않게 localize_offline.sh가 다른 ROS_DOMAIN_ID로 실행한다.
"""

import argparse
import math
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from floor_dirt.config import load_params  # noqa: E402
from floor_dirt.masks import scan_to_points  # noqa: E402
from floor_dirt.offline_pose import ScanIndex, assemble_dataset, raw_dir, read_bag_sqlite, read_image_log  # noqa: E402
from floor_dirt.recording import quat_to_yaw  # noqa: E402

TOPICS = ("/scan", "/odom", "/tf")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="data/<run> (raw/ 안에 bag과 사진)")
    ap.add_argument("--speed", type=float, default=0.5, help="재생 속도 배율 (0.5 = 절반 속도)")
    ap.add_argument("--warmup", type=float, default=5.0, help="재생 전 slam_toolbox 준비 대기 [s]")
    ap.add_argument("--slop", type=float, default=0.05, help="사진·스캔 시각 차 허용 [s]")
    ap.add_argument("--note", default="")
    ap.add_argument("--map", default=None, help="LiDAR 지도 yaml (확인 그림 raw/localization_check.png 용)")
    args = ap.parse_args()

    import rclpy
    import tf2_ros
    from geometry_msgs.msg import TransformStamped
    from rclpy.duration import Duration
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.parameter import Parameter
    from rclpy.serialization import deserialize_message
    from rclpy.time import Time
    from rosgraph_msgs.msg import Clock
    from rosidl_runtime_py.utilities import get_message

    params = load_params()
    lo = params["exclusion"].get("lidar_origin", (-0.064, 0.0))
    lidar_pose = (float(lo[0]), float(lo[1]), 0.0)
    bag_dir = os.path.join(raw_dir(args.run), "bag")
    images = read_image_log(args.run)
    if not images:
        raise SystemExit("사진이 없습니다: {}/raw/images.csv".format(args.run))

    try:
        types, msgs = read_bag_sqlite(bag_dir, TOPICS)
    except FileNotFoundError as e:
        raise SystemExit(str(e))
    missing = [t for t in TOPICS if t not in types or not any(m[1] == t for m in msgs)]
    if missing:
        raise SystemExit("bag에 없는(또는 메시지가 없는) 토픽: {} (녹화 때 robot.sh가 켜져 있었나요?)".format(missing))
    t0, t1 = msgs[0][0], msgs[-1][0]
    dur = (t1 - t0) * 1e-9
    print("[offline] bag {:.0f}초, 메시지 {}개, 사진 {}장, 재생 {}배속 (약 {:.0f}초)".format(
        dur, len(msgs), len(images), args.speed, dur / args.speed + args.warmup), flush=True)

    rclpy.init()
    node = rclpy.create_node("offline_localize",
                             parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)])
    pub_clock = node.create_publisher(Clock, "/clock", 10)
    pubs = {tp: node.create_publisher(get_message(types[tp]), tp, 50) for tp in TOPICS}
    buf = tf2_ros.Buffer(cache_time=Duration(seconds=dur + 120.0))
    tf2_ros.TransformListener(buf, node)
    static = tf2_ros.StaticTransformBroadcaster(node)
    ex = MultiThreadedExecutor(num_threads=2)
    ex.add_node(node)
    spin = threading.Thread(target=ex.spin, daemon=True)
    spin.start()

    def clock(ns):
        c = Clock()
        c.clock.sec, c.clock.nanosec = int(ns // 1_000_000_000), int(ns % 1_000_000_000)
        pub_clock.publish(c)

    st = TransformStamped()
    st.header.stamp.sec, st.header.stamp.nanosec = int(t0 // 1_000_000_000), int(t0 % 1_000_000_000)
    st.header.frame_id, st.child_frame_id = "base_footprint", "base_scan"
    st.transform.translation.x, st.transform.translation.y = lidar_pose[0], lidar_pose[1]
    st.transform.rotation.w = 1.0
    static.sendTransform(st)

    print("[offline] slam_toolbox 준비 대기 {:.0f}초".format(args.warmup), flush=True)
    end = time.monotonic() + args.warmup
    while time.monotonic() < end:
        clock(t0)
        time.sleep(0.05)

    scans = []
    traj = []
    start = time.monotonic()
    last_print = start
    for t, topic, data in msgs:
        target = start + (t - t0) * 1e-9 / args.speed
        delay = target - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        clock(t)
        msg = deserialize_message(data, get_message(types[topic]))
        pubs[topic].publish(msg)
        if topic == "/scan":
            s = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            scans.append((s, scan_to_points(msg.ranges, msg.angle_min, msg.angle_increment, msg.range_min,
                                            msg.range_max, sensor_pose=lidar_pose).astype(np.float32)))
        if time.monotonic() - last_print >= 5.0:
            try:
                tf = buf.lookup_transform("map", "base_footprint", Time())
                q = tf.transform.rotation
                p = "x {:+.2f} y {:+.2f} yaw {:+.0f}°".format(tf.transform.translation.x, tf.transform.translation.y,
                                                              math.degrees(quat_to_yaw(q.x, q.y, q.z, q.w)))
            except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
                p = "map 위치 아직 없음"
            print("[offline] {:.0f} / {:.0f}초 | {}".format((t - t0) * 1e-9, dur, p), flush=True)
            last_print = time.monotonic()
    for _ in range(40):                                     # 마지막 계산이 TF로 나올 시간
        clock(t1 + 50_000_000)
        time.sleep(0.05)

    def pose_at(stamp):
        try:
            tf = buf.lookup_transform("map", "base_footprint", Time(nanoseconds=int(round(stamp * 1e9))))
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
            return None
        tr, q = tf.transform.translation, tf.transform.rotation
        pose = (tr.x, tr.y, quat_to_yaw(q.x, q.y, q.z, q.w))
        traj.append((stamp,) + pose)
        return pose

    stats = assemble_dataset(args.run, pose_at, ScanIndex(scans), args.slop,
                             meta={"pose_frame": "map", "speed": args.speed, "note": args.note,
                                   "bag_seconds": round(dur, 1)})
    with open(os.path.join(raw_dir(args.run), "trajectory.csv"), "w") as f:
        f.write("stamp,x,y,yaw\n")
        for row in traj:
            f.write("{:.6f},{:.4f},{:.4f},{:.5f}\n".format(*row))
    if args.map and stats["saved"]:
        import cv2
        from floor_dirt.dataset import FrameDataset
        from floor_dirt.offline_pose import render_localization_check
        ds = FrameDataset(args.run)
        frames = []
        for i in range(len(ds)):
            fid, _stamp, pose = ds._rows[i]
            sp = os.path.join(args.run, "scans", "{:06d}.npy".format(fid))
            frames.append((pose, np.load(sp) if os.path.exists(sp) else None))
        out_png = os.path.join(raw_dir(args.run), "localization_check.png")
        cv2.imwrite(out_png, render_localization_check(args.map, frames, every=max(1, len(frames) // 25)))
        print("[offline] 확인 그림: {} (스캔이 벽에 겹치면 위치 정상)".format(out_png), flush=True)
    print("[offline] 완료: 사진 {}장 중 {}장에 위치 (위치 없음 {}, 스캔 없음 {}) → {}".format(
        stats["images"], stats["saved"], stats["no_pose"], stats["no_scan"], args.run), flush=True)
    if stats["saved"] == 0:
        print("[offline] 위치를 하나도 못 붙였습니다. slam_toolbox 터미널 로그(지도 불러오기, Message Filter)를 확인하세요",
              flush=True)
    ex.shutdown()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
