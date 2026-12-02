#!/usr/bin/env python3
"""bringup 보정 노드: (1) 바퀴 엔코더로 /odom·TF를 직접 계산, (2) LiDAR 스캔을 고정 점 개수로 변환.

launch/robot_lds02.launch.py가 robot.sh와 함께 실행한다 (시스템 python3 + Foxy, numpy·rclpy만 사용).

(1) /joint_states → /odom, TF odom → base_footprint
    turtlebot3_node 2.1.1의 odom은 자세 변수를 초기화하지 않아 실행마다 yaw가 멈출 수 있다 (floor_dirt/wheel_odom.py).
    launch가 turtlebot3_node의 TF 발행을 끄고 /odom을 /odom_tb3로 돌려 두므로, 이 노드가 내는 값만 쓰인다.
(2) /scan_raw → /scan
    LDS-02는 스캔마다 점 개수가 달라 slam_toolbox가 대부분 버린다 (floor_dirt/scan_fix.py).
    launch가 ld08_driver의 /scan을 /scan_raw로 돌려 두고, 이 노드가 고정 개수(기본 240)로 바꿔 /scan으로 낸다.

10초마다 상태 한 줄을 찍는다: 위치, 누적 회전, 엔코더 튐 횟수, 스캔 변환 수.
"""

import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from floor_dirt.scan_fix import resample_scan  # noqa: E402
from floor_dirt.wheel_odom import WheelOdometry  # noqa: E402

LEFT, RIGHT = "wheel_left_joint", "wheel_right_joint"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--radius", type=float, default=0.033, help="바퀴 반지름 [m]")
    ap.add_argument("--separation", type=float, default=0.287, help="좌우 바퀴 간격 [m]")
    ap.add_argument("--no-odom", action="store_true", help="odom 계산 끄기")
    ap.add_argument("--no-scan", action="store_true", help="스캔 변환 끄기")
    ap.add_argument("--scan-points", type=int, default=240, help="변환 후 스캔 점 개수")
    ap.add_argument("--odom-frame", default="odom")
    ap.add_argument("--base-frame", default="base_footprint")
    args, _ = ap.parse_known_args()          # launch가 붙이는 --ros-args 등은 무시

    import rclpy
    import tf2_ros
    from geometry_msgs.msg import TransformStamped
    from nav_msgs.msg import Odometry
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState, LaserScan

    rclpy.init()
    node = rclpy.create_node("robot_fix")
    st = {"scans": 0, "joints": 0, "t_log": time.monotonic(), "warned": False}

    if not args.no_odom:
        od = WheelOdometry(args.radius, args.separation)
        tfb = tf2_ros.TransformBroadcaster(node)
        pub_odom = node.create_publisher(Odometry, "odom", 10)

        def on_joint(msg):
            try:
                il, ir = msg.name.index(LEFT), msg.name.index(RIGHT)
            except ValueError:
                if not st["warned"]:
                    node.get_logger().warn("joint_states에 {}/{}가 없습니다: {}".format(LEFT, RIGHT, list(msg.name)))
                    st["warned"] = True
                return
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            s = od.update(float(msg.position[il]), float(msg.position[ir]), stamp)
            st["joints"] += 1
            qz, qw = math.sin(s.yaw / 2.0), math.cos(s.yaw / 2.0)
            o = Odometry()
            o.header.stamp = msg.header.stamp
            o.header.frame_id = args.odom_frame
            o.child_frame_id = args.base_frame
            o.pose.pose.position.x, o.pose.pose.position.y = s.x, s.y
            o.pose.pose.orientation.z, o.pose.pose.orientation.w = qz, qw
            o.twist.twist.linear.x, o.twist.twist.angular.z = s.v, s.w
            pub_odom.publish(o)
            tf = TransformStamped()
            tf.header = o.header
            tf.child_frame_id = args.base_frame
            tf.transform.translation.x, tf.transform.translation.y = s.x, s.y
            tf.transform.rotation.z, tf.transform.rotation.w = qz, qw
            tfb.sendTransform(tf)

        node.create_subscription(JointState, "joint_states", on_joint, 50)

    if not args.no_scan:
        pub_scan = node.create_publisher(LaserScan, "scan", 10)

        def on_scan(msg):
            ranges, a0, inc = resample_scan(msg.ranges, msg.angle_min, msg.angle_increment, args.scan_points)
            out = LaserScan()
            out.header = msg.header
            out.angle_min = a0
            out.angle_increment = inc
            out.angle_max = a0 + inc * (args.scan_points - 1)
            out.scan_time = msg.scan_time
            out.time_increment = msg.scan_time / args.scan_points if msg.scan_time > 0 else 0.0
            out.range_min, out.range_max = msg.range_min, msg.range_max
            out.ranges = ranges.tolist()
            pub_scan.publish(out)
            st["scans"] += 1

        node.create_subscription(LaserScan, "scan_raw", on_scan, qos_profile_sensor_data)

    def on_timer():
        el = time.monotonic() - st["t_log"]
        line = "[robot_fix]"
        if not args.no_odom:
            line += " odom x {:+.2f} y {:+.2f} yaw {:+.1f}° | 누적 회전 {:+.0f}° 이동 {:.2f} m | 엔코더 {:.0f} Hz, 튐 {}".format(
                od.x, od.y, math.degrees(od.yaw), math.degrees(od.total_yaw), od.distance, st["joints"] / el, od.glitches)
        if not args.no_scan:
            line += " | 스캔 {:.1f} Hz → {}점".format(st["scans"] / el, args.scan_points)
        print(line, flush=True)
        st["joints"], st["scans"], st["t_log"] = 0, 0, time.monotonic()

    node.create_timer(10.0, on_timer)
    print("[robot_fix] 시작: odom {} (바퀴 반지름 {} m, 간격 {} m), 스캔 변환 {}".format(
        "끔" if args.no_odom else "/joint_states → /odom + TF", args.radius, args.separation,
        "끔" if args.no_scan else "/scan_raw → /scan ({}점)".format(args.scan_points)), flush=True)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
