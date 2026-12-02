"""TurtleBot3 bringup (LDS-02 LiDAR용). scripts/robot.sh가 LDS_MODEL=LDS-02일 때 실행한다.

젯슨에 설치된 turtlebot3_bringup(2.1.0 계열)의 robot.launch.py는 LDS_MODEL을 보지 않고
항상 LDS-01 드라이버(hlds_laser_publisher)를 띄운다. 우리 LiDAR는 LDS-02(LD08)라서
그 드라이버로는 /scan이 나오지 않는다 (docs/실험_기록.md 2026-11-19).

공식 robot.launch.py와 같은 구성에서 LiDAR 드라이버만 ld08_driver로 바꿨다.
  - turtlebot3_state_publisher.launch.py (로봇 모델·TF)
  - ld08_driver (LDS-02 → /scan, frame_id base_scan, USB 변환 칩 CP2102를 찾아 포트 자동 선택)
  - turtlebot3_node (OpenCR ↔ /cmd_vel, /odom, /battery_state ...)
ld08_driver는 ~/ld08_ws에 따로 빌드한다 (README 참고).

fix:=true (robot.sh 기본값. 끄려면 TB3_FIX=0)
  ros_nodes/robot_fix.py를 함께 띄워 두 가지를 대신한다 (원인·근거: docs/실험_기록.md 2026-12-02).
  1. odom: turtlebot3_node 2.1.1은 자세 변수를 초기화하지 않아 실행마다 yaw가 멈출 수 있다 (IMU 설정과 무관).
     → turtlebot3_node의 TF 발행을 끄고(publish_tf: false) /odom을 /odom_tb3로 돌린 뒤,
       robot_fix가 /joint_states(바퀴 엔코더)로 /odom과 TF odom → base_footprint를 낸다.
  2. 스캔: LDS-02는 스캔마다 점 개수가 달라 slam_toolbox가 대부분 버린다.
     → ld08_driver의 /scan을 /scan_raw로 돌리고, robot_fix가 240점으로 고정해 /scan으로 낸다.

use_imu:=false (fix:=false일 때만 의미 있음): turtlebot3_node가 회전을 IMU 대신 바퀴로 계산.

설정은 공식 설정 파일을 복사해 해당 값만 바꾼 임시 파일로 넘긴다
(launch에서 dict로 덮어쓰면 Foxy에선 파일의 노드별 값이 우선해 적용되지 않는다).
"""

import os
import tempfile

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, LogInfo, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def tb3_params(src, use_imu, publish_tf):
    """공식 turtlebot3 설정 파일에서 odometry.use_imu / publish_tf만 바꾼 임시 파일 경로와 바퀴 치수를 돌려준다."""
    with open(src) as f:
        cfg = yaml.safe_load(f)
    found = False
    wheels = {}
    for node in cfg.values():
        prm = (node or {}).get("ros__parameters", {})
        odom = prm.get("odometry")
        if isinstance(odom, dict) and "use_imu" in odom:
            odom["use_imu"] = bool(use_imu)
            odom["publish_tf"] = bool(publish_tf)
            found = True
        if isinstance(prm.get("wheels"), dict):
            wheels = prm["wheels"]
    if not found:
        raise RuntimeError("{}에 odometry.use_imu가 없습니다".format(src))
    fd, path = tempfile.mkstemp(prefix="tb3_params_", suffix=".yaml")
    with os.fdopen(fd, "w") as f:
        yaml.safe_dump(cfg, f)
    return path, float(wheels.get("radius", 0.033)), float(wheels.get("separation", 0.287))


def _on(context, sub):
    return context.perform_substitution(sub).strip().lower() not in ("false", "0", "no")


def robot_nodes(context, usb_port, tb3_param_dir, use_imu, fix):
    fix_on = _on(context, fix)
    imu = _on(context, use_imu) and not fix_on
    param_file, radius, separation = tb3_params(context.perform_substitution(tb3_param_dir), imu, publish_tf=not fix_on)
    actions = [LogInfo(msg="[robot_lds02] fix = {} | turtlebot3_node: use_imu = {}, publish_tf = {} ({})".format(
        fix_on, imu, not fix_on, param_file))]
    actions.append(Node(
        package="ld08_driver", executable="ld08_driver", name="ld08_driver", output="screen",
        remappings=[("scan", "scan_raw"), ("/scan", "/scan_raw")] if fix_on else []))
    actions.append(Node(
        package="turtlebot3_node", executable="turtlebot3_ros",
        parameters=[param_file],
        arguments=["-i", context.perform_substitution(usb_port)],
        remappings=[("odom", "odom_tb3"), ("/odom", "/odom_tb3")] if fix_on else [],
        output="screen"))
    if fix_on:
        # 바퀴 치수는 config/params.yaml의 robot 값(실측 보정)을 우선, 없으면 공식 설정 파일 값
        robot = {}
        try:
            with open(os.path.join(REPO, "config", "params.yaml"), encoding="utf-8") as f:
                robot = (yaml.safe_load(f) or {}).get("robot") or {}
        except OSError:
            pass
        radius = float(robot.get("wheel_radius", radius))
        separation = float(robot.get("wheel_separation", separation))
        actions.append(ExecuteProcess(
            cmd=["python3", "-u", os.path.join(REPO, "ros_nodes", "robot_fix.py"),
                 "--radius", str(radius), "--separation", str(separation),
                 "--scan-points", str(int(robot.get("scan_points", 240)))],
            output="screen"))
    return actions


def generate_launch_description():
    model = os.environ.get("TURTLEBOT3_MODEL", "waffle_pi")
    bringup_dir = get_package_share_directory("turtlebot3_bringup")

    usb_port = LaunchConfiguration("usb_port", default="/dev/ttyACM0")
    tb3_param_dir = LaunchConfiguration(
        "tb3_param_dir", default=os.path.join(bringup_dir, "param", model + ".yaml"))
    use_sim_time = LaunchConfiguration("use_sim_time", default="false")
    use_imu = LaunchConfiguration("use_imu", default="true")
    fix = LaunchConfiguration("fix", default="true")

    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value=use_sim_time,
                              description="Use simulation (Gazebo) clock if true"),
        DeclareLaunchArgument("usb_port", default_value=usb_port,
                              description="Connected USB port with OpenCR"),
        DeclareLaunchArgument("tb3_param_dir", default_value=tb3_param_dir,
                              description="Full path to turtlebot3 parameter file to load"),
        DeclareLaunchArgument("use_imu", default_value=use_imu,
                              description="false = 회전을 IMU 대신 바퀴 엔코더로 계산"),
        DeclareLaunchArgument("fix", default_value=fix,
                              description="true = robot_fix.py가 odom(바퀴 엔코더)과 고정 점 개수 스캔을 냄"),

        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(bringup_dir, "launch", "turtlebot3_state_publisher.launch.py")),
            launch_arguments={"use_sim_time": use_sim_time}.items(),
        ),

        OpaqueFunction(function=robot_nodes, args=[usb_port, tb3_param_dir, use_imu, fix]),
    ])
