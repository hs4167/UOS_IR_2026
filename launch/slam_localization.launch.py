"""위치 추정: slam_toolbox localization 모드 (AMCL 대신). scripts/localize.sh가 실행한다.

SLAM 때 저장한 지도(maps/<이름>.posegraph, .data — save_map.sh가 만듦)를 불러와,
SLAM과 같은 스캔 매칭으로 로봇 위치·회전을 찾고 TF map → odom을 낸다. /map도 다시 발행한다.

인자: map:=<maps/이름 (확장자 없이 또는 .yaml)>  x:=0 y:=0 yaw:=0 (yaw는 라디안) — 시작 위치
      use_sim_time:=true — 주행 후 bag 재생으로 위치 계산 (scripts/localize_offline.sh)
"""

import os
import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from floor_dirt.slam_params import load, localization_config, map_noext_from, posegraph_exists, write_temp  # noqa: E402


def _node(context):
    noext = map_noext_from(context.perform_substitution(LaunchConfiguration("map")))
    if not posegraph_exists(noext):
        raise RuntimeError("{}.posegraph / .data가 없습니다. SLAM 중에 ./scripts/save_map.sh 로 저장한 지도여야 합니다"
                           .format(noext))
    pose = [float(context.perform_substitution(LaunchConfiguration(k))) for k in ("x", "y", "yaw")]
    sim = context.perform_substitution(LaunchConfiguration("use_sim_time")).strip().lower() in ("true", "1", "yes")
    cfg = localization_config(load(os.path.join(REPO, "config", "slam_toolbox.yaml")), noext, pose, use_sim_time=sim)
    params = write_temp(cfg, "slam_localization_")
    return [
        LogInfo(msg="[slam_localization] 지도 {} 시작 위치 {} → {}".format(noext, pose, params)),
        Node(package="slam_toolbox", executable="localization_slam_toolbox_node", name="slam_toolbox",
             output="screen", parameters=[params]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("map", default_value=os.path.join(REPO, "maps", "classroom")),
        DeclareLaunchArgument("x", default_value="0.0"),
        DeclareLaunchArgument("y", default_value="0.0"),
        DeclareLaunchArgument("yaw", default_value="0.0"),
        DeclareLaunchArgument("use_sim_time", default_value="false",
                              description="true = 주행 후 bag 재생 위치 계산 (offline_localize.py가 /clock을 냄)"),
        OpaqueFunction(function=_node),
    ])
