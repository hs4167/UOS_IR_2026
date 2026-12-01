"""SLAM (지도 만들기): slam_toolbox 비동기 노드 + config/slam_toolbox.yaml. scripts/slam.sh가 실행한다.

위치 추정(launch/slam_localization.launch.py)과 같은 설정 파일을 써서, 지도를 만들 때와 위치를 찾을 때
로봇 위치·회전을 같은 방식(스캔 매칭)으로 계산한다.
"""

import os
import sys

from launch import LaunchDescription
from launch.actions import LogInfo
from launch_ros.actions import Node

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from floor_dirt.slam_params import load, mapping_config, write_temp  # noqa: E402


def generate_launch_description():
    params = write_temp(mapping_config(load(os.path.join(REPO, "config", "slam_toolbox.yaml"))), "slam_mapping_")
    return LaunchDescription([
        LogInfo(msg="[slam_mapping] config/slam_toolbox.yaml (mode mapping) → {}".format(params)),
        Node(package="slam_toolbox", executable="async_slam_toolbox_node", name="slam_toolbox",
             output="screen", parameters=[params]),
    ])
