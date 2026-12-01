#!/usr/bin/env bash
# LiDAR 장착 각도 확인 (로봇 정면을 벽에 수직으로 두고, robot.sh 켠 상태, conda test1001)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=ros_conda_env.sh
source "$SCRIPT_DIR/ros_conda_env.sh"
[[ $ROS_ENV_OK -eq 1 ]] || exit 1
exec python "$SCRIPT_DIR/lidar_yaw_check.py" "$@"
