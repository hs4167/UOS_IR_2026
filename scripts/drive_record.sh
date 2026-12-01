#!/usr/bin/env bash
# 조종 명령 녹화: teleop 주행 중 /cmd_vel → routes/<이름>.csv (conda test1001)
# 사용법: ./scripts/drive_record.sh <이름> [--force]   종료(저장): Ctrl+C
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=ros_conda_env.sh
source "$SCRIPT_DIR/ros_conda_env.sh"
[[ $ROS_ENV_OK -eq 1 ]] || exit 1
exec python "$SCRIPT_DIR/../ros_nodes/drive_recorder.py" "$@"
