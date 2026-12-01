#!/usr/bin/env bash
# 조종 명령 재생: routes/<이름>.csv → /cmd_vel (conda test1001, teleop.sh는 끌 것)
# 사용법: ./scripts/drive_play.sh <이름>   멈춤: Ctrl+C
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=ros_conda_env.sh
source "$SCRIPT_DIR/ros_conda_env.sh"
[[ $ROS_ENV_OK -eq 1 ]] || exit 1
exec python "$SCRIPT_DIR/../ros_nodes/drive_player.py" "$@"
