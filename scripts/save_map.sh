#!/usr/bin/env bash
# SLAM으로 그린 지도 저장 → maps/<이름>.pgm, .yaml (지도 그림) + .posegraph, .data (위치 추정용). 기존 파일은 백업
#
# 사용법 (젯슨, conda activate test1001, slam.sh가 켜져 있는 동안):
#   ./scripts/save_map.sh
#   ./scripts/save_map.sh classroom_v2

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/.." && pwd)"
# shellcheck source=ros_conda_env.sh
source "$SCRIPT_DIR/ros_conda_env.sh"
[[ $ROS_ENV_OK -eq 1 ]] || exit 1
NAME="${1:-classroom}"
OUT="$REPO/maps/$NAME"
python "$REPO/ros_nodes/map_saver.py" --out "$OUT" || exit 1

# 위치 추정(localize.sh, slam_toolbox localization 모드)용 지도: <이름>.posegraph + <이름>.data
if ros2 service list 2>/dev/null | grep -q "^/slam_toolbox/serialize_map$"; then
    STAMP="$(date +%Y%m%d_%H%M%S)"
    for ext in posegraph data; do
        [[ -f "$OUT.$ext" ]] && mv "$OUT.$ext" "${OUT}_backup_${STAMP}.$ext"
    done
    ros2 service call /slam_toolbox/serialize_map slam_toolbox/srv/SerializePoseGraph "{filename: '$OUT'}" >/dev/null
    if [[ -f "$OUT.posegraph" && -f "$OUT.data" ]]; then
        echo "저장: $OUT.posegraph , $OUT.data (위치 추정용)"
    else
        echo "경고: posegraph 저장 실패. 위치 추정은 AMCL로만 가능합니다 (./scripts/localize.sh --amcl)"
    fi
else
    echo "경고: /slam_toolbox/serialize_map 서비스가 없습니다 (slam.sh가 켜져 있나요?). posegraph를 저장하지 못했습니다"
fi
