#!/usr/bin/env bash
# 주행 후 위치 계산: data/<run>/raw/bag을 천천히 재생하며 slam_toolbox 위치 추정 → 사진마다 지도 위치
# → data/<run>/ (frames/, poses.csv, scans/)  — segnet_patrol.py·run_patrol.py·run_reference.py가 그대로 읽음.
#
# 사용법 (젯슨, conda activate test1001. 로봇 없이 가능, robot.sh·localize.sh는 꺼도 됨):
#   ./scripts/localize_offline.sh patrol_1 --map maps/classroom_box_7.yaml
#   ./scripts/localize_offline.sh patrol_1 --map maps/classroom_box_7.yaml --speed 0.3 --x 0 --y 0 --yaw 0
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/.." && pwd)"
if [[ $# -lt 1 || "$1" == -* ]]; then
    echo "사용법: ./scripts/localize_offline.sh <run 이름> --map maps/<지도>.yaml [--speed 0.5] [--x 0 --y 0 --yaw 0]"
    exit 1
fi
RUN="$1"; shift
MAP=""; SPEED=0.5; X=0.0; Y=0.0; YAW_DEG=0.0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --map) MAP="$2"; shift 2 ;;
        --speed) SPEED="$2"; shift 2 ;;
        --x) X="$2"; shift 2 ;;
        --y) Y="$2"; shift 2 ;;
        --yaw) YAW_DEG="$2"; shift 2 ;;
        *) echo "알 수 없는 옵션: $1"; exit 1 ;;
    esac
done
OUT="$REPO/data/$RUN"
[[ -d "$OUT/raw/bag" ]] || { echo "[offline] $OUT/raw/bag 이 없습니다 (record_raw.sh로 녹화)"; exit 1; }
[[ -n "$MAP" && -f "$MAP" ]] || { echo "[offline] --map 지도 yaml을 지정하세요"; exit 1; }
NOEXT="$(cd "$(dirname "$MAP")" && pwd)/$(basename "${MAP%.*}")"
[[ -f "$NOEXT.posegraph" ]] || { echo "[offline] $NOEXT.posegraph 가 없습니다 (SLAM 중 save_map.sh로 저장한 지도)"; exit 1; }
if [[ -f "$OUT/poses.csv" ]]; then
    echo "[offline] 이미 위치를 계산한 데이터셋이 있습니다: $OUT/poses.csv (지우고 다시 하려면 frames/ poses.csv scans/ meta.yaml 삭제)"
    exit 1
fi
read -r X Y YAW < <(python3 -c "import math; print(float('$X'), float('$Y'), math.radians(float('$YAW_DEG')))") || exit 1

# shellcheck source=ros_conda_env.sh
source "$SCRIPT_DIR/ros_conda_env.sh"
[[ $ROS_ENV_OK -eq 1 ]] || exit 1
export ROS_DOMAIN_ID=77      # 실제 로봇(7)과 섞이지 않게
echo "[offline] slam_toolbox 위치 추정 (sim time, domain 77): $NOEXT"
echo "[offline] 재생 중 실시간 확인: 다른 터미널에서  ROS_DOMAIN_ID=77 ./scripts/map_view.sh  → :8082"
ros2 launch "$REPO/launch/slam_localization.launch.py" map:="$NOEXT" x:="$X" y:="$Y" yaw:="$YAW" use_sim_time:=true \
    > "$OUT/raw/slam_offline.log" 2>&1 &
SLAM_PID=$!
stop_slam() { kill -INT $SLAM_PID 2>/dev/null; wait $SLAM_PID 2>/dev/null; }
trap stop_slam EXIT
python "$REPO/ros_nodes/offline_localize.py" --run "$OUT" --speed "$SPEED" --map "$MAP"
echo "[offline] slam_toolbox 로그: $OUT/raw/slam_offline.log"
