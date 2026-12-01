#!/usr/bin/env bash
# 주행 기록 (위치 추정 없이): 사진 + rosbag(/scan, /odom, /tf) → data/<run>/raw/. 끝나면 Ctrl+C.
# 위치는 주행 후 ./scripts/localize_offline.sh 로 계산해 사진에 붙인다.
#
# 사용법 (젯슨, conda activate test1001, robot.sh만 켜 두고 — localize.sh·camera.sh·monitor.sh는 끔):
#   ./scripts/record_raw.sh patrol_1                  초당 3장
#   ./scripts/record_raw.sh patrol_1 --rate 5
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/.." && pwd)"
if [[ $# -lt 1 || "$1" == -* ]]; then
    echo "사용법: ./scripts/record_raw.sh <run 이름> [--rate 3]"
    exit 1
fi
RUN="$1"; shift
OUT="$REPO/data/$RUN"
if [[ -e "$OUT/raw" ]]; then
    echo "[record_raw] 이미 있습니다: $OUT/raw (다른 이름을 쓰세요)"
    exit 1
fi
# shellcheck source=ros_conda_env.sh
source "$SCRIPT_DIR/ros_conda_env.sh"
[[ $ROS_ENV_OK -eq 1 ]] || exit 1
mkdir -p "$OUT/raw"

ros2 bag record -o "$OUT/raw/bag" /scan /odom /tf /tf_static > "$OUT/raw/bag_record.log" 2>&1 &
BAG_PID=$!
sleep 1
if ! kill -0 $BAG_PID 2>/dev/null; then
    echo "[record_raw] rosbag 기록을 시작하지 못했습니다:"; cat "$OUT/raw/bag_record.log"; exit 1
fi
echo "[record_raw] rosbag 기록 중 (/scan /odom /tf) → $OUT/raw/bag"
stop_bag() { kill -INT $BAG_PID 2>/dev/null; wait $BAG_PID 2>/dev/null; echo "[record_raw] rosbag 종료"; }
trap stop_bag EXIT
python "$REPO/ros_nodes/image_recorder.py" --out "$OUT" "$@"
