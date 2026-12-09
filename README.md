# UOS_IR_2026: 청소 구역 탐지 로봇

서울시립대학교 인공지능학과 지능형로봇 기말 과제 프로젝트 (7조)

> 로봇이 강의실 바닥을 돌며 웹캠으로 **바닥 오염(종이 등)을 찾아 LiDAR 지도 위에 표시**합니다.
> 2D LiDAR가 못 보는 바닥 위 얇은 오염을 카메라로 보완하는 것이 목표입니다.

## 결과 요약 (2026-12-02 실기, 정답 색종이 6장씩)

| 회차 (지도 · 경로) | 방식 | 검출: 구역 중심이 정답 5 cm 안 | 검출: 빨간 칸이 종이에 걸침 | 오탐 구역 | 위치 오차 평균 |
| ---- | ---- | ---- | ---- | ---- | ---- |
| `M_4` (경로 `box_lanes_M_1`) | segNet 오염 − LiDAR 제외 | 5/6 | 6/6 | 15 / 20 | 3.1 cm |
| | **+ 기준 사진 비교 (최종)** | **5/6** | **6/6** | **2 / 7** (둘 다 종이 조각) | **3.0 cm** |
| `simple_desk` (경로 `simple_desk`) | segNet 오염 − LiDAR 제외 | 5/6 | 6/6 | 72 / 77 | 2.7 cm |
| | **+ 기준 사진 비교 (최종)** | **6/6** | **6/6** | **3 / 9** | **2.2 cm** |

- 기준 사진 비교로 오탐 구역이 `M_4` 15 → 2, `simple_desk` 72 → 3으로 줄었고, 검출은 줄지 않았습니다.
- `M_4`에서 놓친 1개(yellow_1)는 구역이 종이를 덮었지만, 같은 종이가 프레임마다 조금씩 다른 지도 위치에 올라가 구역이 앞쪽으로 번지면서 중심이 6.3 cm 벗어났습니다.
- `simple_desk`의 남은 오탐 3개는 모두 9 cm² 이하이고 카메라 화면 가장자리에서 생겼습니다 (왼쪽 끝은 왜곡 보정으로 생긴 검정 띠 때문에 기준 사진과 비교할 수 없어 '확인 불가'로 남음).
- 자세한 시도·실패·원인은 [docs/실험_기록.md](docs/실험_기록.md)에 날짜별로 있습니다.

## 파이프라인 (실제로 한 것)

```
[0] 준비 (1회)       카메라 내부 보정 + 바닥 투영 행렬(호모그래피)   → 확인 오차 평균 0.9 mm
[1] 지도 작성        녹화한 경로를 재생하며 LiDAR SLAM (slam_toolbox) → maps/M_4, maps/simple_desk
[2] 기준 주행        청소 직후 같은 경로 주행: 사진 + 찍은 순간의 지도 위치 + LiDAR 녹화
[3] 정찰 주행        오염을 놓고 같은 경로 주행, 같은 방식으로 녹화
[처리] 정찰 사진마다  segNet '바닥 아님' − LiDAR 물체 주변 − 판단 영역(ROI) 밖
                     → 기준 주행에서 같은 곳을 찍은 사진과 비교해 달라진 덩어리만 남김
                     → 지도 칸에 오염 확률 누적 → 오염 구역 (위치·크기·사진)
[결과]               결과 웹: 바닥 사진 모자이크 위에 고른 오염 구역 표시, 정답 비교 평가
```

재방문·청소 검증([4])은 실기로 진행하지 않았습니다.

## 하드웨어 · 소프트웨어

| 항목 | 사양 |
| ---- | ---- |
| 로봇 | TurtleBot3 Waffle Pi (OpenCR, 360° 2D LiDAR LDS-02, **LiDAR는 바퀴 축 중심 위에 장착**) |
| 컴퓨터 | ASUS PE1000N (NVIDIA Jetson Xavier NX 8GB) |
| 카메라 | Logitech C920 USB 웹캠 (바닥 촬영용, 자동 노출·초점 끄고 고정) |
| OS / JetPack | Ubuntu 20.04 (L4T r35.6) / JetPack 5.1.5 |
| ROS | ROS 2 Foxy (turtlebot3_node 2.1.1, slam_toolbox 2.4.1, ld08_driver) |
| Python | 3.8 (conda 환경 `test1001`) |
| 주요 라이브러리 | OpenCV 4.10 (CUDA), jetson-inference (segNet `fcn-resnet18-sun-640x512`) |

### 로봇 쪽에서 고친 문제

| 문제 | 원인 | 해결 |
| ---- | ---- | ---- |
| 실행할 때마다 회전(yaw)이 잡히기도 하고 멈추기도 함 | turtlebot3_node 2.1.1이 odom 자세 변수를 초기화하지 않음 (IMU 설정과 무관) | `robot_fix.py`가 바퀴 엔코더(`/joint_states`)로 `/odom`·TF를 직접 계산 |
| SLAM·위치 추정이 스캔 대부분을 버림 | LDS-02 스캔 점 개수가 235~245로 바뀌는데 slam_toolbox는 첫 스캔과 같은 개수만 받음 | `robot_fix.py`가 스캔을 240점으로 고정 |
| 회전 직후 위치가 9~17 cm 튐, 검출 위치가 진행 방향으로 밀림 | 공식 URDF는 LiDAR를 바퀴 축 뒤 6.4 cm에 두지만 실제로는 축 중심 위 | `robot.sh`가 `exclusion.lidar_origin` 값으로 URDF를 고쳐 사용 (`urdf_fix.py`) |

`./scripts/robot.sh`를 켜면 이 보정이 모두 함께 실행됩니다.

## 전체 실행 순서

젯슨에서 저장소 폴더로 이동해 실행합니다. **conda 끔** = 공식 TurtleBot3 실행(robot·slam·localize·teleop), **conda 켬** = `conda activate test1001` (나머지 전부). 아래 예시의 회차 이름은 `M_5`입니다.

**0. 준비:** 로봇 배터리 ON → OpenCR RESET (시작음 확인) → 로봇을 바닥의 출발 표시에 둠

**1. SLAM 지도**

| 터미널 | conda | 명령 |
| ---- | ---- | ---- |
| A | 끔 | `./scripts/robot.sh` (`LiDAR 위치: 바퀴 축 중심 기준 x +0.000, y +0.000 m` 줄 확인) |
| B | 끔 | `./scripts/slam.sh` |
| C | 켬 | `./scripts/map_view.sh` → 브라우저 `http://<젯슨IP>:8082` |
| D | 켬 | `./scripts/drive_play.sh box_lanes_M_1` (녹화해 둔 경로 재생) |

주행이 끝나면 B를 켠 채로 `./scripts/save_map.sh M_5` → 저장 후 B만 끔.

**2. 기준 촬영 (깨끗한 바닥)** — 로봇을 출발 표시에 다시 둠

| 터미널 | conda | 명령 |
| ---- | ---- | ---- |
| B | 끔 | `./scripts/localize.sh --map maps/M_5.yaml` |
| E | 켬 | `./scripts/record.sh M_5_ref --note "기준"` (끝나면 Ctrl+C) |
| D | 켬 | `./scripts/drive_play.sh box_lanes_M_1` |

**3. 정찰 (오염을 테이프로 고정해 놓은 뒤)** — 로봇을 출발 표시에 다시 둠

| 터미널 | conda | 명령 |
| ---- | ---- | ---- |
| E | 켬 | `./scripts/record.sh M_5_pat --note "정찰"` (끝나면 Ctrl+C) |
| D | 켬 | `./scripts/drive_play.sh box_lanes_M_1` |

**4. 정답 파일** `data/M_5_pat/M_5_truth.json` — 정찰 출발 자리의 바퀴 축 중심 기준 (x 앞, y 왼쪽, m), 오염 중심을 줄자로 잼

```json
{"match_radius": 0.05, "items": [{"name": "yellow_1", "x": 0.299, "y": -0.034}]}
```

**5. 검출 · 평가 · 결과 보기** (conda 켬, ROS를 source하지 않은 터미널)

```bash
python scripts/segnet_patrol.py --run data/M_5_pat --map maps/M_5.yaml --reference data/M_5_ref
python scripts/evaluate.py --results results/M_5_pat_segref --truth data/M_5_pat/M_5_truth.json --truth-origin start
python scripts/serve_results.py          # 브라우저 http://<젯슨IP>:8000 → M_5_pat_segref 선택
```

- `segnet_patrol.py` 결과 (`results/<정찰>_segref/`, `--reference`를 빼면 `<정찰>_seg/`):
  - `dirt_regions.json` 오염 구역, `regions/region_XX.jpg` 구역 사진 (예측 칸을 빨갛게 표시)
  - `floor_mosaic.png` 정찰 사진을 지도에 이어 붙인 바닥 사진 (결과 웹 바탕)
  - `stages/frame_XXXXXX.jpg` 단계 그림 6칸: 원본+ROI | LiDAR 제외 | segNet 바닥 아님 / 옮긴 기준 사진 | 기준과 차이 | 오염 (남김 노랑, 뺌 파랑, 확인 불가 주황)
- 결과 웹: 흰 바탕 지도 + 바닥 사진 위에 오른쪽 목록에서 고른 구역의 오염 칸만 빨갛게 표시. 전체·해제·정답에 맞은 것·오탐만 선택, 빨강 진하기, 정답 위치 표시, 구역 사진·평가 표
- `evaluate.py --truth-origin start`: 정답을 정찰 출발 자리 기준으로 잰 경우, 녹화 첫 프레임 위치로 지도 좌표로 바꿔 비교 (지도 원점 = SLAM 출발 자리)
- 모자이크 기능 전에 만든 결과에 바닥 사진만 추가: `python scripts/floor_mosaic.py --results results/<결과>`

## 준비 작업 (처음 한 번)

**LDS-02 드라이버 설치 (conda 끔):**

```bash
mkdir -p ~/ld08_ws/src && cd ~/ld08_ws/src
git clone -b ros2-devel https://github.com/ROBOTIS-GIT/ld08_driver.git
cd ~/ld08_ws && source /opt/ros/foxy/setup.bash && colcon build --symlink-install
```

**카메라 설정 고정 (conda 켬):**

```bash
python scripts/camera_settings.py --exposure 250 --focus 30          # 값 확인
python scripts/camera_settings.py --exposure 250 --focus 30 --save   # config/camera_settings.yaml에 저장
```

**카메라 보정 (conda 켬):** 체커보드 칸 크기를 자로 재서 `config/params.yaml`의 `calibration.square`에 넣은 뒤 진행

```bash
python scripts/make_checkerboard.py      # results/checkerboard_9x6_20mm.svg → A4 '실제 크기(100%)'로 인쇄
# 1) 내부 보정: 미리보기 http://<젯슨IP>:8080 을 보며 화면 구석까지 코너가 오게 20장
python scripts/capture_images.py --out data/calib_intrinsics --count 20 --pattern 9x6
python scripts/calibrate_intrinsics.py --images "data/calib_intrinsics/*.png"
# 2) 바닥 보정: 보드를 로봇 앞 바닥에 놓고 기준 코너(가장 가깝고 오른쪽)의 바퀴 축 중심 기준 좌표를 줄자로 잼
python scripts/capture_images.py --out data/calib_floor --manual --count 2
python scripts/calibrate_floor.py --image data/calib_floor/000.png --origin 0.29 -0.08
# 3) 검사: 보드를 옮겨 찍은 사진으로 오차 평균 1 cm 이하인지 확인
python scripts/check_floor_projection.py --board data/calib_floor/001.png --origin 0.32 -0.08
```

**주행 경로 녹화 (SLAM·기준·정찰을 같은 경로로 달리기 위해):** `robot.sh` + `teleop.sh`(conda 끔)로 운전하는 동안

```bash
./scripts/drive_record.sh box_lanes_M_1      # conda 켬, 끝나면 멈춘 뒤 Ctrl+C → routes/box_lanes_M_1.csv, .png 미리보기
```

재생(`drive_play.sh`)은 teleop을 끄고, 매번 같은 출발 자리·방향에서 시작합니다.

**실시간 확인 (선택):** `./scripts/monitor.sh` (conda 켬) → 브라우저 `http://<젯슨IP>:8080` (카메라 + ROI + LiDAR). 녹화(`record.sh`)는 웹캠을 직접 읽으므로 녹화 중에는 끕니다.

## 디렉터리 구조

```
UOS_IR_2026/
├── config/
│   ├── params.yaml            모든 처리 파라미터 (ROI, 격자, segNet 정찰, 기준 사진 비교, LiDAR 위치, 확률 누적)
│   ├── camera_intrinsics.yaml 카메라 내부 보정 (K, D)
│   ├── floor_homography.yaml  바닥 투영 행렬 H (왜곡 보정 픽셀 → 바퀴 축 중심 기준 바닥 좌표)
│   ├── camera_settings.yaml   웹캠 노출·초점·화이트밸런스 고정값
│   ├── slam_toolbox.yaml      SLAM·위치 추정 공통 설정
│   └── amcl.yaml              AMCL 설정 (초기 시험용)
├── docs/실험_기록.md          시도·결과·실패 원인 기록
├── floor_dirt/                처리 로직 (순수 Python, ROS 의존 없음)
│   ├── segnet_patrol.py       정찰 처리: segNet 바닥 아님 − LiDAR 제외 − ROI 밖 → (기준 비교) → 지도 칸 누적, 구역 사진
│   ├── ref_check.py           기준 사진 비교: 같은 곳 기준 사진 고르기, 바닥 평면으로 시점 맞추기, Lab 차이, 덩어리 거르기
│   ├── mosaic.py              바닥 사진 모자이크 (정찰 사진 ROI → 5 mm 지도 격자)
│   ├── dirt_map.py            오염 확률 지도 (칸별 log-odds 누적), 오염 구역 추출·저장
│   ├── projection.py          왜곡 보정, 픽셀 → 로봇 → 지도 좌표, 사진 → 지도 격자
│   ├── calibration.py         체커보드 검출, 내부 보정, 바닥 투영 행렬, 오차 검사
│   ├── masks.py               제외 마스크 (LiDAR 점 주변·그림자, segNet 바닥 찾기)
│   ├── offline.py             평가 (정답 짝짓기, 출발 자리 기준 정답 → 지도 좌표)
│   ├── web.py                 결과 웹 서버
│   ├── viz.py                 지도 그림, LiDAR 지도 배경
│   ├── wheel_odom.py          바퀴 엔코더 → odom (turtlebot3_node 2.1.1 yaw 멈춤 대체)
│   ├── scan_fix.py            LiDAR 스캔 점 개수 고정 (240점)
│   ├── urdf_fix.py            URDF의 LiDAR 위치를 실제 장착 위치로
│   ├── slam_params.py         slam_toolbox 설정 파일 만들기 (지도 작성·위치 추정)
│   ├── drive_log.py           주행 명령 녹화·재생 데이터
│   ├── recording.py, dataset.py  녹화 로직, 프레임 데이터셋 (사진 + 위치 + LiDAR)
│   ├── camera_settings.py     웹캠 v4l2 설정
│   ├── occupancy.py           LiDAR 지도 저장·뷰어 그림
│   ├── monitor.py, mjpeg_server.py, debug_stream.py  실시간 모니터 화면·브라우저 송출
│   ├── tegralog.py, timing.py 젯슨 자원 기록, 처리 시간 기록
│   ├── jetson.py              jetson-inference 불러오기 (conda에서 시스템 경로 보완)
│   ├── synthetic.py           합성 카메라·강의실 장면 (테스트용)
│   └── 실험 중 비교한 방식 (최종 미사용): floor_grid.py·compare.py·pipeline.py (기준 바닥 색 격자와 비교),
│       anomaly.py (사진 안에서 주변과 색이 다른 곳), seg_detect.py·inspect_stages.py (6단계 처리·확인 그림),
│       eval_align.py (정답 전체 어긋남 확인)
├── launch/
│   ├── robot_lds02.launch.py  bringup: LDS-02 드라이버 + 보정 노드 + 고친 URDF
│   ├── slam_mapping.launch.py, slam_localization.launch.py  slam_toolbox 지도 작성·위치 추정
│   └── localization.launch.py AMCL 위치 추정 (초기 시험용)
├── maps/M_4.*, simple_desk.*  최종 실험 지도 2개 (pgm/yaml + 위치 추정용 posegraph/data)
├── ros_nodes/
│   ├── robot_fix.py           bringup 보정: /joint_states → /odom + TF, /scan_raw → /scan(240점)
│   ├── dataset_recorder.py    녹화: 웹캠 사진 + 찍은 순간의 지도 위치(TF) + LiDAR → data/<run>/
│   ├── drive_recorder.py, drive_player.py  teleop 명령 녹화·재생 (routes/<이름>.csv)
│   ├── map_viewer.py          지도 뷰어 (지도 + 로봇 + LiDAR → 브라우저 :8082)
│   ├── map_saver.py           /map → maps/<이름>.pgm/yaml
│   └── camera_node.py         웹캠 → /image_raw (모니터용)
├── scripts/
│   ├── robot.sh, teleop.sh    bringup(+보정), 키보드 주행
│   ├── slam.sh, save_map.sh, localize.sh, map_view.sh  지도 작성·저장, 위치 추정, 지도 뷰어
│   ├── drive_record.sh, drive_play.sh  주행 경로 녹화·재생
│   ├── record.sh              기준·정찰 녹화
│   ├── segnet_patrol.py       검출 (기준 사진 비교, 모자이크 포함)
│   ├── evaluate.py            정답 비교 평가
│   ├── serve_results.py       결과 웹 (:8000)
│   ├── floor_mosaic.py        기존 결과에 바닥 사진 모자이크 추가
│   ├── camera_settings.py, make_checkerboard.py, capture_images.py,
│   │   calibrate_intrinsics.py, calibrate_floor.py, check_floor_projection.py  카메라 설정·보정
│   ├── monitor.sh, live_monitor.py, camera.sh, ros_conda_env.sh  실시간 모니터, 환경 설정
│   └── 실험 중 비교한 방식 (최종 미사용): run_reference.py, run_patrol.py, inspect_frames.py, make_synthetic_run.py
├── tests/                     단위 테스트 (합성 이미지·격자, WSL·젯슨 공통)
├── pytest.ini, requirements-dev.txt (WSL 전용)
├── routes/                   최종 실험 주행 경로 box_lanes_M_1, simple_desk (csv + 미리보기 png, drive_record.sh가 만듦)
└── data/, results/            녹화·결과 (git 제외)
```

`set_pose.sh`, `nav.sh`, `revisit.sh`, `plan_revisit.py`, `run_revisit.py`, `revisit_node.py`, `revisit.py`는 재방문([4])용으로 만들었지만 실기로 진행하지 않았습니다.

## 테스트

```bash
# 젯슨 (ROS를 source하지 않은 터미널)
conda activate test1001
python -m pytest -q

# 개발 PC (WSL)
uv venv -p 3.8 .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

## 진행 상황

| 단계 | 내용 | 상태 |
| ---- | ---- | ---- |
| [0] | 카메라 내부 보정, 바닥 투영 | ✅ 재투영 RMS 0.36 px, 바닥 투영 확인 오차 평균 0.9 mm / 최대 2.2 mm |
| 로봇 | bringup, odom·스캔·LiDAR 위치 보정, 경로 녹화·재생 | ✅ 실행마다 회전 정상, 회전 직후 위치 튐 해결 |
| [1] | SLAM 지도, slam_toolbox 위치 추정 | ✅ `M_4`, `simple_desk` |
| [2] [3] | 기준·정찰 녹화 (초당 3장: 사진 + 찍은 순간의 지도 위치 + LiDAR) | ✅ `M_4` 기준 391장·정찰 386장, `simple_desk` 기준 629장·정찰 616장 |
| 처리 | segNet 검출, 기준 사진 비교, 확률 누적, 평가, 결과 웹 | ✅ 위 결과 요약 |
| [4] | 재방문·청소 검증 | ❌ 실기 미진행 |

**남은 문제:**
- 같은 오염이 프레임마다 다른 지도 위치에 올라가 구역이 번짐 (사진별 위치 추정 오차 또는 카메라 시각 지연으로 추정, 지연은 미측정).
- 카메라 화면 가장자리(특히 왜곡 보정 검정 띠 옆)의 작은 오탐은 기준 사진과 비교할 수 없어 남음.
- 바퀴 간격은 공식값 0.287 m 그대로 (보정 미완).

## References

- Bormann et al., 2013 — 청소 로봇의 오염 탐지 (문제 설정, 평가 방법)
- Lee et al., 2016, *Sensors* — 단안 카메라 바닥 투영
- Pathmakumar et al., 2021 — 청소 검증
- Thrun et al., *Probabilistic Robotics*, 9장 — 점유 격자 지도
- [ROBOTIS-GIT/turtlebot3](https://github.com/ROBOTIS-GIT/turtlebot3), [dusty-nv/jetson-inference](https://github.com/dusty-nv/jetson-inference)
