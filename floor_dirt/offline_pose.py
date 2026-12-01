"""사진 먼저, 위치는 나중에 (주행 중 위치 추정을 돌리지 않는 녹화). ROS와 무관한 부분.

주행 중 (scripts/record_raw.sh):
  data/<run>/raw/frames/000123.png   웹캠 사진 (직접 읽기)
  data/<run>/raw/images.csv          frame_id, stamp (grab 직후 ROS 시각 [s])
  data/<run>/raw/bag/                rosbag2: /scan, /odom, /tf (위치 추정에 필요한 원본)
주행 후 (scripts/localize_offline.sh):
  bag을 천천히 재생하며 slam_toolbox 위치 추정 → 사진 시각마다 지도 위치 → 이 모듈로 기존 형식의 데이터셋
  data/<run>/frames/, poses.csv, scans/ (FrameDataset 형식, segnet_patrol·run_patrol이 그대로 읽음)

배경 (docs/실험_기록.md 2026-12-01): 녹화(영상)와 위치 추정을 같이 돌리면 위치 추정이 회전을 놓쳤다.
주행 중에는 기록만 하고, 위치 계산은 나중에 원하는 속도로 따로 한다. 사진과 위치는 같은 주행이라 정확히 대응한다.
"""

import bisect
import csv
import glob
import os
import sqlite3
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from floor_dirt.dataset import Frame, FrameDatasetWriter

RAW = "raw"
IMAGES_CSV = "images.csv"


def raw_dir(run_dir):
    # type: (str) -> str
    return os.path.join(run_dir, RAW)


class ImageLogWriter:
    """주행 중 사진 저장 (위치 없이 시각만)."""

    def __init__(self, run_dir):
        self.dir = raw_dir(run_dir)
        os.makedirs(os.path.join(self.dir, "frames"), exist_ok=True)
        self._f = open(os.path.join(self.dir, IMAGES_CSV), "w", newline="", encoding="utf-8")
        self._w = csv.writer(self._f)
        self._w.writerow(["frame_id", "stamp"])
        self.n = 0

    def write(self, stamp, bgr):
        # type: (float, np.ndarray) -> int
        fid = self.n
        cv2.imwrite(os.path.join(self.dir, "frames", "{:06d}.png".format(fid)), bgr)
        self._w.writerow([fid, "{:.6f}".format(stamp)])
        self._f.flush()
        self.n += 1
        return fid

    def close(self):
        self._f.close()


def read_image_log(run_dir):
    # type: (str) -> List[Tuple[int, float]]
    with open(os.path.join(raw_dir(run_dir), IMAGES_CSV), "r", encoding="utf-8") as f:
        return [(int(r["frame_id"]), float(r["stamp"])) for r in csv.DictReader(f)]


class ScanIndex:
    """시각순 스캔 (stamp, 로봇 기준 점) 중 가장 가까운 것 찾기."""

    def __init__(self, scans):
        # type: (Sequence[Tuple[float, np.ndarray]]) -> None
        s = sorted(scans, key=lambda x: x[0])
        self.stamps = [t for t, _ in s]
        self.points = [p for _, p in s]

    def nearest(self, t, slop):
        # type: (float, float) -> Optional[np.ndarray]
        if not self.stamps:
            return None
        i = bisect.bisect_left(self.stamps, t)
        best = None
        for j in (i - 1, i):
            if 0 <= j < len(self.stamps):
                d = abs(self.stamps[j] - t)
                if d <= slop and (best is None or d < best[0]):
                    best = (d, j)
        return None if best is None else self.points[best[1]]


def assemble_dataset(run_dir, pose_at, scans, slop=0.05, meta=None):
    # type: (str, Callable[[float], Optional[Tuple[float, float, float]]], ScanIndex, float, Optional[dict]) -> Dict[str, int]
    """raw 사진 + 시각별 위치(pose_at(stamp) → (x, y, yaw) 또는 None) + 스캔 → run_dir에 FrameDataset.

    위치를 못 구한 사진은 버린다. frame_id는 0부터 다시 매긴다 (raw 번호는 meta에 남지 않음).
    """
    rows = read_image_log(run_dir)
    st = {"images": len(rows), "saved": 0, "no_pose": 0, "no_scan": 0}
    with FrameDatasetWriter(run_dir, dict(meta or {}, source="offline_localize", raw_images=len(rows))) as wr:
        for fid, t in rows:
            pose = pose_at(t)
            if pose is None:
                st["no_pose"] += 1
                continue
            img = cv2.imread(os.path.join(raw_dir(run_dir), "frames", "{:06d}.png".format(fid)), cv2.IMREAD_COLOR)
            if img is None:
                st["no_pose"] += 1
                continue
            scan = scans.nearest(t, slop)
            if scan is None:
                st["no_scan"] += 1
            wr.write(Frame(st["saved"], t, tuple(float(v) for v in pose), img, scan))
            st["saved"] += 1
    return st


def read_bag_sqlite(bag_dir, topics):
    # type: (str, Sequence[str]) -> Tuple[Dict[str, str], List[Tuple[int, str, bytes]]]
    """rosbag2(sqlite3 저장 형식)를 rosbag2_py 없이 읽는다 → ({토픽: 메시지 타입}, [(시각 ns, 토픽, CDR 바이트)] 시각순).

    Foxy rosbag2 기본 저장 형식은 <bag>/<이름>_0.db3 (SQLite): topics(id, name, type, ...), messages(topic_id, timestamp, data).
    메시지 바이트는 rclpy.serialization.deserialize_message로 푼다 (ROS 쪽에서).
    """
    files = sorted(glob.glob(os.path.join(bag_dir, "*.db3")))
    if not files:
        raise FileNotFoundError("bag 파일(*.db3)이 없습니다: {}".format(bag_dir))
    types = {}  # type: Dict[str, str]
    msgs = []   # type: List[Tuple[int, str, bytes]]
    for path in files:
        con = sqlite3.connect(path)
        try:
            ids = {}
            for tid, name, typ in con.execute("SELECT id, name, type FROM topics"):
                types[name] = typ
                if name in topics:
                    ids[tid] = name
            if ids:
                q = "SELECT topic_id, timestamp, data FROM messages WHERE topic_id IN ({}) ORDER BY timestamp".format(
                    ",".join("?" * len(ids)))
                for tid, ts, data in con.execute(q, list(ids)):
                    msgs.append((int(ts), ids[tid], bytes(data)))
        finally:
            con.close()
    msgs.sort(key=lambda m: m[0])
    return types, msgs


def render_localization_check(map_yaml, frames, every=10, px_per_m=200, margin_m=0.3):
    # type: (str, Sequence[Tuple[Tuple[float, float, float], Optional[np.ndarray]]], int, int, float) -> np.ndarray
    """위치 계산 확인 그림 (BGR): LiDAR 지도 위에 이동 경로(하늘색) + every장마다 그 자리의 스캔(색은 시간순 파랑→빨강).

    frames: [(지도 위치 (x, y, yaw), 로봇 기준 스캔 점 (N, 2) 또는 None)] 시간순.
    스캔이 지도의 벽(검정)에 겹치면 그 시점 위치가 맞은 것, 벽에서 돌아가거나 밀려 있으면 그 시점에 어긋난 것.
    """
    from floor_dirt.projection import GridMeta, robot_to_map
    from floor_dirt.viz import lidar_background
    res = 1.0 / px_per_m
    grid = GridMeta.from_lidar_map(map_yaml, res)
    bg = lidar_background(map_yaml, grid)
    img = cv2.cvtColor(bg, cv2.COLOR_GRAY2BGR)[::-1].copy()        # 위쪽 = +y
    H = img.shape[0]

    def px(xy):
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        u = (xy[:, 0] - grid.origin_x) / res
        v = H - 1 - (xy[:, 1] - grid.origin_y) / res
        return np.round(np.stack([u, v], axis=1)).astype(np.int32)

    if frames:
        path = px([p[:2] for p, _ in frames])
        cv2.polylines(img, [path.reshape(-1, 1, 2)], False, (230, 180, 60), 2, cv2.LINE_AA)
        picks = list(range(0, len(frames), max(1, every)))
        for k, i in enumerate(picks):
            pose, scan = frames[i]
            f = k / float(max(len(picks) - 1, 1))
            color = (int(255 * (1 - f)), 60, int(255 * f))
            if scan is not None and len(scan):
                for u, v in px(robot_to_map(pose, scan)):
                    if 0 <= u < img.shape[1] and 0 <= v < H:
                        img[v, u] = color
            c = tuple(px([pose[:2]])[0])
            tip = tuple(px([(pose[0] + 0.12 * np.cos(pose[2]), pose[1] + 0.12 * np.sin(pose[2]))])[0])
            cv2.arrowedLine(img, c, tip, color, 1, cv2.LINE_AA, tipLength=0.3)
        cv2.circle(img, tuple(path[0]), 5, (0, 170, 0), -1)
        cv2.circle(img, tuple(path[-1]), 5, (0, 0, 220), -1)
    # 출발·지나간 곳 주변만 잘라 크게 보이게
    if frames:
        pts = px([p[:2] for p, _ in frames])
        m = int(margin_m / res) + 40
        x0, y0 = max(int(pts[:, 0].min()) - m, 0), max(int(pts[:, 1].min()) - m, 0)
        x1, y1 = min(int(pts[:, 0].max()) + m, img.shape[1]), min(int(pts[:, 1].max()) + m, H)
        img = img[y0:y1, x0:x1].copy()
    cv2.putText(img, "path, scans every {} frames (blue=early, red=late), start green, end red".format(every),
                (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (40, 40, 40), 1, cv2.LINE_AA)
    return img
