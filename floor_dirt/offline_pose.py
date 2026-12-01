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
