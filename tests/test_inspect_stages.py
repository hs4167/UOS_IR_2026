"""단계 확인 그림 (scripts/inspect_frames.py)."""

import math
import os
import subprocess
import sys

import numpy as np

from floor_dirt.config import REPO_ROOT, load_params
from floor_dirt.dataset import Frame
from floor_dirt.inspect_stages import PANEL_H, PANEL_W, inspect_frame
from floor_dirt.masks import ImageExcluder
from floor_dirt.projection import GridMeta, map_to_robot
from floor_dirt.synthetic import ColorBlobDetector, classroom_scene, item_outline, render, wide_camera

GRID = GridMeta(0.01, -0.5, 0.0, 400, 300)


def _params():
    p = load_params()
    p["exclusion"] = dict(p["exclusion"], use_segnet=False, use_detectnet=False)
    p["detect"] = dict(p["detect"], method="anomaly")
    return p


def _frame_looking_at(scene, item, i=0):
    """item이 ROI 가운데에 오도록 선 자세의 합성 프레임 (LiDAR 점 = 가방 둘레)."""
    pose = (item.x - 0.30, item.y, 0.0)
    cam = wide_camera()
    scan = map_to_robot(pose, item_outline(scene.bag)).astype(np.float32)
    return Frame(i, 0.0, pose, render(cam, scene.dirty, pose), scan), cam


def test_panels_and_stats_for_paper():
    scene = classroom_scene(seed=0, n_old_stains=0)
    f, cam = _frame_looking_at(scene, scene.dirt[0])
    p = _params()
    img, st = inspect_frame(f, p, cam.floor_homography(), GRID, ImageExcluder(p["exclusion"]))
    assert img.shape == (2 * PANEL_H, 3 * PANEL_W, 3)
    assert st["roi_cells"] > 0 and st["hit_cells"] > 0 and st["image_excluded_pct"] == 0.0
    assert st["used_pct"] + st["lidar_excluded_pct"] <= 100.0


def test_lidar_and_detectnet_exclusion_reported():
    scene = classroom_scene(seed=0, n_old_stains=0)
    p = _params()
    f, cam = _frame_looking_at(scene, scene.bag)                     # 가방이 ROI 안 → LiDAR 제외
    img, st = inspect_frame(f, p, cam.floor_homography(), GRID, ImageExcluder(p["exclusion"]))
    assert st["lidar_excluded_pct"] > 10.0
    f, cam = _frame_looking_at(scene, scene.shoes)                   # 신발 → detectNet 대역이 person으로
    exc = ImageExcluder(p["exclusion"], detectnet=ColorBlobDetector(margin_px=10))
    img, st = inspect_frame(f, p, cam.floor_homography(), GRID, exc)
    assert "person" in st["detections"] and st["image_excluded_pct"] > 0.0


def test_script_writes_panels_and_index(tmp_path):
    data = str(tmp_path / "data")
    subprocess.run([sys.executable, "scripts/make_synthetic_run.py", "--out", data], cwd=REPO_ROOT, check=True,
                   capture_output=True)
    out = str(tmp_path / "inspect")
    r = subprocess.run([sys.executable, "scripts/inspect_frames.py", "--run", os.path.join(data, "synthetic_patrol"),
                        "--map", os.path.join(data, "synthetic_map", "classroom.yaml"),
                        "--calib-dir", os.path.join(data, "synthetic_calib"), "--no-dnn", "--frames", "0", "40", "--method", "anomaly",
                        "--out", out], cwd=REPO_ROOT, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    files = sorted(os.listdir(out))
    assert "frame_000000.jpg" in files and "frame_000040.jpg" in files
    assert "index.html" in files and "stats.csv" in files
    assert "frame_000040.jpg" in open(os.path.join(out, "index.html"), encoding="utf-8").read()
