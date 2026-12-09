"""바닥 사진 모자이크 (floor_dirt/mosaic.py)."""

import json
import os

import cv2
import numpy as np

from floor_dirt.config import load_params
from floor_dirt.dataset import Frame
from floor_dirt.mosaic import MOSAIC_NAME, build_mosaic, fine_grid
from floor_dirt.projection import GridMeta
from floor_dirt.synthetic import classroom_scene, render, wide_camera

GRID = GridMeta(0.01, -0.5, 0.0, 400, 300)


def _px(m, x, y):
    """지도 좌표 → 모자이크 그림 (row, col) (위쪽 = +y)."""
    g = m.grid
    c = int((x - g.origin_x) / g.resolution)
    r = int((y - g.origin_y) / g.resolution)
    return g.height - 1 - r, c


def test_fine_grid_covers_same_area():
    f = fine_grid(GRID, 0.005)
    assert f.resolution == 0.005 and (f.width, f.height) == (800, 600)
    assert f.width * f.resolution == GRID.width * GRID.resolution


def test_mosaic_places_paper_on_map(tmp_path):
    scene = classroom_scene(seed=0, n_old_stains=0)
    cam = wide_camera()
    frames = [Frame(i, 0.0, p, render(cam, scene.dirty, p), None) for i, p in enumerate(scene.poses[::3])]
    m = build_mosaic(frames, cam.floor_homography(), GRID, load_params()["roi"], results_dir=str(tmp_path))
    img = cv2.imread(str(tmp_path / MOSAIC_NAME), cv2.IMREAD_UNCHANGED)
    assert img.shape == (600, 800, 4)
    red = [it for it in scene.dirt if it.name == "red_paper"][0]
    r, c = _px(m, red.x, red.y)
    b, g, rr, a = (int(v) for v in img[r, c])
    assert a == 255 and rr > 150 and b < 100 and g < 100               # 빨간 종이가 지도의 그 자리에
    r, c = _px(m, red.x + 0.10, red.y)
    assert img[r, c, 3] == 255 and abs(int(img[r, c, 2]) - int(img[r, c, 0])) < 40   # 옆은 베이지 바닥
    r, c = _px(m, 3.3, 2.8)
    assert img[r, c, 3] == 0                                         # 안 지나간 곳은 투명
    assert 0.02 < (img[..., 3] > 0).mean() < 0.6


def test_web_reports_mosaic(tmp_path):
    from floor_dirt.web import run_summary
    d = tmp_path / "run_m"
    d.mkdir()
    (d / "dirt_regions.json").write_text(json.dumps({"n_regions": 0, "regions": []}))
    assert run_summary(str(tmp_path), "run_m")["mosaic_mtime"] is None
    cv2.imwrite(str(d / MOSAIC_NAME), np.zeros((4, 4, 4), np.uint8))
    assert run_summary(str(tmp_path), "run_m")["mosaic_mtime"] is not None
