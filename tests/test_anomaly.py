"""정찰 사진 한 장 안에서 주변과 다른 곳 찾기 (detect.method: anomaly)."""

import math

import numpy as np
import pytest

from floor_dirt.anomaly import detect_window
from floor_dirt.config import load_params
from floor_dirt.dataset import Frame
from floor_dirt.masks import ImageExcluder
from floor_dirt.pipeline import Patroller
from floor_dirt.projection import GridMeta, WarpResult, map_to_robot
from floor_dirt.synthetic import (
    ColorBlobDetector, add_sensor_noise, classroom_scene, item_outline, noisy, render, wide_camera,
)

CFG = {"background_kernel": 21, "k": 4.0, "min_thr": 12.0, "open_cells": 2}
GRID = GridMeta(0.01, -0.5, 0.0, 400, 300)
BIAS = (0.03, -0.02, 1.0)     # 위치 추정의 일정한 어긋남 (x [m], y [m], yaw [deg])


def _window(img):
    h, w = img.shape[:2]
    return WarpResult(img, np.ones((h, w), bool), 0, 0, np.eye(3))


def _floor(rng, h=40, w=60):
    base = np.array([168, 178, 188], np.float32)
    img = base + rng.uniform(-3, 3, (h, w, 1))
    img[::30, :] = (150, 156, 162)          # 이음새 (1칸 폭)
    img[:, ::30] = (150, 156, 162)
    return img


def test_finds_paper_ignores_seams_and_noise():
    rng = np.random.RandomState(0)
    img = _floor(rng)
    img[12:18, 20:26] = (50, 50, 215)       # 6x6 cm 빨간 종이
    r = detect_window(_window(np.clip(img, 0, 255).astype(np.uint8)), CFG)
    assert r.hit[12:18, 20:26].mean() > 0.8
    others = r.hit.copy()
    others[10:20, 18:28] = False
    assert others.sum() == 0                # 이음새·무늬는 안 잡힘


def test_brightness_change_does_not_trigger():
    rng = np.random.RandomState(1)
    img = _floor(rng) * 1.15                 # 조명 15% 밝아짐 (창 전체)
    r = detect_window(_window(np.clip(img, 0, 255).astype(np.uint8)), CFG)
    assert r.hit.sum() == 0


def test_masked_cells_are_not_observed():
    rng = np.random.RandomState(2)
    img = _floor(rng)
    img[12:18, 20:26] = (50, 50, 215)
    keep = np.ones(img.shape[:2], bool)
    keep[10:20, 18:28] = False               # 제외 마스크 (LiDAR·segNet 등)
    r = detect_window(_window(np.clip(img, 0, 255).astype(np.uint8)), CFG, mask=keep)
    assert not r.observed[12:18, 20:26].any() and r.hit.sum() == 0


def test_too_few_cells():
    r = detect_window(WarpResult(np.zeros((5, 5, 3), np.uint8), np.ones((5, 5), bool), 0, 0, np.eye(3)), CFG)
    assert not r.observed.any()


@pytest.fixture(scope="module")
def patrol_with_pose_error():
    """정찰 위치가 일정하게 어긋난 경우 (x +3 cm, y −2 cm, 1° + 프레임마다 ±1 cm, ±0.5°).

    기준과 비교하면 몇 cm 어긋남만으로 이음새가 오염으로 잡히지만, 사진 안에서 찾으면 판단은 영향이 없고
    구역 위치만 어긋난 만큼 밀린다."""
    p = load_params()
    p["exclusion"] = dict(p["exclusion"], use_segnet=False, use_detectnet=False)
    p["detect"] = dict(CFG, method="anomaly")
    scene = classroom_scene(seed=0, n_old_stains=0)
    rng = np.random.RandomState(3)
    cam = wide_camera()
    pt = Patroller(p, None, cam.floor_homography(), grid=GRID,
                   excluder=ImageExcluder(p["exclusion"], detectnet=ColorBlobDetector(margin_px=10)))
    outline = item_outline(scene.bag)
    for i, true_pose in enumerate(scene.poses):
        img = add_sensor_noise(render(cam, scene.dirty, true_pose), rng)
        scan = map_to_robot(true_pose, outline).astype(np.float32)
        biased = (true_pose[0] + BIAS[0], true_pose[1] + BIAS[1], true_pose[2] + math.radians(BIAS[2]))
        pt.process(Frame(i, i * 0.2, noisy(biased, rng, 0.01, 0.5), img, scan))
    regions, _ = pt.regions()
    return scene, regions


def test_patrol_finds_dirt_despite_pose_error(patrol_with_pose_error):
    scene, regions = patrol_with_pose_error
    assert len(regions) == len(scene.dirt), [r.center for r in regions]   # 이음새·가방(LiDAR)·신발(detectNet)은 구역 아님
    for it in scene.dirt:
        d = min(math.hypot(r.center[0] - it.x, r.center[1] - it.y) for r in regions)
        assert d <= 0.06, (it.name, d)      # 어긋남(약 3.6 cm + 회전) 만큼만 밀림


def test_patroller_needs_grid_or_reference():
    p = load_params()
    p["detect"] = dict(CFG, method="anomaly")
    with pytest.raises(ValueError):
        Patroller(p, None, np.eye(3))
    p["detect"]["method"] = "reference"
    with pytest.raises(ValueError):
        Patroller(p, None, np.eye(3), grid=GRID)
