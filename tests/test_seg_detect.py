"""segNet '바닥 아님'으로 오염 찾기 (detect.method: segnet). WSL에는 segNet이 없어 색 기반 대역을 쓴다."""

import math

import cv2
import numpy as np
import pytest

from floor_dirt.config import load_params
from floor_dirt.dataset import Frame
from floor_dirt.inspect_stages import inspect_frame
from floor_dirt.masks import ImageExcluder
from floor_dirt.pipeline import Patroller
from floor_dirt.projection import GridMeta, WarpResult, map_to_robot
from floor_dirt.seg_detect import segnet_window
from floor_dirt.synthetic import (
    ColorBlobDetector, add_sensor_noise, classroom_scene, item_outline, noisy, render, wide_camera,
)

GRID = GridMeta(0.01, -0.5, 0.0, 400, 300)
CFG = {"segnet_max_frac": 0.5, "open_cells": 2}


class FakeSegNet:
    """실기 segNet처럼 색이 진한 것·어두운 것을 '바닥 아님'으로 본다 (합성 베이지 바닥은 바닥)."""

    def floor_mask(self, bgr):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        return ~((hsv[..., 1] > 60) | (hsv[..., 2] < 140))


def _window(n):
    return WarpResult(np.zeros((n, n, 3), np.uint8), np.ones((n, n), bool), 0, 0, np.eye(3))


def test_notfloor_becomes_hit_and_thin_lines_removed():
    nf = np.zeros((40, 40), bool)
    nf[10:16, 10:16] = True        # 6x6 cm 종이
    nf[30, :] = True               # 1칸 선 (segNet 경계 잡음)
    r = segnet_window(_window(40), nf, CFG)
    assert r.hit[10:16, 10:16].all() and r.hit.sum() == 36
    assert r.observed.all()


def test_frame_skipped_when_segnet_sees_no_floor():
    nf = np.ones((40, 40), bool)
    nf[:5] = False                 # ROI 대부분이 '바닥 아님' → segNet 실패로 보고 판단 안 함
    r = segnet_window(_window(40), nf, CFG)
    assert not r.observed.any() and not r.hit.any()


def test_excluded_cells_not_hit():
    nf = np.zeros((40, 40), bool)
    nf[10:16, 10:16] = True
    keep = np.ones((40, 40), bool)
    keep[8:18, 8:18] = False       # LiDAR가 물체로 본 곳
    r = segnet_window(_window(40), nf, CFG, mask=keep)
    assert not r.hit.any() and not r.observed[10:16, 10:16].any()


def _params():
    p = load_params()
    p["exclusion"] = dict(p["exclusion"], use_segnet=False, use_detectnet=False)
    p["detect"] = dict(p["detect"], method="segnet", **CFG)
    return p


def test_patroller_requires_segnet():
    with pytest.raises(ValueError):
        Patroller(_params(), None, np.eye(3), grid=GRID)


def test_patrol_finds_dirt_with_pose_bias():
    """위치가 x +3 cm, y −2 cm, 1° 어긋나도 오염 3개만 구역 (가방 = LiDAR, 신발 = detectNet으로 제외)."""
    p = _params()
    scene = classroom_scene(seed=0, n_old_stains=0)
    cam = wide_camera()
    exc = ImageExcluder(p["exclusion"], segnet=FakeSegNet(), detectnet=ColorBlobDetector(margin_px=10))
    pt = Patroller(p, None, cam.floor_homography(), grid=GRID, excluder=exc)
    rng = np.random.RandomState(5)
    outline = item_outline(scene.bag)
    for i, tp in enumerate(scene.poses):
        b = (tp[0] + 0.03, tp[1] - 0.02, tp[2] + math.radians(1.0))
        img = add_sensor_noise(render(cam, scene.dirty, tp), rng)
        pt.process(Frame(i, i * 0.2, noisy(b, rng, 0.01, 0.5), img, map_to_robot(tp, outline).astype(np.float32)))
    regions, _ = pt.regions()
    assert len(regions) == 3, [r.center for r in regions]
    for it in scene.dirt:
        assert min(math.hypot(r.center[0] - it.x, r.center[1] - it.y) for r in regions) <= 0.06, it.name


def test_inspect_panel_for_segnet_method():
    p = _params()
    scene = classroom_scene(seed=0, n_old_stains=0)
    it = scene.dirt[0]
    pose = (it.x - 0.30, it.y, 0.0)
    cam = wide_camera()
    f = Frame(0, 0.0, pose, render(cam, scene.dirty, pose), None)
    exc = ImageExcluder(p["exclusion"], segnet=FakeSegNet())
    img, st = inspect_frame(f, p, cam.floor_homography(), GRID, exc)
    assert st["hit_cells"] > 0 and st["image_excluded_pct"] == 0.0      # segNet '바닥 아님'은 제외가 아니라 후보
