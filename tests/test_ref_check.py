"""기준 사진으로 segNet 오탐 거르기 (floor_dirt/ref_check.py)."""

import math

import numpy as np
import pytest

from floor_dirt.config import load_params
from floor_dirt.dataset import Frame
from floor_dirt.projection import GridMeta, map_to_robot, robot_to_pixel
from floor_dirt.ref_check import RefChecker, patrol_to_ref_homography
from floor_dirt.segnet_patrol import detect_frame, pixel_floor, run_frames, stage_image
from floor_dirt.synthetic import (FloorTexture, Item, _paint, add_sensor_noise, classroom_scene, item_outline, noisy,
                                  render, wide_camera)

from tests.test_segnet_patrol import FakeSegNet

GRID = GridMeta(0.01, -0.5, 0.0, 400, 300)
OLD = Item("old_dark_stain", 0.80, 1.45, 0.05, 0.05, (60, 62, 70))   # 기준 때도 있던 얼룩 (segNet은 '바닥 아님')


def _params():
    p = load_params()
    p["segnet_patrol"] = {"use_roi": True, "max_dist": 0.8, "open_px": 5, "stride": 2}
    return p


def _scene():
    """정찰·기준 바닥 둘 다에 어두운 옛 얼룩을 칠한 장면."""
    sc = classroom_scene(seed=0, n_old_stains=0)
    tex = []
    for t, gain in ((sc.clean, 1.0), (sc.dirty, 1.10)):
        img = t.image.astype(np.float32)
        _paint(img, t.resolution, OLD._replace(color=tuple(c * gain for c in OLD.color)), (t.origin_x, t.origin_y))
        tex.append(FloorTexture(np.clip(img, 0, 255).astype(np.uint8), t.origin_x, t.origin_y, t.resolution))
    return sc._replace(clean=tex[0], dirty=tex[1])


def test_same_pose_is_identity_and_floor_points_agree():
    H = wide_camera().floor_homography()
    pose = (1.0, 1.5, 0.3)
    M = patrol_to_ref_homography(H, pose, pose)
    assert np.allclose(M / M[2, 2], np.eye(3), atol=1e-9)
    # 바닥 점 하나: 정찰 사진 픽셀을 M으로 옮기면 기준 사진에서 같은 점이 보이는 픽셀
    pat, ref = (1.0, 1.5, 0.3), (1.05, 1.47, 0.25)
    p_map = np.array([[1.30, 1.60]])
    uv_pat = robot_to_pixel(H, map_to_robot(pat, p_map))[0]
    uv_ref = robot_to_pixel(H, map_to_robot(ref, p_map))[0]
    q = patrol_to_ref_homography(H, pat, ref) @ np.array([uv_pat[0], uv_pat[1], 1.0])
    assert np.allclose(q[:2] / q[2], uv_ref, atol=1e-6)


def test_nearest_uses_view_point_and_heading():
    H = wide_camera().floor_homography()
    poses = [(0.0, 0.0, 0.0), (0.10, 0.0, 0.0), (0.0, 0.0, math.pi), (0.0, 0.30, 0.0), (0.05, 0.02, math.radians(10))]
    rc = RefChecker(poses, [10, 11, 12, 13, 14], lambda i: None, H, {"k": 3, "max_dist": 0.15, "max_yaw_deg": 20})
    got = rc.nearest((0.0, 0.0, 0.0))
    assert got[0] == 0 and set(got) == {0, 1, 4}           # 반대 방향(2)·옆 30 cm(3)은 다른 곳을 봄
    assert rc.nearest((5.0, 5.0, 0.0)) == []


def _frames(scene, cam, tex, bias, seed, objs=True):
    rng = np.random.RandomState(seed)
    o = np.vstack([item_outline(scene.bag), item_outline(scene.shoes)])
    out = []
    for i, tp in enumerate(scene.poses):
        b = (tp[0] + bias[0], tp[1] + bias[1], tp[2] + math.radians(bias[2]))
        out.append(Frame(i, i * 0.2, noisy(b, rng, 0.005, 0.3), add_sensor_noise(render(cam, tex, tp), rng),
                         map_to_robot(tp, o).astype(np.float32) if objs else None))
    return out


@pytest.fixture(scope="module")
def runs():
    scene = _scene()
    cam = wide_camera()
    H = cam.floor_homography()
    ref = _frames(scene, cam, scene.clean, (0.02, -0.01, 0.5), seed=1, objs=False)     # 기준: 깨끗한 바닥 + 옛 얼룩
    pat = _frames(scene, cam, scene.dirty, (0.03, -0.02, 1.0), seed=2)                  # 정찰: 위치 오차 1~2 cm 더 다름
    return scene, cam, H, ref, pat


def test_old_stain_is_found_without_reference(runs):
    scene, cam, H, ref, pat = runs
    dm, _ = run_frames(pat, FakeSegNet(), H, GRID, _params())
    regions, _ = dm.extract_regions()
    assert len(regions) == 4
    assert min(math.hypot(r.center[0] - OLD.x, r.center[1] - OLD.y) for r in regions) <= 0.06


def test_reference_removes_old_stain_and_keeps_dirt(runs):
    scene, cam, H, ref, pat = runs
    rc = RefChecker([f.pose for f in ref], [f.frame_id for f in ref], lambda i: ref[i].image, H)
    dm, _ = run_frames(pat, FakeSegNet(), H, GRID, _params(), ref_checker=rc)
    regions, _ = dm.extract_regions()
    assert len(regions) == 3, [r.center for r in regions]
    for it in scene.dirt:
        assert min(math.hypot(r.center[0] - it.x, r.center[1] - it.y) for r in regions) <= 0.06, it.name
    assert min(math.hypot(r.center[0] - OLD.x, r.center[1] - OLD.y) for r in regions) > 0.10
    assert rc.stats["removed"] > 0 and rc.stats["kept"] > 0


def test_single_frame_result_and_stage_image(runs):
    scene, cam, H, ref, pat = runs
    rc = RefChecker([f.pose for f in ref], [f.frame_id for f in ref], lambda i: ref[i].image, H)
    pf = pixel_floor(H, (cam.height, cam.width), 0.8, _params()["roi"])
    # 옛 얼룩과 빨간 종이가 함께 보이는 정찰 사진
    i = min(range(len(pat)), key=lambda k: abs(pat[k].pose[0] + 0.32 - OLD.x) + abs(pat[k].pose[1] - OLD.y))
    f = pat[i]
    fr = detect_frame(~FakeSegNet().floor_mask(f.image), pf, f.scan, dict(_params()["segnet_patrol"], lidar_radius=0.05))
    assert fr.dirt.any()
    r = rc.check(f.image, fr, f.pose)
    assert r.refs and r.ref_view is not None
    assert r.removed.any() and not (r.kept & r.removed).any()
    assert ((r.kept | r.removed) == fr.dirt).all()          # 모든 오염 픽셀이 남김 또는 뺌 중 하나
    st = stage_image(f.image, fr._replace(dirt=r.kept, ref=r), f.scan, H, "t")
    assert st.shape == (2 * cam.height, 3 * cam.width, 3)


def test_no_reference_nearby_keeps_everything(runs):
    scene, cam, H, ref, pat = runs
    far = [(p[0] + 10.0, p[1], p[2]) for p in (f.pose for f in ref)]
    rc = RefChecker(far, [f.frame_id for f in ref], lambda i: ref[i].image, H)
    f = pat[len(pat) // 3]
    pf = pixel_floor(H, (cam.height, cam.width), 0.8, _params()["roi"])
    fr = detect_frame(~FakeSegNet().floor_mask(f.image), pf, f.scan, dict(_params()["segnet_patrol"], lidar_radius=0.05))
    r = rc.check(f.image, fr, f.pose)
    assert r.refs == [] and (r.kept == fr.dirt).all() and not r.removed.any()
    assert r.unverified.sum() == fr.dirt.sum()
    drop = RefChecker(far, [f.frame_id for f in ref], lambda i: ref[i].image, H, {"unverified": "drop"})
    assert not drop.check(f.image, fr, f.pose).kept.any()


def test_black_undistortion_border_is_not_a_difference(runs):
    """왜곡 보정으로 생긴 왼쪽 검정 띠 (정찰·기준 둘 다)는 '달라짐'이 아니라 '안 보임'."""
    scene, cam, H, ref, pat = runs
    def blacken(im):
        im = im.copy()
        im[:, :5] = 0
        return im
    rc = RefChecker([f.pose for f in ref], [f.frame_id for f in ref], lambda i: blacken(ref[i].image), H)
    f = pat[len(pat) // 3]
    img = blacken(f.image)
    pf = pixel_floor(H, (cam.height, cam.width), 0.8)
    fr = detect_frame(np.zeros(img.shape[:2], bool), pf, None, dict(_params()["segnet_patrol"], lidar_radius=0.05))
    c = rc.check(img, fr, f.pose).change
    seen = np.isfinite(c[:, :12])
    assert not seen.any() or np.nanmax(c[:, :12]) < 20
