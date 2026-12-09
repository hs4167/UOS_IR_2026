"""단순 segNet 정찰: 사진 → segNet 바닥 아님 → LiDAR 제외 빼기 → 오염 → 지도. WSL은 색 기반 segNet 대역."""

import math

import cv2
import numpy as np

from floor_dirt.config import load_params
from floor_dirt.dataset import Frame
from floor_dirt.projection import GridMeta, map_to_robot
from floor_dirt.segnet_patrol import cells_mask, detect_frame, pixel_floor, region_photo, run_frames, stage_image
from floor_dirt.synthetic import add_sensor_noise, classroom_scene, item_outline, noisy, render, wide_camera

GRID = GridMeta(0.01, -0.5, 0.0, 400, 300)


class FakeSegNet:
    """실기 segNet처럼 색이 진한 것·어두운 것을 '바닥 아님'으로 본다."""

    def floor_mask(self, bgr):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        return ~((hsv[..., 1] > 60) | (hsv[..., 2] < 140))


def _params():
    p = load_params()
    p["segnet_patrol"] = {"use_roi": True, "max_dist": 0.8, "open_px": 5, "stride": 2}
    return p


def _cfg(p):
    return dict(p["segnet_patrol"], lidar_radius=p["exclusion"]["lidar_radius"],
                lidar_shadow=p["exclusion"]["lidar_shadow"], lidar_origin=p["exclusion"]["lidar_origin"])


def test_pixel_floor_matches_homography():
    cam = wide_camera()
    pf = pixel_floor(cam.floor_homography(), (cam.height, cam.width), 0.8)
    assert pf.valid.any() and np.nanmax(pf.xy[pf.valid][:, 0]) < 0.8
    assert (pf.xy[pf.valid][:, 0] > 0).all()


def test_roi_limits_pixels():
    p = _params()
    cam = wide_camera()
    full = pixel_floor(cam.floor_homography(), (cam.height, cam.width), 0.8)
    roi = pixel_floor(cam.floor_homography(), (cam.height, cam.width), 0.8, p["roi"])
    assert 0 < roi.valid.sum() < full.valid.sum()
    xy = roi.xy[roi.valid]
    assert xy[:, 0].min() >= p["roi"]["x_min"] and xy[:, 0].max() <= p["roi"]["x_max"]
    assert xy[:, 1].min() >= p["roi"]["y_min"] and xy[:, 1].max() <= p["roi"]["y_max"]


def test_lidar_excluded_object_is_not_dirt():
    """가방(어두움 → segNet 바닥 아님)은 LiDAR 제외로 빠지고, 색종이는 오염으로 남는다."""
    p = _params()
    scene = classroom_scene(seed=0, n_old_stains=0)
    cam = wide_camera()
    H = cam.floor_homography()
    pf = pixel_floor(H, (cam.height, cam.width), 0.8)
    bag = scene.bag
    pose = (bag.x - 0.35, bag.y, 0.0)
    img = render(cam, scene.dirty, pose)
    scan = map_to_robot(pose, item_outline(bag)).astype(np.float32)
    fr = detect_frame(~FakeSegNet().floor_mask(img), pf, scan, _cfg(p))
    in_bag = fr.notfloor & fr.lidar_ex
    assert in_bag.sum() > 100                       # 가방은 segNet에 걸리지만
    assert not (fr.dirt & fr.lidar_ex).any()        # LiDAR 제외로 오염에서 빠짐
    fr0 = detect_frame(~FakeSegNet().floor_mask(img), pf, None, _cfg(p))
    assert fr0.dirt.sum() > fr.dirt.sum()           # LiDAR가 없으면 가방도 오염으로 남음
    st = stage_image(img, fr, scan, H, "t")
    assert st.shape == (2 * cam.height, 2 * cam.width, 3)


def test_run_finds_dirt_on_map_with_pose_bias():
    """위치 x +3 cm, y −2 cm, 1° 어긋남. 물체(가방·신발)는 LiDAR가 본다고 두면 오염 3개만 구역."""
    p = _params()
    scene = classroom_scene(seed=0, n_old_stains=0)
    cam = wide_camera()
    H = cam.floor_homography()
    rng = np.random.RandomState(6)
    objs = np.vstack([item_outline(scene.bag), item_outline(scene.shoes)])
    frames = []
    for i, tp in enumerate(scene.poses):
        b = (tp[0] + 0.03, tp[1] - 0.02, tp[2] + math.radians(1.0))
        frames.append(Frame(i, i * 0.2, noisy(b, rng, 0.01, 0.5), add_sensor_noise(render(cam, scene.dirty, tp), rng),
                            map_to_robot(tp, objs).astype(np.float32)))
    dm, path = run_frames(frames, FakeSegNet(), H, GRID, p)
    regions, _ = dm.extract_regions()
    assert len(regions) == 3, [r.center for r in regions]
    for it in scene.dirt:
        assert min(math.hypot(r.center[0] - it.x, r.center[1] - it.y) for r in regions) <= 0.06, it.name
    r = regions[0]
    f = frames[r.best_frame]
    crop = region_photo(f.image, f.pose, H, r, GRID)
    assert crop is not None and crop.size > 0
    h, w = crop.shape[:2]                                   # cells 없으면 원본 일부 그대로
    assert any((f.image[v:v + h, u:u + w] == crop).all() for v in range(f.image.shape[0] - h + 1)
               for u in range(f.image.shape[1] - w + 1))
    _, labels = dm.extract_regions()
    cells = np.argwhere(labels == r.id)
    red = region_photo(f.image, f.pose, H, r, GRID, cells=cells)
    assert red.shape == crop.shape
    changed = (red != crop).any(axis=2)
    assert 0 < changed.mean() < 0.9                          # 예측 칸만 칠해짐 (여백은 그대로)
    redness = lambda a: a[:, 2].astype(int) - a[:, :2].max(axis=1).astype(int)   # R − max(G, B)
    assert (redness(red[changed]) > redness(crop[changed])).mean() > 0.9           # 빨강 쪽으로


def test_cells_mask_lands_where_the_cell_is_seen():
    """지도 칸 하나를 사진으로 되돌린 마스크 = 그 칸 중심이 비치는 픽셀을 덮는다."""
    from floor_dirt.projection import cell_to_map
    from floor_dirt.projection import robot_to_pixel
    cam = wide_camera()
    H = cam.floor_homography()
    pose = (0.0, 0.0, 0.0)
    rc = np.floor((np.array([0.30, 0.0]) - [GRID.origin_x, GRID.origin_y]) / GRID.resolution).astype(int)[::-1]
    center = cell_to_map(GRID, [rc])[0]
    u, v = np.round(robot_to_pixel(H, map_to_robot(pose, center[None]))[0]).astype(int)
    m = cells_mask([rc], pose, H, GRID, (cam.height, cam.width))
    assert m[v, u] and 0 < m.sum() < 2000
