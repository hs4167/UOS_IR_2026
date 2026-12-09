"""segNet 오염 찾기 (단순 알고리즘): 사진 → segNet '바닥 아님' → LiDAR 제외 영역 빼기 → 오염 → 지도 누적. ROS와 무관.

기존 정찰 처리(pipeline.Patroller, 6단계)와 따로 둔 단순 버전 (2026-12-01 사용자 지시).
ROI 자르기·색 비교·기준 비교 없이 아래 단계만 한다.

  1. 원본 사진 (왜곡 보정만: 픽셀 → 바닥 좌표 계산에 필요)
  2. segNet을 사진 전체에 실행 → '바닥 아님' 픽셀
     (segNet은 장면 전체를 보고 판단하므로, 일부를 지운 사진이 아니라 전체 사진에 돌린 뒤 마스크를 뺀다.
      'LiDAR 제외 → segNet'과 'segNet → LiDAR 제외'의 결과는 같다)
  3. LiDAR 제외 영역 빼기 (기존 4단계와 같은 규칙: LiDAR 점 주변 lidar_radius + 점 뒤쪽 lidar_shadow)
     + ROI(params roi, 바퀴 축 앞 19~45 cm, 좌우 ±18 cm) 밖 픽셀 빼기 (use_roi: false면 카메라 앞 max_dist 안 전체)
       화면 가장자리는 렌즈 왜곡·바닥 좌표 오차가 커서 ROI 안만 판단한다
  (선택) 기준 사진 비교: 기준 주행 사진 중 같은 곳을 본 것과 픽셀을 빼서, 오염 덩어리 중 달라진 것만 남긴다
     (floor_dirt/ref_check.py, scripts/segnet_patrol.py --reference)
  4. 남은 '바닥 아님' = 오염 픽셀 → 지도 칸에 올려 누적 (칸의 픽셀 절반 이상이 오염이면 그 칸 hit)
     → 확률 누적·구역 묶기는 기존 DirtMap 그대로

픽셀의 바닥 좌표는 바닥 보정 H로, 지도 좌표는 그 사진의 위치(map → base_footprint)로 구한다.
"""

from typing import NamedTuple, Optional

import cv2
import numpy as np

from floor_dirt.dataset import Frame
from floor_dirt.dirt_map import DirtMap
from floor_dirt.masks import lidar_exclusion
from floor_dirt.projection import GridMeta, map_to_robot, robot_to_map, robot_to_pixel


class PixelFloor(NamedTuple):
    """사진 픽셀마다 바닥 좌표 (로봇 기준) — 카메라가 고정이라 한 번만 계산."""
    xy: np.ndarray        # (h, w, 2) [m]
    valid: np.ndarray     # (h, w) bool: 로봇 앞 0 < x < max_dist, |y| < max_dist


def pixel_floor(H, shape, max_dist, roi=None):
    # type: (np.ndarray, tuple, float, Optional[dict]) -> PixelFloor
    """roi (params roi: x_min, x_max, y_min, y_max)가 있으면 그 사각형 안 픽셀만 valid."""
    h, w = shape[:2]
    u, v = np.meshgrid(np.arange(w, dtype=np.float64) + 0.5, np.arange(h, dtype=np.float64) + 0.5)
    hom = np.stack([u.ravel(), v.ravel(), np.ones(u.size)], axis=1) @ np.asarray(H, np.float64).T
    ok = hom[:, 2] > 1e-9
    xy = np.full((u.size, 2), np.nan)
    xy[ok] = hom[ok, :2] / hom[ok, 2:3]
    xy = xy.reshape(h, w, 2)
    with np.errstate(invalid="ignore"):
        valid = ok.reshape(h, w) & (xy[..., 0] > 0) & (xy[..., 0] < max_dist) & (np.abs(xy[..., 1]) < max_dist)
        if roi is not None:
            valid &= ((xy[..., 0] >= float(roi["x_min"])) & (xy[..., 0] <= float(roi["x_max"]))
                      & (xy[..., 1] >= float(roi["y_min"])) & (xy[..., 1] <= float(roi["y_max"])))
    return PixelFloor(xy, valid)


def lidar_exclusion_pixels(pf, scan, cfg):
    # type: (PixelFloor, Optional[np.ndarray], dict) -> np.ndarray
    """LiDAR 제외 영역 (True = 제외)을 사진 픽셀로. 로봇 기준 1 cm 격자에 그린 뒤 픽셀마다 찾아본다."""
    h, w = pf.valid.shape
    out = np.zeros((h, w), bool)
    if scan is None or len(scan) == 0:
        return out
    md = float(cfg["max_dist"])
    res = 0.01
    g = GridMeta(res, 0.0, -md, int(np.ceil(md / res)), int(np.ceil(2 * md / res)))
    cells = lidar_exclusion(scan, (0.0, 0.0, 0.0), g, 0, 0, g.height, g.width, float(cfg["lidar_radius"]),
                            float(cfg.get("lidar_shadow", 0.0)), tuple(cfg.get("lidar_origin", (0.0, 0.0))))
    xy = pf.xy[pf.valid]
    c = np.clip(np.floor((xy[:, 0] - g.origin_x) / res).astype(np.int64), 0, g.width - 1)
    r = np.clip(np.floor((xy[:, 1] - g.origin_y) / res).astype(np.int64), 0, g.height - 1)
    out[pf.valid] = cells[r, c]
    return out


class FrameResult(NamedTuple):
    usable: np.ndarray     # (h, w) 판단에 쓴 픽셀 (바닥 좌표 있음 & LiDAR 제외 아님)
    lidar_ex: np.ndarray   # (h, w) LiDAR 제외 픽셀
    notfloor: np.ndarray   # (h, w) segNet '바닥 아님' (전체)
    dirt: np.ndarray       # (h, w) 오염 픽셀 = notfloor & usable (잡음 제거 후, 기준 비교를 했으면 그 뒤)
    ref: Optional[object] = None   # 기준 사진 비교 결과 (ref_check.RefCheck), 안 했으면 None


def detect_frame(notfloor, pf, scan, cfg):
    # type: (np.ndarray, PixelFloor, Optional[np.ndarray], dict) -> FrameResult
    lid = lidar_exclusion_pixels(pf, scan, cfg)
    usable = pf.valid & ~lid
    dirt = notfloor & usable
    k = int(cfg.get("open_px", 0))
    if k > 1 and dirt.any():
        dirt = cv2.morphologyEx(dirt.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)),
                                borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    return FrameResult(usable, lid, notfloor, dirt)


def accumulate(dm, fr, pf, pose, frame_id=-1, stride=2):
    # type: (DirtMap, FrameResult, PixelFloor, tuple, int, int) -> int
    """사진 한 장 결과를 지도 칸에 반영. 칸 안 판단 픽셀의 절반 이상이 오염이면 hit. 반환: hit 칸 수."""
    sel = fr.usable[::stride, ::stride]
    if not sel.any():
        return 0
    xy = pf.xy[::stride, ::stride][sel]
    dirt = fr.dirt[::stride, ::stride][sel]
    g = dm.grid
    m = robot_to_map(pose, xy)
    c = np.floor((m[:, 0] - g.origin_x) / g.resolution).astype(np.int64)
    r = np.floor((m[:, 1] - g.origin_y) / g.resolution).astype(np.int64)
    inside = (r >= 0) & (r < g.height) & (c >= 0) & (c < g.width)
    if not inside.any():
        return 0
    r, c, dirt = r[inside], c[inside], dirt[inside]
    r0, c0 = int(r.min()), int(c.min())
    hh, ww = int(r.max()) - r0 + 1, int(c.max()) - c0 + 1
    idx = (r - r0) * ww + (c - c0)
    n = np.bincount(idx, minlength=hh * ww).reshape(hh, ww)
    nd = np.bincount(idx, weights=dirt.astype(np.float64), minlength=hh * ww).reshape(hh, ww)
    observed = n > 0
    frac = np.divide(nd, n, out=np.zeros_like(nd), where=observed)
    hit = observed & (frac >= 0.5)
    dm.update(r0, c0, observed, hit, frac.astype(np.float32), frame_id, seen=observed)
    return int(hit.sum())


def region_photo(frame_bgr, pose, H, region, grid, margin=0.05, cells=None, alpha=0.4):
    # type: (np.ndarray, tuple, np.ndarray, object, GridMeta, float, Optional[np.ndarray], float) -> Optional[np.ndarray]
    """구역 사각형(+여백)을 그 사진으로 되돌린 범위를 잘라낸다. 사진 밖이면 None.

    cells: 이 구역의 오염 의심 칸 (N, 2) = (row, col). 주면 그 칸들을 사진 위에 반투명 빨강 + 빨간 윤곽으로 칠한다
    (지도에 칠해진 빨간 칸이 사진의 어디인지).
    """
    r0, c0, r1, c1 = region.bbox_cells
    res = grid.resolution
    x0, x1 = grid.origin_x + c0 * res - margin, grid.origin_x + c1 * res + margin
    y0, y1 = grid.origin_y + r0 * res - margin, grid.origin_y + r1 * res + margin
    uv = robot_to_pixel(H, map_to_robot(pose, np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])))
    if not np.all(np.isfinite(uv)):
        return None
    h, w = frame_bgr.shape[:2]
    u0, v0 = np.clip(np.floor(uv.min(0)), 0, [w, h]).astype(int)
    u1, v1 = np.clip(np.ceil(uv.max(0)), 0, [w, h]).astype(int)
    if u1 - u0 < 4 or v1 - v0 < 4:
        return None
    crop = frame_bgr[v0:v1, u0:u1].copy()
    if cells is not None and len(cells):
        mask = cells_mask(cells, pose, H, grid, crop.shape[:2], (u0, v0))
        if mask.any():
            red = np.array(COL_PRED, np.float32)
            crop[mask] = (crop[mask] * (1 - alpha) + red * alpha).astype(np.uint8)
            cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(crop, cnts, -1, COL_PRED, 1, cv2.LINE_AA)
    return crop


COL_PRED = (28, 32, 224)    # 예측(오염 의심) 칸 = 웹 지도와 같은 빨강 (BGR)


def cells_mask(cells, pose, H, grid, shape, offset=(0, 0)):
    # type: (np.ndarray, tuple, np.ndarray, GridMeta, tuple, tuple) -> np.ndarray
    """지도 칸들 (row, col)을 사진으로 되돌린 마스크 (shape 크기, offset = 잘라낸 사진의 왼쪽 위 (u, v))."""
    rc = np.asarray(cells, np.float64).reshape(-1, 2)
    res = grid.resolution
    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float64)           # 칸 모서리 (dc, dr)
    xy = np.empty((len(rc), 4, 2))
    xy[:, :, 0] = grid.origin_x + (rc[:, None, 1] + corners[None, :, 0]) * res
    xy[:, :, 1] = grid.origin_y + (rc[:, None, 0] + corners[None, :, 1]) * res
    uv = robot_to_pixel(H, map_to_robot(pose, xy.reshape(-1, 2))).reshape(-1, 4, 2) - np.asarray(offset, np.float64)
    ok = np.isfinite(uv).all(axis=(1, 2))
    mask = np.zeros(shape, np.uint8)
    if ok.any():
        cv2.fillPoly(mask, list(np.round(uv[ok]).astype(np.int32)), 1)
    return mask.astype(bool)


def stage_image(img, fr, scan, H, text=""):
    # type: (np.ndarray, FrameResult, Optional[np.ndarray], np.ndarray, str) -> np.ndarray
    """단계 확인용 4칸: 1 원본 | 2 LiDAR 제외(자홍) | 3 segNet 바닥 아님(빨강, 제외 영역은 어둡게) | 4 오염(노랑).

    기준 비교를 했으면 6칸 (위 1 2 3 / 아래 5 6 4):
    5 기준 사진을 이 시점으로 옮긴 것 | 6 차이 (밝을수록 큼, 기준 안 보이는 곳 검정) | 4 오염: 남김 노랑, 뺌 파랑, 확인 불가 주황
    """
    def tint(base, mask, color, a):
        out = base.copy()
        if mask.any():
            out[mask] = (out[mask] * (1 - a) + np.array(color, np.float32) * a).astype(np.uint8)
        return out

    def label(p, s):
        cv2.putText(p, s, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(p, s, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        return p

    p1 = img.copy()
    if not fr.usable.all():
        edge = cv2.morphologyEx((fr.usable | fr.lidar_ex).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        p1[edge > 0] = (0, 140, 255)                  # 판단 영역(ROI) 테두리 = 주황
    p1 = label(p1, "1 original + area (orange) " + text)
    p2 = tint(img, fr.lidar_ex, (255, 0, 255), 0.5)
    if scan is not None and len(scan):
        for u, v in robot_to_pixel(H, scan[scan[:, 0] > 0.05]):
            if 0 <= u < img.shape[1] and 0 <= v < img.shape[0]:
                cv2.circle(p2, (int(u), int(v)), 3, (255, 0, 255), -1)
    p2 = label(p2, "2 LiDAR excluded (magenta)")
    p3 = tint(img, ~fr.usable, (20, 20, 20), 0.6)
    p3 = label(tint(p3, fr.notfloor & fr.usable, (0, 0, 230), 0.5), "3 segNet not-floor (red), excluded dark")
    rc = fr.ref
    if rc is None:
        p4 = label(tint(img, fr.dirt, (0, 230, 255), 0.6), "4 dirt {} px".format(int(fr.dirt.sum())))
        return np.vstack([np.hstack([p1, p2]), np.hstack([p3, p4])])
    p4 = tint(img, rc.kept & ~rc.unverified, (0, 230, 255), 0.6)
    p4 = tint(p4, rc.removed, (255, 120, 0), 0.6)
    p4 = label(tint(p4, rc.unverified, (0, 140, 255), 0.6), "4 dirt kept {} / removed {} / unverified {}".format(
        rc.blobs["kept"], rc.blobs["removed"], rc.blobs["unverified"]))
    p5 = rc.ref_view.copy() if rc.ref_view is not None else np.zeros_like(img)
    p5 = label(p5, "5 reference {} -> this view".format(rc.refs[0] if rc.refs else "none"))
    seen = np.isfinite(rc.change)
    heat = np.zeros(img.shape[:2], np.uint8)
    heat[seen] = np.clip(rc.change[seen] * 4.0, 0, 255).astype(np.uint8)          # 차이 64 이상 = 최대
    p6 = cv2.applyColorMap(heat, cv2.COLORMAP_INFERNO)
    p6[~seen] = 0
    if fr.dirt.any() or rc.removed.any():
        edge = cv2.morphologyEx((rc.kept | rc.removed).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        p6[edge > 0] = (255, 255, 255)                                               # 오염 덩어리 윤곽 = 흰색
    p6 = label(p6, "6 difference from reference")
    return np.vstack([np.hstack([p1, p2, p3]), np.hstack([p5, p6, p4])])


def run_frames(frames, segnet, H, grid, params, maps=None, on_frame=None, ref_checker=None):
    # type: (object, object, np.ndarray, GridMeta, dict, Optional[tuple], object, object) -> tuple
    """프레임들을 처리해 (DirtMap, 경로). segnet: floor_mask(bgr) → 바닥 True. on_frame(frame, img, fr) 선택.

    ref_checker (ref_check.RefChecker): 주면 오염 덩어리 중 기준 사진과 달라진 것만 지도에 올린다."""
    from floor_dirt.projection import undistort
    cfg = dict(params["segnet_patrol"], lidar_radius=params["exclusion"]["lidar_radius"],
               lidar_shadow=params["exclusion"].get("lidar_shadow", 0.0),
               lidar_origin=params["exclusion"].get("lidar_origin", (0.0, 0.0)))
    dm = DirtMap(grid, params["dirt_map"])
    pf = None
    path = []
    for f in frames:
        img = undistort(f.image, maps) if maps is not None else f.image
        if pf is None or pf.valid.shape != img.shape[:2]:
            pf = pixel_floor(H, img.shape, float(cfg["max_dist"]), params["roi"] if cfg.get("use_roi", True) else None)
        fr = detect_frame(~segnet.floor_mask(img), pf, f.scan, cfg)
        if ref_checker is not None:
            rc = ref_checker.check(img, fr, f.pose)
            fr = fr._replace(dirt=rc.kept, ref=rc)
        accumulate(dm, fr, pf, f.pose, f.frame_id, int(cfg.get("stride", 2)))
        path.append(tuple(f.pose))
        if on_frame is not None:
            on_frame(f, img, fr)
    return dm, path
