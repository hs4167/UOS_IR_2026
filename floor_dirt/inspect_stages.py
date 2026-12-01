"""정찰 처리 단계를 한 프레임씩 그림으로 펼쳐 확인한다 (scripts/inspect_frames.py). ROS와 무관.

pipeline.Patroller와 같은 순서·같은 함수로 처리하되, 단계마다 결과를 따로 그린다:

  ① 원본(왜곡 보정) + ROI      ② segNet: 바닥(초록) / 바닥 아님(빨강)   ③ detectNet: 상자(하늘색)
  ④ LiDAR 제외(자홍) + LiDAR 점  ⑤ 위에서 본 격자: 사용 칸 / 제외 칸(빨강) / ROI 밖(어둠)
  ⑥ 판단: 차이 지도(파랑→빨강) + 임계값 넘은 칸(노랑 테두리)

그림 글자는 OpenCV가 한글을 못 써서 영어로 쓴다. 숫자는 stats(dict)로도 돌려준다.
"""

from typing import Optional

import cv2
import numpy as np

from floor_dirt.anomaly import detect_window
from floor_dirt.seg_detect import segnet_window
from floor_dirt.compare import compare_warp
from floor_dirt.dataset import Frame
from floor_dirt.masks import window_keep_mask
from floor_dirt.projection import GridMeta, robot_to_pixel, roi_corners_pixel, undistort, warp_to_grid
from floor_dirt.viz import window_to_image

PANEL_W, PANEL_H = 480, 360
CELL_PX = 6               # 격자 그림에서 1칸(1 cm)을 몇 픽셀로


def _tint(img, mask, color, alpha):
    if mask is None or not mask.any():
        return
    img[mask] = (img[mask] * (1 - alpha) + np.array(color, np.float32) * alpha).astype(np.uint8)


def _label(img, lines, color=(255, 255, 255)):
    for i, line in enumerate(lines):
        y = 20 + 20 * i
        cv2.putText(img, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)
    return img


def _fit(img):
    """패널 크기에 맞춤 (비율 유지, 남는 곳은 어둡게)."""
    out = np.full((PANEL_H, PANEL_W, 3), 30, np.uint8)
    h, w = img.shape[:2]
    s = min(PANEL_W / float(w), PANEL_H / float(h))
    nw, nh = max(1, int(w * s)), max(1, int(h * s))
    interp = cv2.INTER_NEAREST if s >= 1 else cv2.INTER_AREA
    r = cv2.resize(img, (nw, nh), interpolation=interp)
    y0, x0 = (PANEL_H - nh) // 2, (PANEL_W - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = r
    return out


def _roi(img, H, roi):
    poly = np.round(roi_corners_pixel(H, roi)).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [poly], True, (0, 140, 255), 2, cv2.LINE_AA)


def _pct(n, d):
    return 100.0 * n / d if d else 0.0


def _grid_img(cells_bgr, flip=True):
    """격자 창 (행 = +y) → 지도처럼 보이게 위아래 뒤집고 확대."""
    img = cells_bgr[::-1] if flip else cells_bgr
    return cv2.resize(img, (img.shape[1] * CELL_PX, img.shape[0] * CELL_PX), interpolation=cv2.INTER_NEAREST)


def inspect_frame(frame, params, H, grid, excluder, maps=None, reference=None):
    # type: (Frame, dict, np.ndarray, GridMeta, object, Optional[tuple], object) -> tuple
    """(패널 그림 BGR, stats dict). reference가 있고 detect.method가 reference면 기준 비교로 판단."""
    roi = params["roi"]
    exc = params["exclusion"]
    method = str(params.get("detect", {}).get("method", "reference"))
    img = undistort(frame.image, maps) if maps is not None else frame.image
    parts = excluder.parts(img) if hasattr(excluder, "parts") else {"body": excluder(img)[0], "segnet": None,
                                                                    "detectnet": None, "dets": []}
    x, y, yaw = frame.pose
    stats = {"frame": int(frame.frame_id), "pose": [round(x, 3), round(y, 3), round(float(np.degrees(yaw)), 1)],
             "method": method}

    # ① 원본 + ROI
    p1 = img.copy()
    _roi(p1, H, roi)
    _label(p1, ["1 original (undistorted) + ROI", "frame {}  pose x {:+.2f} y {:+.2f} yaw {:+.0f}".format(
        frame.frame_id, x, y, np.degrees(yaw))])

    # ② segNet
    p2 = img.copy()
    if parts["segnet"] is None:
        _label(p2, ["2 segNet: OFF"], (160, 160, 160))
    else:
        _tint(p2, ~parts["segnet"], (0, 200, 0), 0.25)
        _tint(p2, parts["segnet"], (0, 0, 230), 0.45)
        _roi(p2, H, roi)
        _label(p2, ["2 segNet: floor green / not-floor red" + (" (= dirt candidates)" if method == "segnet" else ""),
                    "not-floor {:.0f}% of image".format(_pct(parts["segnet"].sum(), parts["segnet"].size))])
    if parts["body"].any():
        _tint(p2, parts["body"], (80, 80, 80), 0.6)

    # ③ detectNet
    p3 = img.copy()
    if parts["detectnet"] is None:
        _label(p3, ["3 detectNet: OFF"], (160, 160, 160))
    else:
        _tint(p3, parts["detectnet"], (255, 200, 0), 0.35)
        for d in parts["dets"]:
            cv2.rectangle(p3, (int(d.left), int(d.top)), (int(d.right), int(d.bottom)), (255, 200, 0), 2)
            cv2.putText(p3, "{} {:.2f}".format(d.name, d.confidence), (int(d.left), max(int(d.top) - 4, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 0), 1, cv2.LINE_AA)
        _roi(p3, H, roi)
        _label(p3, ["3 detectNet: {} boxes".format(len(parts["dets"]))])
    stats["detections"] = [d.name for d in parts["dets"]]

    # segnet 방식은 segNet '바닥 아님'을 제외하지 않고 오염 후보로 쓴다 (pipeline과 같게)
    seg_as_det = method == "segnet"
    ex = parts["body"].copy()
    for k in (("detectnet",) if seg_as_det else ("segnet", "detectnet")):
        if parts[k] is not None:
            ex |= parts[k]

    w = warp_to_grid(img, H, frame.pose, grid, roi, supersample=int(params["grid"].get("supersample", 1)))
    p4, p5, p6 = img.copy(), np.full((PANEL_H, PANEL_W, 3), 30, np.uint8), np.full((PANEL_H, PANEL_W, 3), 30, np.uint8)
    if w is None:
        for p in (p4, p5, p6):
            _label(p, ["ROI outside map grid"], (160, 160, 160))
        stats["roi_cells"] = 0
        return _compose([p1, p2, p3, p4, p5, p6]), stats

    keep_img = window_keep_mask(w, image_exclude=ex)
    keep_lid = window_keep_mask(w, lidar_points=frame.scan, pose=frame.pose, grid=grid,
                                lidar_radius=float(exc["lidar_radius"]), lidar_shadow=float(exc.get("lidar_shadow", 0.0)),
                                lidar_origin=tuple(exc.get("lidar_origin", (0.0, 0.0))))
    keep = keep_img & keep_lid
    n_roi = int(w.valid.sum())
    n_img_ex = int((w.valid & ~keep_img).sum())
    n_lid_ex = int((w.valid & keep_img & ~keep_lid).sum())
    n_used = int((w.valid & keep).sum())

    # ④ LiDAR 제외 + 점
    lid_px = window_to_image(w.valid & ~keep_lid, w, img.shape)
    _tint(p4, lid_px, (255, 0, 255), 0.45)
    if frame.scan is not None and len(frame.scan):
        pts = frame.scan[(frame.scan[:, 0] > 0.05)]
        if len(pts):
            uv = robot_to_pixel(H, pts)
            for u, v in uv:
                if 0 <= u < img.shape[1] and 0 <= v < img.shape[0]:
                    cv2.circle(p4, (int(u), int(v)), 3, (255, 0, 255), -1)
    _roi(p4, H, roi)
    _label(p4, ["4 LiDAR exclusion (magenta, r {:.0f}cm + shadow {:.0f}cm)".format(
        float(exc["lidar_radius"]) * 100, float(exc.get("lidar_shadow", 0.0)) * 100),
        "{} scan pts, excluded {:.0f}% of ROI".format(0 if frame.scan is None else len(frame.scan), _pct(n_lid_ex, n_roi))])

    # ⑤ 위에서 본 격자
    cells = w.patch.copy()
    cells[~w.valid] = (25, 25, 25)
    _tint(cells, w.valid & ~keep_img, (0, 0, 230), 0.55)
    _tint(cells, w.valid & keep_img & ~keep_lid, (255, 0, 255), 0.55)
    p5 = _fit(_grid_img(cells))
    _label(p5, ["5 top view 1cm grid (map up = +y)", "ROI {} cells  img-ex {:.0f}%  lidar-ex {:.0f}%  used {:.0f}%".format(
        n_roi, _pct(n_img_ex, n_roi), _pct(n_lid_ex, n_roi), _pct(n_used, n_roi))])

    # ⑥ 판단
    if seg_as_det:
        if parts["segnet"] is None:
            p6 = _label(np.full((PANEL_H, PANEL_W, 3), 30, np.uint8), ["6 decision: segnet method but segNet OFF"],
                        (160, 160, 160))
            stats.update({"roi_cells": n_roi, "image_excluded_pct": round(_pct(n_img_ex, n_roi), 1),
                          "lidar_excluded_pct": round(_pct(n_lid_ex, n_roi), 1), "used_pct": round(_pct(n_used, n_roi), 1)})
            return _compose([p1, p2, p3, p4, p5, p6]), stats
        cmp = segnet_window(w, parts["segnet"], params["detect"], mask=keep)
        thr = 0.5
        nf = int((cmp.diff > 0).sum())
        how = "segnet not-floor ({} cells{})".format(
            nf, ", frame skipped: > {:.0f}% not-floor".format(100 * float(params["detect"].get("segnet_max_frac", 0.5)))
            if not cmp.observed.any() else "")
    elif method == "anomaly" or reference is None:
        cmp = detect_window(w, params["detect"], mask=keep)
        thr = float(cmp.thr.max()) if cmp.observed.any() else 0.0
        how = "anomaly (vs local median bg {}cm)".format(int(params["detect"]["background_kernel"]))
    else:
        cmp = compare_warp(w, reference, params["compare"], mask=keep)
        thr = float(np.median(cmp.thr[cmp.observed])) if cmp.observed.any() else 0.0
        how = "reference ({}, light {:+.1f})".format(params["compare"]["method"], cmp.offset)
    scale = max(thr * 2.0, 1.0)
    heat = cv2.applyColorMap(np.clip(cmp.diff / scale * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat[~cmp.observed] = (25, 25, 25)
    big = _grid_img(heat)
    hit_big = _grid_img(cmp.hit.astype(np.uint8)[..., None].repeat(3, axis=2))[..., 0] > 0
    contours, _ = cv2.findContours(hit_big.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(big, contours, -1, (0, 255, 255), 2)
    p6 = _fit(big)
    n_obs = int(cmp.observed.sum())
    n_hit = int(cmp.hit.sum())
    d_obs = cmp.diff[cmp.observed]
    _label(p6, ["6 decision: " + how, "diff median {:.1f}  thr {:.1f}  hit {} cells ({:.1f}%)".format(
        float(np.median(d_obs)) if len(d_obs) else 0.0, thr, n_hit, _pct(n_hit, n_obs)),
        "color: blue=0 .. red>=2*thr, yellow outline=hit"])

    stats.update({"roi_cells": n_roi, "image_excluded_pct": round(_pct(n_img_ex, n_roi), 1),
                  "lidar_excluded_pct": round(_pct(n_lid_ex, n_roi), 1), "used_pct": round(_pct(n_used, n_roi), 1),
                  "observed_cells": n_obs, "hit_cells": n_hit, "thr": round(thr, 1),
                  "diff_median": round(float(np.median(d_obs)), 1) if len(d_obs) else None})
    return _compose([p1, p2, p3, p4, p5, p6]), stats


def _compose(panels):
    ps = [_fit(p) if p.shape[:2] != (PANEL_H, PANEL_W) else p for p in panels]
    top = np.hstack(ps[:3])
    bottom = np.hstack(ps[3:6])
    return np.vstack([top, bottom])
