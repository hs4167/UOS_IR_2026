"""바닥 사진 모자이크: 정찰 사진들의 판단 영역(ROI)을 지도 격자에 투영해 이어 붙인 한 장. ROS와 무관.

웹 결과 지도(serve_results)에서 오염 칸 아래에 실제 바닥 모습을 깔기 위한 그림이다 (판단에는 쓰지 않음).

- 격자는 결과 지도와 원점·범위가 같고 해상도만 더 곱다 (기본 5 mm = 결과 격자 1 cm의 2배).
- 칸마다 여러 사진 중 그 칸이 ROI 가운데에 가장 가깝게 찍힌 사진의 색을 쓴다 (가장 선명·왜곡 적음).
  평균을 내면 위치 오차(몇 cm) 때문에 종이가 겹쳐 흐려지므로 고르기만 한다. 사진 사이 경계(이음매)는 보일 수 있다.
- 저장: <결과>/floor_mosaic.png (BGRA, 안 찍힌 칸은 투명, 위쪽 = +y).
"""

import os
from typing import Optional

import cv2
import numpy as np

from floor_dirt.projection import GridMeta, map_to_robot, warp_to_grid

MOSAIC_NAME = "floor_mosaic.png"


def fine_grid(grid, resolution=0.005):
    # type: (GridMeta, float) -> GridMeta
    """grid와 같은 범위, 해상도만 grid.resolution / 정수배."""
    f = max(int(round(grid.resolution / float(resolution))), 1)
    return GridMeta(grid.resolution / f, grid.origin_x, grid.origin_y, grid.width * f, grid.height * f)


class FloorMosaic:
    def __init__(self, grid, roi):
        # type: (GridMeta, dict) -> None
        self.grid = grid
        self.roi = roi
        self.color = np.zeros((grid.height, grid.width, 3), np.uint8)
        self.score = np.full((grid.height, grid.width), -np.inf, np.float32)
        self.cx = 0.5 * (float(roi["x_min"]) + float(roi["x_max"]))
        self.cy = 0.5 * (float(roi["y_min"]) + float(roi["y_max"]))
        self.frames = 0

    def add(self, img, H, pose):
        # type: (np.ndarray, np.ndarray, tuple) -> int
        """왜곡 보정된 사진 한 장. 반환: 이 사진 색으로 바뀐 칸 수."""
        wr = warp_to_grid(img, H, pose, self.grid, self.roi)
        if wr is None:
            return 0
        h, w = wr.valid.shape
        g = self.grid
        cols, rows = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        mx = g.origin_x + (cols + wr.c0 + 0.5) * g.resolution
        my = g.origin_y + (rows + wr.r0 + 0.5) * g.resolution
        rxy = map_to_robot(pose, np.stack([mx.ravel(), my.ravel()], axis=1)).reshape(h, w, 2)
        score = -np.hypot(rxy[..., 0] - self.cx, rxy[..., 1] - self.cy).astype(np.float32)   # ROI 가운데일수록 큼
        win = (slice(wr.r0, wr.r0 + h), slice(wr.c0, wr.c0 + w))
        upd = wr.valid & (wr.patch.max(axis=2) >= 4) & (score > self.score[win])           # 검정(보정 테두리) 제외
        self.color[win][upd] = wr.patch[upd]
        self.score[win][upd] = score[upd]
        self.frames += 1
        return int(upd.sum())

    def image(self):
        # type: () -> np.ndarray
        """BGRA, 위쪽 = +y. 안 찍힌 칸은 투명."""
        a = np.where(np.isfinite(self.score), 255, 0).astype(np.uint8)
        return np.dstack([self.color, a])[::-1].copy()

    def save(self, results_dir):
        # type: (str) -> str
        path = os.path.join(results_dir, MOSAIC_NAME)
        tmp = path + ".tmp.png"
        cv2.imwrite(tmp, self.image())
        os.replace(tmp, path)
        return path


def build_mosaic(frames, H, grid, roi, maps=None, resolution=0.005, results_dir=None):
    # type: (object, np.ndarray, GridMeta, dict, Optional[tuple], float, Optional[str]) -> FloorMosaic
    """frames: Frame들 (image, pose). results_dir를 주면 floor_mosaic.png 저장."""
    from floor_dirt.projection import undistort
    m = FloorMosaic(fine_grid(grid, resolution), roi)
    for f in frames:
        m.add(undistort(f.image, maps) if maps is not None else f.image, H, f.pose)
    if results_dir:
        m.save(results_dir)
    return m
