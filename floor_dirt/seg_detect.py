"""[3] segNet '바닥 아님' 결과로 오염 찾기 (detect.method: segnet). ROS와 무관 (segNet 마스크는 밖에서 받음).

실기 관찰 (docs/실험_기록.md 2026-12-01): 실내 장면 segNet(fcn-resnet18-sun)이 바닥 위 색종이를 '바닥 아님'으로
나눈다. 기존에는 이 픽셀을 제외 영역으로 버렸는데, 이 방식은 반대로 그것을 오염 후보로 쓴다.

바닥 위 '바닥 아님' 중 진짜 오염이 아닌 것을 거르는 순서:
  - 높이가 있는 물체(박스 벽, 의자 다리, 가방): LiDAR 제외 (점 주변 + 뒤쪽 그림자)
  - 사람·의자·가방 등: detectNet 상자 제외
  - 가는 선·점 잡음: open_cells 칸 열기
  - segNet이 그 사진에서 바닥을 거의 못 찾은 경우(ROI의 segnet_max_frac 이상이 '바닥 아님'): 그 사진은 판단하지 않음
기준 바닥과 비교하지 않으므로 위치 추정 오차는 판단에 영향이 없다 (지도에 올릴 위치만 밀린다).
"""

from typing import Optional

import numpy as np

from floor_dirt.anomaly import open_mask
from floor_dirt.compare import CompareResult
from floor_dirt.projection import WarpResult, warp_mask

MIN_CELLS = 50


def segnet_window(result, notfloor_img, cfg, mask=None):
    # type: (WarpResult, np.ndarray, dict, Optional[np.ndarray]) -> CompareResult
    """이미지 크기 '바닥 아님' 마스크 → 격자 창 판단. cfg = params["detect"]. mask = 사용할 칸 (LiDAR·detectNet 제외 반영).

    diff는 '바닥 아님'이면 1, 아니면 0 (thr 0.5). DirtMap.update_compare를 그대로 쓴다.
    """
    obs = result.valid if mask is None else (result.valid & mask)
    h, w = obs.shape
    zeros = np.zeros((h, w), np.float32)
    empty = np.zeros((h, w), bool)
    if int(obs.sum()) < MIN_CELLS:
        return CompareResult(zeros, zeros, empty, empty, 0.0)
    nf = warp_mask(notfloor_img, result) & obs
    if nf.sum() > float(cfg.get("segnet_max_frac", 0.5)) * obs.sum():
        return CompareResult(zeros, zeros, empty, empty, 0.0)       # 이 사진은 segNet을 믿지 않음
    hit = nf
    oc = int(cfg.get("open_cells", 2))
    if oc > 1 and hit.any():
        hit = open_mask(hit, oc) & obs
    return CompareResult(nf.astype(np.float32), np.full((h, w), 0.5, np.float32), obs, hit, 0.0)
