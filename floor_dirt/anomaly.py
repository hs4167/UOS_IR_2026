"""[3] 정찰 사진 한 장 안에서 '주변 바닥과 다른 곳'을 찾는다 (기준 바닥과 비교하지 않음). ROS와 무관.

배경 (docs/실험_기록.md 2026-12-01): 기준 주행과 정찰의 차이로 찾는 방식은 위치 추정 오차가 몇 cm만 나도
기준의 다른 칸과 비교하게 되어 타일 이음새·무늬가 오염으로 잡혔다. 이 방식은 사진 한 장 안에서만 판단하므로
위치 오차가 판단에 영향을 주지 않는다 (위치는 결과를 지도에 올릴 때만 쓴다).

방법 (바닥을 위에서 본 격자 창, 1칸 = 1 cm 에서):
  1. 배경 = 큰 창(background_kernel, 기본 21 cm) 중앙값 필터. 중앙값이라 창 면적의 절반보다 작은 오염은
     배경에 섞이지 않고, 타일 경계처럼 계단 모양으로 바뀌는 곳은 그대로 따라간다.
  2. 차이 = 각 칸과 배경의 Lab 거리 (밝기 + 색, ΔE와 같은 단위: OpenCV 8비트 Lab).
  3. 임계값 = max(k × 바닥 잡음, min_thr). 바닥 잡음은 창 안 차이의 중앙값 절대 편차(MAD × 1.4826)로 추정.
  4. 열기(opening, open_cells 칸)로 이음새 같은 가는 선과 점 잡음을 지운다.

한계: 기준과 비교하지 않으므로 오래된 얼룩·바닥 표시처럼 원래 있던 것도 '다른 곳'으로 잡힌다.
"""

from typing import Optional

import cv2
import numpy as np

from floor_dirt.compare import CompareResult
from floor_dirt.floor_grid import to_lab
from floor_dirt.projection import WarpResult

MIN_CELLS = 50   # 잡음 추정에 필요한 최소 관측 칸 수


def _odd(n):
    n = max(3, int(round(n)))
    return n if n % 2 else n + 1


def open_mask(mask, n):
    # type: (np.ndarray, int) -> np.ndarray
    """n×n 열기: n칸보다 가는 선·점을 지우고 나머지 모양은 그대로 (위치 밀림 없음).

    OpenCV MORPH_OPEN은 짝수 크기 커널에서 결과가 1칸 밀리고, 창 바깥을 '있음'으로 봐서 가장자리 선이 남는다.
    그래서 침식·팽창을 기준점을 반대로 두고 따로 하며, 바깥은 '없음'으로 둔다.
    """
    k = np.ones((n, n), np.uint8)
    m = mask.astype(np.uint8)
    e = cv2.erode(m, k, anchor=(0, 0), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return cv2.dilate(e, k, anchor=(n - 1, n - 1), borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)


def detect_window(result, cfg, mask=None):
    # type: (WarpResult, dict, Optional[np.ndarray]) -> CompareResult
    """warp_to_grid 결과(격자 창)에서 주변과 다른 칸. cfg = params["detect"]. mask = 제외 마스크 반영한 사용할 칸.

    반환은 기준 비교(compare_warp)와 같은 CompareResult라서 DirtMap.update_compare를 그대로 쓴다 (offset = 0).
    """
    obs = result.valid if mask is None else (result.valid & mask)
    h, w = obs.shape
    zeros = np.zeros((h, w), np.float32)
    if int(obs.sum()) < MIN_CELLS:
        return CompareResult(zeros, zeros, np.zeros((h, w), bool), np.zeros((h, w), bool), 0.0)

    lab = to_lab(result.patch).astype(np.float32)
    # 관측 안 된 칸(ROI 밖·제외)은 관측 칸 중앙값으로 채워 배경 계산에 끼어들지 않게
    fill = np.median(lab[obs], axis=0)
    lab_f = lab.copy()
    lab_f[~obs] = fill
    k = _odd(cfg["background_kernel"])
    # 창 가장자리는 바닥 중앙값으로 채워 넓힌 뒤 거른다 (OpenCV 기본은 가장자리 복제라, 가장자리에 이음새가 있으면
    # 그 색이 모서리 배경을 차지해 멀쩡한 바닥이 '다름'으로 잡힘)
    pad = k // 2
    padded = cv2.copyMakeBorder(np.clip(lab_f, 0, 255).astype(np.uint8), pad, pad, pad, pad, cv2.BORDER_CONSTANT,
                                value=[float(v) for v in np.clip(fill, 0, 255)])
    bg = np.stack([cv2.medianBlur(np.ascontiguousarray(padded[..., i]), k) for i in range(3)],
                  axis=-1)[pad:pad + h, pad:pad + w].astype(np.float32)
    diff = np.sqrt(((lab - bg) ** 2).sum(axis=-1)).astype(np.float32)
    diff[~obs] = 0.0

    d = diff[obs]
    med = float(np.median(d))
    sigma = 1.4826 * float(np.median(np.abs(d - med)))
    thr_val = max(float(cfg["k"]) * sigma + med, float(cfg["min_thr"]))
    thr = np.full((h, w), thr_val, np.float32)

    hit = obs & (diff > thr_val)
    oc = int(cfg.get("open_cells", 2))
    if oc > 1 and hit.any():
        hit = open_mask(hit, oc) & obs
    return CompareResult(diff, thr, obs, hit, 0.0)
