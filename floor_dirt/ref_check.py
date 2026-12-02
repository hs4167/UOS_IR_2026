"""기준 사진으로 segNet 오탐 거르기. ROS와 무관.

segNet '오염'(바닥 아님) 덩어리 가운데, 기준 주행 때 같은 자리를 찍은 사진과 비교해 **달라진 덩어리만** 남긴다.
바닥 무늬·벽 경계·오래된 얼룩처럼 기준 때도 있던 것은 segNet이 '바닥 아님'으로 봐도 달라진 게 없어 빠진다.

한 장 처리 순서
  1. 기준 주행 사진 중 같은 곳을 본 사진 k장 고르기
     - 카메라가 보는 곳(로봇 앞 view_ahead m 지점)끼리 거리 ≤ max_dist, 방향 차이 ≤ max_yaw_deg, 가까운 순
  2. 기준 사진을 정찰 사진 시점으로 옮기기 (바닥 평면 기준)
     정찰 픽셀 → (H) 로봇 바닥 좌표 → (정찰 위치) 지도 → (기준 위치) 기준 로봇 좌표 → (H⁻¹) 기준 픽셀
     바닥에 놓인 것은 같은 자리에 겹친다. 위치 오차(몇 cm)는 3의 이동 탐색으로 흡수
  3. 픽셀 차이 (판단 영역 ROI만, scale배로 줄여서)
     - Lab 색으로 바꿔 흐리게(blur) 한 뒤, 조명 차이는 '바닥' 픽셀의 차이 중앙값만큼 빼서 맞춤
     - 기준 사진을 ±search_px 픽셀 옮겨 가며 가장 비슷한 값 (위치 어긋남 흡수), 기준 k장 중에서도 가장 비슷한 값
  4. 오염 덩어리마다: 기준 사진에 보이는 픽셀 중 차이 > diff_thr 인 비율 ≥ keep_frac 이면 남김, 아니면 뺌
     기준 사진에 덩어리의 min_valid 미만만 보이면 '확인 불가' → unverified (keep = 남김, drop = 뺌)
"""

import math
from collections import OrderedDict
from typing import Callable, List, NamedTuple, Optional, Sequence

import cv2
import numpy as np

DEFAULTS = {
    "k": 3,
    "view_ahead": 0.32,
    "max_dist": 0.15,
    "max_yaw_deg": 20.0,
    "scale": 0.5,
    "blur": 5,
    "search_px": 6,
    "search_step": 2,
    "diff_thr": 20.0,
    "keep_frac": 0.3,
    "min_valid": 0.5,
    "unverified": "keep",
    "ref_max_dist": 0.8,
}


def pose_matrix(pose):
    # type: (Sequence[float]) -> np.ndarray
    """로봇 좌표 → 지도 좌표 (3×3)."""
    x, y, yaw = (float(v) for v in pose)
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, x], [s, c, y], [0.0, 0.0, 1.0]])


def patrol_to_ref_homography(H, pose_patrol, pose_ref):
    # type: (np.ndarray, Sequence[float], Sequence[float]) -> np.ndarray
    """정찰 사진 픽셀 → 기준 사진 픽셀 (바닥 평면). H: 픽셀 → 로봇 바닥 좌표."""
    H = np.asarray(H, np.float64)
    return np.linalg.inv(H) @ np.linalg.inv(pose_matrix(pose_ref)) @ pose_matrix(pose_patrol) @ H


class RefCheck(NamedTuple):
    change: np.ndarray       # (h, w) float32 기준과의 차이 (Lab 거리). 기준이 안 보이는 곳 nan
    kept: np.ndarray         # (h, w) bool 남긴 오염 (달라짐 + 확인 불가 중 keep)
    removed: np.ndarray      # (h, w) bool 뺀 오염 (기준과 같음)
    unverified: np.ndarray   # (h, w) bool 기준 사진에 충분히 안 보인 오염 덩어리
    ref_view: Optional[np.ndarray]   # (h, w, 3) 가장 가까운 기준 사진을 정찰 시점으로 옮긴 것 (확인 그림용)
    refs: List[int]          # 비교에 쓴 기준 frame_id
    blobs: dict              # {"kept": n, "removed": n, "unverified": n}


class RefChecker:
    """기준 주행 사진들 (위치 + 사진 읽기 함수)로 정찰 사진의 오염 덩어리를 거른다."""

    def __init__(self, poses, frame_ids, get_image, H, cfg=None, cache=12):
        # type: (Sequence[Sequence[float]], Sequence[int], Callable[[int], np.ndarray], np.ndarray, Optional[dict], int) -> None
        """get_image(i): i번째(순서) 기준 사진 (왜곡 보정된 BGR)."""
        self.cfg = dict(DEFAULTS, **(cfg or {}))
        self.poses = np.asarray(poses, np.float64).reshape(-1, 3)
        self.frame_ids = list(frame_ids)
        self.get_image = get_image
        self.H = np.asarray(H, np.float64)
        a = float(self.cfg["view_ahead"])
        self.views = self.poses[:, :2] + a * np.stack([np.cos(self.poses[:, 2]), np.sin(self.poses[:, 2])], axis=1)
        self._cache = OrderedDict()   # type: OrderedDict
        self._cache_n = int(cache)
        self._ref_valid = None
        self.stats = {"kept": 0, "removed": 0, "unverified": 0, "no_ref": 0}

    @classmethod
    def from_dataset(cls, ds, H, cfg=None, maps=None):
        """FrameDataset (기준 주행) → RefChecker. maps: 왜곡 보정 테이블 (정찰과 같게)."""
        from floor_dirt.projection import undistort
        rows = ds._rows

        def get(i):
            img = ds[i].image
            return undistort(img, maps) if maps is not None else img
        return cls([r[2] for r in rows], [r[0] for r in rows], get, H, cfg)

    def __len__(self):
        return len(self.poses)

    # ------------------------------------------------------------ 1. 기준 사진 고르기

    def nearest(self, pose):
        # type: (Sequence[float]) -> List[int]
        """같은 곳을 본 기준 사진 순서 번호 (가까운 순, 최대 k)."""
        if not len(self.poses):
            return []
        x, y, yaw = (float(v) for v in pose)
        a = float(self.cfg["view_ahead"])
        v = np.array([x + a * math.cos(yaw), y + a * math.sin(yaw)])
        d = np.hypot(*(self.views - v).T)
        dyaw = np.abs(np.arctan2(np.sin(self.poses[:, 2] - yaw), np.cos(self.poses[:, 2] - yaw)))
        ok = (d <= float(self.cfg["max_dist"])) & (dyaw <= math.radians(float(self.cfg["max_yaw_deg"])))
        idx = np.nonzero(ok)[0]
        score = d[idx] + 0.1 * dyaw[idx]          # 1 rad ≈ 10 cm
        return [int(i) for i in idx[np.argsort(score)][:int(self.cfg["k"])]]

    def _image(self, i):
        if i in self._cache:
            self._cache.move_to_end(i)
            return self._cache[i]
        img = self.get_image(i)
        self._cache[i] = img
        while len(self._cache) > self._cache_n:
            self._cache.popitem(last=False)
        return img

    def _ref_floor(self, shape):
        """기준 사진에서 바닥 좌표를 믿을 픽셀 (카메라 앞 ref_max_dist 안)."""
        if self._ref_valid is None or self._ref_valid.shape != shape[:2]:
            from floor_dirt.segnet_patrol import pixel_floor
            self._ref_valid = pixel_floor(self.H, shape, float(self.cfg["ref_max_dist"])).valid
        return self._ref_valid

    # ------------------------------------------------------------ 2~4

    def check(self, img, fr, pose):
        # type: (np.ndarray, object, Sequence[float]) -> RefCheck
        """img: 정찰 사진 (왜곡 보정), fr: segnet_patrol.FrameResult, pose: 정찰 사진 위치 (지도)."""
        cfg = self.cfg
        h, w = img.shape[:2]
        change = np.full((h, w), np.nan, np.float32)
        refs = self.nearest(pose)
        ref_view = None
        area = fr.usable
        if refs and area.any():
            vs, us = np.nonzero(area)
            v0, v1, u0, u1 = int(vs.min()), int(vs.max()) + 1, int(us.min()), int(us.max()) + 1
            sc = float(cfg["scale"])
            ch, cw = max(int(round((v1 - v0) * sc)), 1), max(int(round((u1 - u0) * sc)), 1)
            # 줄인 잘라낸 픽셀 → 원래 사진 픽셀
            S = np.array([[(u1 - u0) / float(cw), 0.0, u0], [0.0, (v1 - v0) / float(ch), v0], [0.0, 0.0, 1.0]])
            S[0, 2] += 0.5 * S[0, 0] - 0.5
            S[1, 2] += 0.5 * S[1, 1] - 0.5
            pat_bgr = cv2.resize(img[v0:v1, u0:u1], (cw, ch), interpolation=cv2.INTER_AREA)
            pat = _lab_blur(pat_bgr, cfg)
            pat_out = _grow(_black(pat_bgr), cfg)        # 정찰 사진의 왜곡 보정 테두리(검정) + 흐림이 번진 곳
            floor = cv2.resize((area & ~fr.notfloor)[v0:v1, u0:u1].astype(np.uint8), (cw, ch),
                               interpolation=cv2.INTER_NEAREST).astype(bool)
            best = np.full((ch, cw), np.inf, np.float32)
            for n, i in enumerate(refs):
                ref = self._image(i)
                M = patrol_to_ref_homography(self.H, pose, self.poses[i]) @ S       # 줄인 정찰 픽셀 → 기준 픽셀
                warped = cv2.warpPerspective(ref, M, (cw, ch), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                             borderMode=cv2.BORDER_CONSTANT)
                ok = cv2.warpPerspective(self._ref_floor(ref.shape).astype(np.uint8), M, (cw, ch),
                                         flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT,
                                         borderValue=0).astype(bool)
                if n == 0:
                    Mfull = patrol_to_ref_homography(self.H, pose, self.poses[i])
                    ref_view = cv2.warpPerspective(ref, Mfull, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                                   borderMode=cv2.BORDER_CONSTANT)
                ok &= ~_grow(_black(warped), cfg)                 # 기준 사진의 검정 테두리 (보정·옮기기) 제외
                if not ok.any():
                    continue
                d = _shift_min_diff(pat, _lab_blur(warped, cfg), ok, floor & ~pat_out, cfg)
                d[pat_out] = np.inf
                best = np.minimum(best, d)
            small = np.where(np.isfinite(best), best, np.nan).astype(np.float32)
            change[v0:v1, u0:u1] = cv2.resize(small, (u1 - u0, v1 - v0), interpolation=cv2.INTER_NEAREST)
        else:
            self.stats["no_ref"] += 1
        kept, removed, unver, blobs = _filter_blobs(fr.dirt, change, cfg)
        for k, v in blobs.items():
            self.stats[k] += v
        return RefCheck(change, kept, removed, unver, ref_view, [self.frame_ids[i] for i in refs], blobs)


def _lab_blur(bgr, cfg):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    k = int(cfg.get("blur", 0))
    if k > 1:
        k += (k + 1) % 2
        lab = cv2.GaussianBlur(lab, (k, k), 0)
    return lab


def _black(bgr):
    """왜곡 보정·옮기기로 생긴 빈(검정) 픽셀."""
    return bgr.max(axis=2) < 4


def _grow(mask, cfg):
    """검정 테두리를 흐림 반경만큼 넓힌다 (흐린 값에 검정이 섞인 곳)."""
    r = int(cfg.get("blur", 0)) // 2 + 1
    if not mask.any():
        return mask
    return cv2.dilate(mask.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)).astype(bool)


def _shift_min_diff(pat, ref, ok, floor, cfg):
    # type: (np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict) -> np.ndarray
    """pat과 (조명 맞춘) ref를 ±search_px 옮겨 가며 비교한 최소 Lab 거리. 기준이 안 보이면 inf."""
    both = ok & floor
    off = np.median((pat - ref)[both], axis=0) if both.sum() >= 20 else np.zeros(3, np.float32)
    ref = ref + off.astype(np.float32)
    h, w = ok.shape
    s = int(cfg["search_px"])
    step = max(int(cfg.get("search_step", 1)), 1)
    best = np.full((h, w), np.inf, np.float32)
    for dy in range(-s, s + 1, step):
        for dx in range(-s, s + 1, step):
            # pat(y, x) ↔ ref(y + dy, x + dx)
            ys, ye = max(0, -dy), min(h, h - dy)
            xs, xe = max(0, -dx), min(w, w - dx)
            if ys >= ye or xs >= xe:
                continue
            r = ref[ys + dy:ye + dy, xs + dx:xe + dx]
            v = ok[ys + dy:ye + dy, xs + dx:xe + dx]
            d = np.sqrt(((pat[ys:ye, xs:xe] - r) ** 2).sum(axis=2))
            d[~v] = np.inf
            np.minimum(best[ys:ye, xs:xe], d, out=best[ys:ye, xs:xe])
    return best


def _filter_blobs(dirt, change, cfg):
    """오염 덩어리마다 남길지 판단 → (kept, removed, unverified, 개수)."""
    kept = np.zeros(dirt.shape, bool)
    removed = np.zeros(dirt.shape, bool)
    unver = np.zeros(dirt.shape, bool)
    blobs = {"kept": 0, "removed": 0, "unverified": 0}
    if not dirt.any():
        return kept, removed, unver, blobs
    n, labels = cv2.connectedComponents(dirt.astype(np.uint8), connectivity=8)
    seen = np.isfinite(change)
    thr = float(cfg["diff_thr"])
    keep_unver = str(cfg.get("unverified", "keep")) == "keep"
    for lab in range(1, n):
        m = labels == lab
        vis = m & seen
        if vis.sum() < float(cfg["min_valid"]) * m.sum():
            unver |= m
            blobs["unverified"] += 1
            (kept if keep_unver else removed)[m] = True
            continue
        if (change[vis] > thr).mean() >= float(cfg["keep_frac"]):
            kept |= m
            blobs["kept"] += 1
        else:
            removed |= m
            blobs["removed"] += 1
    return kept, removed, unver, blobs
