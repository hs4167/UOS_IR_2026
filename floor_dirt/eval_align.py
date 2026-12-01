"""평가 보조: 정답 좌표와 검출 구역이 '전체적으로' 어긋났는지 찾는다 (원인 찾기용, 성능 수치 아님). ROS와 무관.

오염은 잘 보이는데 평가에서 하나도 안 맞을 때, 원인이
  - 정답을 잰 기준 차이 (원점·축 방향, 몸체 앞면 기준 등)나 출발 자세 차이 → 모든 점이 같은 이동·회전으로 어긋남
  - 주행 중 위치 오차·구역 중심 오차 → 점마다 제각각
인지 가른다. 정답 점들을 한 번의 이동+회전(필요하면 좌우 뒤집기)으로 옮겨 검출 구역에 가장 잘 겹치는 값을 찾고,
그 값과 옮긴 뒤 남는 오차를 보고한다. 회전은 지도 원점(= 출발점) 기준이다.
"""

import math
from typing import List, Optional

import numpy as np


def fit_rigid(src, dst):
    # type: (np.ndarray, np.ndarray) -> tuple
    """dst ≈ R(th) src + t 최소제곱 (2D). (th [rad], t (2,))."""
    cs, cd = src.mean(axis=0), dst.mean(axis=0)
    a, b = src - cs, dst - cd
    th = math.atan2(float((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum()), float((a * b).sum()))
    c, s = math.cos(th), math.sin(th)
    t = cd - np.array([c * cs[0] - s * cs[1], s * cs[0] + c * cs[1]])
    return th, t


def apply(th, t, pts):
    c, s = math.cos(th), math.sin(th)
    return np.stack([c * pts[:, 0] - s * pts[:, 1] + t[0], s * pts[:, 0] + c * pts[:, 1] + t[1]], axis=1)


def _pairs(a, b, max_d):
    """a 각 점과 가장 가까운 b (한 b는 한 번만, 가까운 것부터). [(i, j, d)]."""
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    cand = sorted((float(d[i, j]), i, j) for i in range(len(a)) for j in range(len(b)) if d[i, j] <= max_d)
    used_i, used_j, out = set(), set(), []
    for dist, i, j in cand:
        if i in used_i or j in used_j:
            continue
        used_i.add(i)
        used_j.add(j)
        out.append((i, j, dist))
    return out


def _icp(T, R, th, t, max_d, iters=30):
    pairs = []
    for _ in range(iters):
        pairs = _pairs(apply(th, t, T), R, max_d)
        if len(pairs) >= 2:
            th2, t2 = fit_rigid(T[[p[0] for p in pairs]], R[[p[1] for p in pairs]])
        elif len(pairs) == 1:
            i, j, _ = pairs[0]
            th2 = th
            t2 = R[j] - apply(th, np.zeros(2), T[i:i + 1])[0]
        else:
            break
        if abs(th2 - th) < 1e-6 and np.allclose(t2, t, atol=1e-6):
            th, t = th2, t2
            break
        th, t = th2, t2
    return th, t, _pairs(apply(th, t, T), R, max_d)


def alignment_check(region_centers, truth_items, match_radius=0.05, search=1.0):
    # type: (List[tuple], List[dict], float, float) -> Optional[dict]
    """정답 전체를 이동·회전(·좌우 뒤집기)해 검출 구역에 맞춰 본 결과. 정답이나 구역이 없으면 None.

    search [m]: 이 거리 안의 구역만 짝 후보 (정답 i ↔ 구역 j 모든 조합에서 출발해 가장 많이 겹치는 것을 고른다).
    """
    if not truth_items or not region_centers:
        return None
    T0 = np.array([[float(t["x"]), float(t["y"])] for t in truth_items])
    R = np.array([[float(c[0]), float(c[1])] for c in region_centers])
    best = None
    for mirrored in (False, True):
        T = T0 * np.array([1.0, -1.0]) if mirrored else T0
        for i in range(len(T)):
            for j in range(len(R)):
                t0 = R[j] - T[i]
                if np.linalg.norm(t0) > search:
                    continue
                th, t, pairs = _icp(T, R, 0.0, t0, match_radius * 2)
                res = apply(th, t, T)
                inl = [p for p in pairs if p[2] <= match_radius]
                score = (len(inl), -(np.mean([p[2] for p in inl]) if inl else 9.0), not mirrored)
                if best is None or score > best[0]:
                    best = (score, mirrored, th, t, pairs, res)
    if best is None:
        return None
    _, mirrored, th, t, pairs, res = best
    n = len(truth_items)
    per = []
    for k, it in enumerate(truth_items):
        m = [p for p in pairs if p[0] == k]
        per.append({"name": it.get("name", "item{}".format(k)),
                    "residual_m": round(m[0][2], 4) if m else None,
                    "region_index": int(m[0][1]) if m else None})
    found = sum(1 for p in per if p["residual_m"] is not None and p["residual_m"] <= match_radius)
    out = {
        "mirrored_y": bool(mirrored),
        "rotation_deg": round(math.degrees(th), 2),
        "translation_m": [round(float(t[0]), 4), round(float(t[1]), 4)],
        "found_after": found, "truth": n,
        "residual_mean_m": round(float(np.mean([p["residual_m"] for p in per if p["residual_m"] is not None])), 4)
        if any(p["residual_m"] is not None for p in per) else None,
        "items": per,
        "reliable": found >= max(2, int(math.ceil(n / 2.0))),
    }
    out["hints"] = hints(out, match_radius)
    return out


def hints(a, match_radius=0.05):
    # type: (dict, float) -> List[str]
    """보정 값으로 짐작되는 원인 (한국어 문장)."""
    h = []
    if not a["reliable"]:
        h.append("이동·회전으로 맞춰도 겹치는 정답이 절반 미만입니다 → 전체 어긋남이 아니라 점마다 다르게 어긋나거나, "
                 "검출 구역 자체가 정답 근처에 없습니다")
        return h
    tx, ty = a["translation_m"]
    if a["mirrored_y"]:
        h.append("좌우(y) 부호를 뒤집어야 맞습니다 → 정답 y를 '왼쪽 +'가 아니라 반대로 잰 것으로 보입니다")
    if abs(a["rotation_deg"]) >= 2.0:
        h.append("{:+.1f}° 회전이 필요합니다 → 출발 방향이 SLAM 때와 다르거나, 정답을 잰 축이 로봇 방향과 틀어졌습니다"
                 .format(a["rotation_deg"]))
    if abs(tx - 0.064) <= 0.02 and abs(ty) <= 0.02:
        h.append("x로 약 6.4 cm 차이 → 정답 x를 바퀴 축이 아니라 몸체 앞면에서 잰 것으로 보입니다")
    elif math.hypot(tx, ty) >= 0.03:
        h.append("전체가 x {:+.1f} cm, y {:+.1f} cm 밀려 있습니다 → 출발 위치(원점)가 SLAM 출발점과 다르거나 "
                 "정답 원점이 다릅니다".format(tx * 100, ty * 100))
    if a["residual_mean_m"] is not None and a["residual_mean_m"] <= match_radius / 2:
        h.append("보정 뒤 남는 오차 평균 {:.1f} cm → 위 기준 차이만 고치면 대부분 맞습니다".format(a["residual_mean_m"] * 100))
    elif a["residual_mean_m"] is not None:
        h.append("보정 뒤에도 평균 {:.1f} cm 남습니다 → 주행 중 위치 오차·구역 중심 오차도 있습니다"
                 .format(a["residual_mean_m"] * 100))
    if not h:
        h.append("전체적인 어긋남은 거의 없습니다")
    return h
