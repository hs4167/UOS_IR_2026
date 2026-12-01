"""평가 보조: 정답과 검출 구역의 전체 어긋남 찾기."""

import math

import numpy as np

from floor_dirt.dirt_map import Region
from floor_dirt.eval_align import alignment_check, apply, fit_rigid
from floor_dirt.offline import evaluate, evaluation_markdown

TRUTH = [{"name": "a", "x": 0.40, "y": 0.20}, {"name": "b", "x": 0.80, "y": -0.10},
         {"name": "c", "x": 1.20, "y": 0.35}, {"name": "d", "x": 0.60, "y": 0.55}, {"name": "e", "x": 1.00, "y": -0.30}]


def _centers(th_deg=0.0, t=(0.0, 0.0), mirror=False, noise=0.0, extra=()):
    T = np.array([[it["x"], it["y"]] for it in TRUTH])
    if mirror:
        T = T * [1, -1]
    P = apply(math.radians(th_deg), np.array(t), T)
    P = P + np.random.RandomState(0).normal(0, noise, P.shape)
    return [tuple(p) for p in P] + list(extra)


def _regions(centers):
    return [Region(i + 1, c, (0.05, 0.05), 0.0025, (0, 0, 1, 1), 25, 0.9, 0.95, 0) for i, c in enumerate(centers)]


def test_fit_rigid_recovers_transform():
    src = np.random.RandomState(1).uniform(-1, 1, (6, 2))
    dst = apply(0.1, np.array([0.05, -0.02]), src)
    th, t = fit_rigid(src, dst)
    assert abs(th - 0.1) < 1e-9 and np.allclose(t, [0.05, -0.02])


def test_body_front_offset_detected():
    """정답 x를 몸체 앞면에서 재면 검출이 정답보다 6.4 cm 앞 → 평가 0개, 보정하면 전부."""
    centers = _centers(t=(0.064, 0.0), noise=0.005, extra=[(0.2, -0.5), (1.4, 0.6)])
    ev = evaluate(_regions(centers), TRUTH, 0.05)
    assert ev["found"] == 0
    a = alignment_check(centers, TRUTH, 0.05)
    assert a["reliable"] and a["found_after"] == 5 and not a["mirrored_y"]
    assert abs(a["translation_m"][0] - 0.064) < 0.01
    assert any("몸체 앞면" in h for h in a["hints"])


def test_rotation_and_shift_detected():
    centers = _centers(th_deg=4.0, t=(0.03, -0.04), noise=0.004)
    a = alignment_check(centers, TRUTH, 0.05)
    assert a["reliable"] and abs(a["rotation_deg"] - 4.0) < 0.7 and a["residual_mean_m"] < 0.01
    assert any("회전" in h for h in a["hints"]) and any("밀려" in h for h in a["hints"])


def test_mirrored_y_detected():
    a = alignment_check(_centers(mirror=True, noise=0.003), TRUTH, 0.05)
    assert a["reliable"] and a["mirrored_y"] and any("부호" in h for h in a["hints"])


def test_scattered_errors_not_reliable():
    rng = np.random.RandomState(2)
    centers = [(it["x"] + rng.uniform(-0.2, 0.2), it["y"] + rng.uniform(-0.2, 0.2)) for it in TRUTH]
    a = alignment_check(centers, TRUTH, 0.05)
    assert a is not None and a["found_after"] <= 3


def test_markdown_has_nearest_and_alignment():
    centers = _centers(t=(0.064, 0.0))
    ev = evaluate(_regions(centers), TRUTH, 0.05)
    ev["alignment"] = alignment_check(centers, TRUTH, 0.05)
    md = evaluation_markdown(ev)
    assert "가장 가까운 검출 구역" in md and "+6.4" in md and "전체 어긋남 확인" in md
    assert alignment_check([], TRUTH) is None
