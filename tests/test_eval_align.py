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


def test_truth_from_start_pose_converted_to_map(tmp_path):
    """정찰을 지도 기준 (0.05, -0.03, −5°)에서 시작, 정답은 그 출발 자세 기준으로 잼 → start로 바꾸면 모두 맞음."""
    import json
    import os

    from floor_dirt.dirt_map import export_regions
    from floor_dirt.offline import evaluate_results, start_pose_of_run, truth_to_map
    from floor_dirt.projection import GridMeta, map_to_robot

    sp = (0.05, -0.03, math.radians(-5.0))
    map_pts = np.array([[it["x"], it["y"]] for it in TRUTH])          # 실제 색종이 자리 (지도)
    start_pts = map_to_robot(sp, map_pts)                             # 줄자로 잰 값 (출발 자세 기준)
    run = tmp_path / "data" / "patrol"
    run.mkdir(parents=True)
    with open(run / "poses.csv", "w") as f:
        f.write("frame_id,stamp,x,y,yaw\n")
        for i in range(8):
            f.write("{},{},{},{},{}\n".format(i, i * 0.2, sp[0] + (0.2 if i >= 6 else 0), sp[1], sp[2]))
    res = tmp_path / "results"
    export_regions(str(res / "dirt_regions.json"), _regions([tuple(p) for p in map_pts]),
                   GridMeta(0.01, -1, -1, 300, 300))
    with open(res / "run_info.yaml", "w") as f:
        f.write("run: {}\n".format(run))
    truth = {"match_radius": 0.05, "items": [dict(it, x=float(p[0]), y=float(p[1])) for it, p in zip(TRUTH, start_pts)]}
    tp = str(tmp_path / "truth.json")
    json.dump(truth, open(tp, "w"))

    assert np.allclose(start_pose_of_run(str(run)), sp, atol=1e-9)          # 앞 5장 중앙값 (6장째부터 움직임)
    assert evaluate_results(str(res), tp)["found"] < 5                       # 기본(map): 기준이 달라 일부 놓침
    ev = evaluate_results(str(res), tp, truth_origin="start")
    assert ev["found"] == 5 and ev["error_max_m"] < 1e-3
    assert abs(ev["truth_origin"]["start_yaw_deg"] + 5.0) < 1e-6
    back = truth_to_map(truth["items"], sp)
    assert abs(back[0]["x"] - TRUTH[0]["x"]) < 1e-3 and "x_start" in back[0]
    truth["origin"] = "start"                                                # truth.json에 적어도 됨
    json.dump(truth, open(tp, "w"))
    assert evaluate_results(str(res), tp)["found"] == 5
