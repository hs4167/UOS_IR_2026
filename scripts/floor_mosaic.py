#!/usr/bin/env python3
"""이미 만든 정찰 결과에 바닥 사진 모자이크(floor_mosaic.png) 추가 (floor_dirt/mosaic.py).

segnet_patrol.py는 결과를 만들 때 모자이크도 함께 저장한다. 그 전에 만든 결과에 붙일 때 이 스크립트를 쓴다.
녹화 폴더와 지도는 결과 폴더의 run_info.yaml에서 읽는다.

사용 예 (젯슨, conda test1001)
  python scripts/floor_mosaic.py --results results/M_4_pat_seg
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from floor_dirt.config import REPO_ROOT, load_params  # noqa: E402
from floor_dirt.dataset import FrameDataset  # noqa: E402
from floor_dirt.mosaic import build_mosaic  # noqa: E402
from floor_dirt.offline import load_camera  # noqa: E402
from floor_dirt.projection import GridMeta  # noqa: E402


def _find(path):
    for p in (path, os.path.join(REPO_ROOT, path)):
        if os.path.exists(p):
            return p
    raise SystemExit("찾을 수 없습니다: {}".format(path))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="정찰 결과 폴더 (dirt_map.npz, run_info.yaml)")
    ap.add_argument("--run", default=None, help="정찰 녹화 폴더 (기본: run_info.yaml의 run)")
    ap.add_argument("--calib-dir", default=os.path.join(REPO_ROOT, "config"))
    args = ap.parse_args()

    params = load_params()
    with open(os.path.join(args.results, "run_info.yaml"), "r", encoding="utf-8") as f:
        info = yaml.safe_load(f) or {}
    run = _find(args.run or info.get("run") or "")
    with np.load(os.path.join(args.results, "dirt_map.npz")) as z:
        g = z["grid"]
    grid = GridMeta(float(g[0]), float(g[1]), float(g[2]), int(g[3]), int(g[4]))
    H, maps = load_camera(os.path.join(args.calib_dir, "camera_intrinsics.yaml"),
                          os.path.join(args.calib_dir, "floor_homography.yaml"))
    ds = FrameDataset(run)
    t0 = time.monotonic()
    m = build_mosaic(ds, H, grid, params["roi"], maps, float(params.get("viz", {}).get("mosaic_resolution", 0.005)),
                     results_dir=args.results)
    seen = np.isfinite(m.score).mean()
    print("바닥 사진 모자이크: {} ({}장, {:.0f}초, 격자 {:.1f} mm, 찍힌 칸 {:.0%})".format(
        os.path.join(args.results, "floor_mosaic.png"), m.frames, time.monotonic() - t0, m.grid.resolution * 1000, seen))


if __name__ == "__main__":
    main()
