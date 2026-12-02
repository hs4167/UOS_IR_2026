#!/usr/bin/env python3
"""단순 segNet 정찰: 사진 → segNet '바닥 아님' → LiDAR 제외 빼기 → 오염 → 지도 (floor_dirt/segnet_patrol.py).

기존 run_patrol.py(6단계)와 별도. 결과 형식은 같아서 evaluate.py·serve_results.py를 그대로 쓴다.
결과: <out>/dirt_map.png (지도 위 오염 구역), dirt_regions.json, regions/*.jpg (구역 사진),
      stages/frame_XXXXXX.jpg (단계 4칸: 원본 | LiDAR 제외 | segNet 바닥 아님 | 오염)

사용 예 (젯슨, conda test1001)
  python scripts/segnet_patrol.py --run data/patrol_1 --map maps/classroom.yaml
  python scripts/evaluate.py --results results/patrol_1_seg --truth data/patrol_1/truth.json
  python scripts/serve_results.py      # 브라우저 :8000
"""

import argparse
import datetime
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from floor_dirt.config import REPO_ROOT, load_params  # noqa: E402
from floor_dirt.dataset import FrameDataset  # noqa: E402
from floor_dirt.dirt_map import export_regions  # noqa: E402
from floor_dirt.offline import load_camera  # noqa: E402
from floor_dirt.projection import GridMeta  # noqa: E402
from floor_dirt.segnet_patrol import region_photo, run_frames, stage_image  # noqa: E402
from floor_dirt.viz import MAP_BASE, lidar_background, render_dirt_map, save_png_atomic  # noqa: E402


def export(out, dm, path, grid, ds, H, maps, map_yaml, run, extra):
    from floor_dirt.projection import undistort
    regions, _ = dm.extract_regions()
    index = ds.index_of_frames()
    photos = {}
    for r in regions:
        if r.best_frame < 0 or r.best_frame not in index:
            continue
        f = ds[index[r.best_frame]]
        img = undistort(f.image, maps) if maps is not None else f.image
        crop = region_photo(img, f.pose, H, r, grid)
        if crop is not None:
            rel = os.path.join("regions", "region_{:02d}.jpg".format(r.id))
            os.makedirs(os.path.join(out, "regions"), exist_ok=True)
            cv2.imwrite(os.path.join(out, rel), crop)
            photos[str(r.id)] = rel
    dm.save(out)
    bg = lidar_background(map_yaml, grid)
    draw = dict(background=bg, robot_pose=path[-1] if path else None,
                path_xy=np.array([p[:2] for p in path]) if len(path) > 1 else None, scale=2)
    save_png_atomic(os.path.join(out, "dirt_map.png"), render_dirt_map(dm, regions, **draw))
    save_png_atomic(os.path.join(out, MAP_BASE), render_dirt_map(dm, (), **draw))   # 구역 사각형 없음 (웹에서 골라 그림)
    export_regions(os.path.join(out, "dirt_regions.json"), regions, grid, run=run,
                   extra=dict(extra, frames=len(path), summary=dm.summary(), photos=photos, map_scale=2,
                                         map_base=MAP_BASE))
    return regions


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="정찰 주행 데이터셋 폴더")
    ap.add_argument("--map", required=True, help="LiDAR 지도 yaml (결과를 이 지도 좌표에 올림)")
    ap.add_argument("--out", default=None, help="결과 폴더 (기본 results/<run>_seg)")
    ap.add_argument("--calib-dir", default=os.path.join(REPO_ROOT, "config"))
    ap.add_argument("--stage-every", type=int, default=10, help="단계 4칸 그림을 N장마다 저장 (0 = 안 함)")
    args = ap.parse_args()

    params = load_params()
    H, maps = load_camera(os.path.join(args.calib_dir, "camera_intrinsics.yaml"),
                          os.path.join(args.calib_dir, "floor_homography.yaml"))
    grid = GridMeta.from_lidar_map(args.map, float(params["grid"]["resolution"]))
    ds = FrameDataset(args.run)
    run = os.path.basename(os.path.normpath(args.run))
    out = args.out or os.path.join(REPO_ROOT, "results", run + "_seg")
    os.makedirs(out, exist_ok=True)

    from floor_dirt.masks import SegNetFloor
    exc = params["exclusion"]
    segnet = SegNetFloor(exc.get("segnet_model", "fcn-resnet18-sun-640x512"), exc.get("segnet_floor_keyword", "floor"))
    print("[segnet_patrol] {} {}장 → {} (segNet {}, LiDAR 제외 반경 {} m + 그림자 {} m)".format(
        run, len(ds), out, exc.get("segnet_model"), exc["lidar_radius"], exc.get("lidar_shadow", 0.0)), flush=True)

    t0 = time.monotonic()
    state = {"i": 0}

    def on_frame(f, img, fr):
        state["i"] += 1
        if args.stage_every > 0 and (state["i"] - 1) % args.stage_every == 0:
            os.makedirs(os.path.join(out, "stages"), exist_ok=True)
            txt = "frame {} x {:+.2f} y {:+.2f}".format(f.frame_id, f.pose[0], f.pose[1])
            cv2.imwrite(os.path.join(out, "stages", "frame_{:06d}.jpg".format(f.frame_id)),
                        stage_image(img, fr, f.scan, H, txt), [cv2.IMWRITE_JPEG_QUALITY, 80])
        if state["i"] % 20 == 0 or state["i"] == len(ds):
            print("[segnet_patrol] {}/{} ({:.1f} 장/s)".format(state["i"], len(ds), state["i"] / (time.monotonic() - t0)),
                  flush=True)

    dm, path = run_frames(ds, segnet, H, grid, params, maps=maps, on_frame=on_frame)
    regions = export(out, dm, path, grid, ds, H, maps, args.map, run, {"method": "segnet_simple"})
    with open(os.path.join(out, "run_info.yaml"), "w", encoding="utf-8") as fp:
        yaml.safe_dump({"kind": "patrol", "method": "segnet_simple", "run": args.run, "map": args.map,
                        "frames": len(ds), "regions": len(regions),
                        "created": datetime.datetime.now().isoformat(timespec="seconds"),
                        "params": {"segnet_patrol": params["segnet_patrol"], "exclusion": exc,
                                   "dirt_map": params["dirt_map"]}}, fp, allow_unicode=True, sort_keys=False)
    print("결과: {} (오염 구역 {}개)".format(out, len(regions)))
    for r in regions:
        print("  #{:<2} 중심 ({:.2f}, {:.2f}) m  크기 {:.0f}x{:.0f} cm  확률 {:.2f}".format(
            r.id, r.center[0], r.center[1], r.size[0] * 100, r.size[1] * 100, r.max_p))


if __name__ == "__main__":
    main()
