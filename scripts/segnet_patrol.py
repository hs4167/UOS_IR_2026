#!/usr/bin/env python3
"""단순 segNet 정찰: 사진 → segNet '바닥 아님' → LiDAR 제외 빼기 → 오염 → 지도 (floor_dirt/segnet_patrol.py).

기존 run_patrol.py(6단계)와 별도. 결과 형식은 같아서 evaluate.py·serve_results.py를 그대로 쓴다.
결과: <out>/dirt_map.png (지도 위 오염 구역), dirt_regions.json, regions/*.jpg (구역 사진),
      floor_mosaic.png (정찰 사진들을 지도에 이어 붙인 바닥 사진, 웹 지도 바탕),
      stages/frame_XXXXXX.jpg (단계 4칸: 원본 | LiDAR 제외 | segNet 바닥 아님 | 오염)

--reference <기준 녹화 폴더>를 주면 오염 덩어리 중 기준 사진과 달라진 것만 남긴다 (floor_dirt/ref_check.py).
  단계 그림이 6칸이 된다: 위 원본 | LiDAR 제외 | segNet / 아래 옮긴 기준 사진 | 차이 | 오염(남김 노랑·뺌 파랑·확인 불가 주황)
  결과 폴더 기본 이름: results/<run>_segref

사용 예 (젯슨, conda test1001)
  python scripts/segnet_patrol.py --run data/patrol_1 --map maps/classroom.yaml
  python scripts/segnet_patrol.py --run data/patrol_1 --map maps/classroom.yaml --reference data/reference_1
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
from floor_dirt.viz import lidar_background, render_dirt_map, save_png_atomic  # noqa: E402


def export(out, dm, path, grid, ds, H, maps, map_yaml, run, extra):
    from floor_dirt.projection import undistort
    regions, labels = dm.extract_regions()
    index = ds.index_of_frames()
    photos = {}
    for r in regions:
        if r.best_frame < 0 or r.best_frame not in index:
            continue
        f = ds[index[r.best_frame]]
        img = undistort(f.image, maps) if maps is not None else f.image
        crop = region_photo(img, f.pose, H, r, grid, cells=np.argwhere(labels == r.id))   # 예측 칸 = 빨강
        if crop is not None:
            rel = os.path.join("regions", "region_{:02d}.jpg".format(r.id))
            os.makedirs(os.path.join(out, "regions"), exist_ok=True)
            cv2.imwrite(os.path.join(out, rel), crop)
            photos[str(r.id)] = rel
    dm.save(out)
    bg = lidar_background(map_yaml, grid)
    img = render_dirt_map(dm, regions, background=bg, robot_pose=path[-1] if path else None,
                          path_xy=np.array([p[:2] for p in path]) if len(path) > 1 else None, scale=2)
    save_png_atomic(os.path.join(out, "dirt_map.png"), img)
    export_regions(os.path.join(out, "dirt_regions.json"), regions, grid, run=run,
                   extra=dict(extra, frames=len(path), summary=dm.summary(), photos=photos, map_scale=2))
    return regions


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="정찰 주행 데이터셋 폴더")
    ap.add_argument("--map", required=True, help="LiDAR 지도 yaml (결과를 이 지도 좌표에 올림)")
    ap.add_argument("--out", default=None, help="결과 폴더 (기본 results/<run>_seg, --reference면 <run>_segref)")
    ap.add_argument("--reference", default=None, help="기준 주행 녹화 폴더 (같은 지도 위치). 주면 기준과 달라진 오염만 남김")
    ap.add_argument("--calib-dir", default=os.path.join(REPO_ROOT, "config"))
    ap.add_argument("--stage-every", type=int, default=10, help="단계 4칸 그림을 N장마다 저장 (0 = 안 함)")
    args = ap.parse_args()

    params = load_params()
    H, maps = load_camera(os.path.join(args.calib_dir, "camera_intrinsics.yaml"),
                          os.path.join(args.calib_dir, "floor_homography.yaml"))
    grid = GridMeta.from_lidar_map(args.map, float(params["grid"]["resolution"]))
    ds = FrameDataset(args.run)
    run = os.path.basename(os.path.normpath(args.run))
    out = args.out or os.path.join(REPO_ROOT, "results", run + ("_segref" if args.reference else "_seg"))
    os.makedirs(out, exist_ok=True)

    from floor_dirt.masks import SegNetFloor
    exc = params["exclusion"]
    segnet = SegNetFloor(exc.get("segnet_model", "fcn-resnet18-sun-640x512"), exc.get("segnet_floor_keyword", "floor"))
    print("[segnet_patrol] {} {}장 → {} (segNet {}, LiDAR 제외 반경 {} m + 그림자 {} m)".format(
        run, len(ds), out, exc.get("segnet_model"), exc["lidar_radius"], exc.get("lidar_shadow", 0.0)), flush=True)

    checker = None
    rcfg = dict(params["segnet_patrol"].get("reference_check") or {})
    if args.reference:
        from floor_dirt.ref_check import RefChecker
        checker = RefChecker.from_dataset(FrameDataset(args.reference), H, rcfg, maps)
        print("[segnet_patrol] 기준 사진 비교: {} {}장 (같은 곳 {} m·{}° 안, 차이 > {}인 픽셀 {} 이상이면 남김)".format(
            args.reference, len(checker), checker.cfg["max_dist"], checker.cfg["max_yaw_deg"],
            checker.cfg["diff_thr"], checker.cfg["keep_frac"]), flush=True)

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

    dm, path = run_frames(ds, segnet, H, grid, params, maps=maps, on_frame=on_frame, ref_checker=checker)
    method = "segnet_reference" if checker else "segnet_simple"
    extra = {"method": method}
    if checker:
        extra["reference"] = {"run": args.reference, "blobs": dict(checker.stats)}
        print("[segnet_patrol] 기준 비교 덩어리: 남김 {kept}, 뺌 {removed}, 확인 불가 {unverified} "
              "(같은 곳 기준 사진 없는 프레임 {no_ref})".format(**checker.stats), flush=True)
    regions = export(out, dm, path, grid, ds, H, maps, args.map, run, extra)
    from floor_dirt.mosaic import build_mosaic
    t1 = time.monotonic()
    build_mosaic(ds, H, grid, params["roi"], maps, float(params.get("viz", {}).get("mosaic_resolution", 0.005)),
                 results_dir=out)
    print("[segnet_patrol] 바닥 사진 모자이크 {:.0f}초".format(time.monotonic() - t1), flush=True)
    with open(os.path.join(out, "run_info.yaml"), "w", encoding="utf-8") as fp:
        yaml.safe_dump({"kind": "patrol", "method": method, "run": args.run, "map": args.map,
                        "reference": args.reference,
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
