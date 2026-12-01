#!/usr/bin/env python3
"""정찰 처리 단계를 프레임별 그림으로 확인한다 (원본 → segNet → detectNet → LiDAR 제외 → 위에서 본 격자 → 판단).

프레임마다 6칸 그림 1장 (results/<run>/inspect/frame_XXXXXX.jpg) + 단계별 숫자 stats.csv + 한눈에 보는 index.html.
정찰 처리(run_patrol.py)와 같은 설정·같은 함수를 쓴다. 지도 누적은 하지 않는다 (사진 한 장 단위 확인).

사용 예 (젯슨, conda test1001)
  python scripts/inspect_frames.py --run data/patrol_1 --map maps/classroom.yaml                  # 고르게 20장
  python scripts/inspect_frames.py --run data/patrol_1 --map maps/classroom.yaml --frames 0 50 120
  python scripts/inspect_frames.py --run data/patrol_1 --map maps/classroom.yaml --method anomaly --no-dnn   # segNet 없이
  python -m http.server 8001 --directory results/patrol_1/inspect                                   # 브라우저 :8001
"""

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2  # noqa: E402

from floor_dirt.config import REPO_ROOT, load_params  # noqa: E402
from floor_dirt.dataset import FrameDataset  # noqa: E402
from floor_dirt.floor_grid import FloorGrid  # noqa: E402
from floor_dirt.inspect_stages import inspect_frame  # noqa: E402
from floor_dirt.masks import ImageExcluder  # noqa: E402
from floor_dirt.offline import load_camera, prepare_params  # noqa: E402
from floor_dirt.projection import GridMeta  # noqa: E402

COLUMNS = ["frame", "pose", "detections", "roi_cells", "image_excluded_pct", "lidar_excluded_pct", "used_pct",
           "observed_cells", "hit_cells", "thr", "diff_median"]


def write_index(out, rows, title):
    lines = ["<!doctype html><meta charset='utf-8'><title>{}</title>".format(title),
             "<style>body{font-family:sans-serif;background:#222;color:#ddd;margin:16px}"
             "img{max-width:100%;border:1px solid #444}table{border-collapse:collapse;margin:8px 0}"
             "td,th{border:1px solid #555;padding:2px 8px;text-align:right}</style>",
             "<h2>{}</h2>".format(title),
             "<p>1 원본+ROI · 2 segNet (초록 바닥/빨강 바닥 아님) · 3 detectNet 상자 · 4 LiDAR 제외(자홍) · "
             "5 위에서 본 격자 (빨강 이미지 제외, 자홍 LiDAR 제외, 어둠 ROI 밖) · 6 차이 지도 (노랑 테두리 = 오염 판단)</p>",
             "<table><tr>" + "".join("<th>{}</th>".format(c) for c in COLUMNS) + "</tr>"]
    for r in rows:
        lines.append("<tr>" + "".join("<td><a href='#f{0}'>{1}</a></td>".format(r["frame"], r.get(c, "")) if c == "frame"
                                      else "<td>{}</td>".format(r.get(c, "")) for c in COLUMNS) + "</tr>")
    lines.append("</table>")
    for r in rows:
        lines.append("<h3 id='f{0}'>frame {0}</h3><img src='frame_{0:06d}.jpg'>".format(r["frame"]))
    with open(os.path.join(out, "index.html"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="정찰(또는 기준) 주행 데이터셋 폴더")
    ap.add_argument("--map", required=True, help="LiDAR 지도 yaml (격자)")
    ap.add_argument("--frames", type=int, nargs="*", default=None, help="볼 frame 번호들 (없으면 고르게 --count장)")
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--method", choices=["segnet", "anomaly", "reference"], default=None, help="판단 방식 (기본 params)")
    ap.add_argument("--reference", default=None, help="기준 폴더 (--method reference일 때)")
    ap.add_argument("--calib-dir", default=os.path.join(REPO_ROOT, "config"))
    ap.add_argument("--no-dnn", action="store_true", help="segNet·detectNet 끄기")
    ap.add_argument("--out", default=None, help="저장 폴더 (기본 results/<run>/inspect[_nodnn])")
    args = ap.parse_args()

    params = prepare_params(load_params(), args.no_dnn)
    if args.method:
        params["detect"] = dict(params.get("detect", {}), method=args.method)
    if params["detect"]["method"] == "segnet" and not params["exclusion"].get("use_segnet"):
        raise SystemExit("segnet 방식은 segNet이 필요합니다 (--no-dnn을 빼거나 --method anomaly)")
    reference = FloorGrid.load(args.reference) if args.reference else None
    if params["detect"]["method"] == "reference" and reference is None:
        raise SystemExit("--method reference에는 --reference가 필요합니다")
    H, maps = load_camera(os.path.join(args.calib_dir, "camera_intrinsics.yaml"),
                          os.path.join(args.calib_dir, "floor_homography.yaml"))
    grid = reference.grid if reference is not None else GridMeta.from_lidar_map(args.map, float(params["grid"]["resolution"]))
    ds = FrameDataset(args.run)
    index = ds.index_of_frames()
    if args.frames:
        missing = [f for f in args.frames if f not in index]
        if missing:
            raise SystemExit("데이터셋에 없는 frame: {}".format(missing))
        picks = [index[f] for f in args.frames]
    else:
        n = min(args.count, len(ds))
        picks = sorted(set(int(round(i * (len(ds) - 1) / max(n - 1, 1))) for i in range(n)))

    run_name = os.path.basename(os.path.normpath(args.run))
    out = args.out or os.path.join(REPO_ROOT, "results", run_name, "inspect" + ("_nodnn" if args.no_dnn else ""))
    os.makedirs(out, exist_ok=True)
    excluder = ImageExcluder(params["exclusion"])
    print("[inspect] {} | 방식 {} | segNet {} detectNet {} | {}장 → {}".format(
        run_name, params["detect"]["method"], params["exclusion"]["use_segnet"], params["exclusion"]["use_detectnet"],
        len(picks), out), flush=True)
    rows = []
    for i in picks:
        f = ds[i]
        img, st = inspect_frame(f, params, H, grid, excluder, maps=maps, reference=reference)
        cv2.imwrite(os.path.join(out, "frame_{:06d}.jpg".format(f.frame_id)), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        rows.append(st)
        print("  frame {:>5}  ROI {:>5}칸  이미지 제외 {:>5}%  LiDAR 제외 {:>5}%  사용 {:>5}%  hit {:>4}칸  thr {}".format(
            st["frame"], st.get("roi_cells", 0), st.get("image_excluded_pct", "-"), st.get("lidar_excluded_pct", "-"),
            st.get("used_pct", "-"), st.get("hit_cells", "-"), st.get("thr", "-")), flush=True)
    with open(os.path.join(out, "stats.csv"), "w", newline="", encoding="utf-8") as fp:
        wr = csv.DictWriter(fp, fieldnames=COLUMNS + ["method"], extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow(r)
    write_index(out, rows, "{} — {}".format(run_name, params["detect"]["method"]))
    print("[inspect] 저장: {}/index.html (python -m http.server 8001 --directory {})".format(out, out))


if __name__ == "__main__":
    main()
