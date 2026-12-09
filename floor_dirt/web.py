"""결과 웹 페이지 (표준 라이브러리 http.server만 사용). scripts/serve_results.py가 실행한다.

  /                         보기 페이지 (주행 선택, 결과 지도, 구역 표, 요약, 평가, 처리 시간)
  /api/runs                 results/ 아래 정찰 결과 목록
  /api/run/<run>            한 주행의 요약 (dirt_regions.json + evaluation.json + timing 중앙값)
  /api/cells/<run>          구역별 오염 의심 칸 목록 (dirt_map.npz에서 다시 묶음)
  /map/<run>.png            흰 바탕 LiDAR 지도 (벽만 회색, 격자 1칸 = 1픽셀, 위쪽 = +y)
  /files/<run>/<경로>       결과 파일 (regions/*.jpg, floor_mosaic.png …)

오염 지도는 흰 바탕 지도 위에 바닥 사진 모자이크(floor_mosaic.png, 있으면)를 깔고,
목록에서 고른 구역의 의심 칸만 브라우저가 빨갛게 칠한다.
지도와 칸은 결과 폴더의 dirt_map.npz와 run_info.yaml(지도 경로, dirt_map 설정)로 그때그때 만든다
→ 예전 결과도 다시 처리하지 않고 볼 수 있다.

읽기 전용이며 results/ 폴더 밖의 파일은 내주지 않는다. 새로고침은 버튼으로만 한다.
"""

import csv
import json
import mimetypes
import os
import statistics
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote


def list_runs(root):
    """정찰 결과(dirt_regions.json이 있는 폴더) 목록, 최근 것부터."""
    runs = []
    if not os.path.isdir(root):
        return runs
    for name in os.listdir(root):
        d = os.path.join(root, name)
        j = os.path.join(d, "dirt_regions.json")
        if os.path.isfile(j):
            try:
                with open(j, "r", encoding="utf-8") as f:
                    n = json.load(f).get("n_regions")
            except (OSError, ValueError):
                n = None
            runs.append({"name": name, "mtime": os.path.getmtime(j), "n_regions": n,
                         "evaluated": os.path.isfile(os.path.join(d, "evaluation.json"))})
    runs.sort(key=lambda r: -r["mtime"])
    return runs


def timing_medians(path):
    """timing.csv → 단계별 중앙값 [ms]."""
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    out = {}
    for k in rows[0]:
        if k == "frame_id":
            continue
        vals = []
        for r in rows:
            try:
                vals.append(float(r[k]))
            except (TypeError, ValueError):
                pass
        if vals:
            out[k[:-3] if k.endswith("_ms") else k] = round(statistics.median(vals), 2)
    out["frames"] = len(rows)
    return out


def run_summary(root, run):
    d = os.path.join(root, run)
    with open(os.path.join(d, "dirt_regions.json"), "r", encoding="utf-8") as f:
        data = json.load(f)
    ev = os.path.join(d, "evaluation.json")
    if os.path.isfile(ev):
        with open(ev, "r", encoding="utf-8") as f:
            data["evaluation"] = json.load(f)
    data["timing"] = timing_medians(os.path.join(d, "timing.csv"))
    mos = os.path.join(d, "floor_mosaic.png")
    data["mosaic_mtime"] = os.path.getmtime(mos) if os.path.isfile(mos) else None
    rv = os.path.join(d, "revisit.json")
    if os.path.isfile(rv):
        with open(rv, "r", encoding="utf-8") as f:
            data["revisit"] = json.load(f)
    from floor_dirt.tegralog import summarize_file
    data["resources"] = summarize_file(os.path.join(d, "tegrastats.log")) if os.path.isfile(
        os.path.join(d, "tegrastats.log")) else None
    return data


def _run_info(d):
    import yaml
    p = os.path.join(d, "run_info.yaml")
    if not os.path.isfile(p):
        return {}
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _find(path, base_dirs):
    """상대 경로면 base_dirs 순서로 찾는다. 없으면 None."""
    if not path:
        return None
    if os.path.isabs(path):
        return path if os.path.isfile(path) else None
    for b in base_dirs:
        p = os.path.join(b, path)
        if os.path.isfile(p):
            return p
    return None


def _dirt_cfg(info):
    from floor_dirt.config import load_params
    cfg = dict(load_params()["dirt_map"])
    cfg.update((info.get("params") or {}).get("dirt_map") or {})   # 처리할 때 쓴 설정 우선
    return cfg


def region_cells(d):
    """결과 폴더 → {"grid": {...}, "cells": {구역 번호: [[row, col], ...]}, "warning": str 또는 None}.

    dirt_map.npz에서 의심 칸을 다시 묶고, 번호는 dirt_regions.json의 구역 중심과 맞춰 붙인다
    (설정이 바뀌어 묶음이 달라지면 가장 가까운 중심을 쓰고 warning을 남긴다).
    """
    import numpy as np
    from floor_dirt.dirt_map import DirtMap
    dm = DirtMap.load(d, _dirt_cfg(_run_info(d)))
    regions, labels = dm.extract_regions()
    with open(os.path.join(d, "dirt_regions.json"), "r", encoding="utf-8") as f:
        saved = json.load(f).get("regions", [])
    cells, warn = {}, None
    for reg in regions:
        dist = [(((s["center"][0] - reg.center[0]) ** 2 + (s["center"][1] - reg.center[1]) ** 2) ** 0.5, s["id"])
                for s in saved]
        if not dist:
            break
        dmin, sid = min(dist)
        if dmin > 1e-3:
            warn = "dirt_map.npz에서 다시 묶은 구역이 dirt_regions.json과 다릅니다 (가장 가까운 번호로 표시)"
        rr, cc = np.nonzero(labels == reg.id)
        cells.setdefault(str(sid), []).extend([int(r), int(c)] for r, c in zip(rr, cc))
    return {"grid": dict(dm.grid._asdict()), "cells": cells, "warning": warn}


def base_map_png(d, repo_root):
    """흰 바탕 지도 PNG 바이트: 벽(LiDAR 점유) 회색, 나머지 흰색. 지도를 못 찾으면 전부 흰색."""
    import cv2
    import numpy as np
    from floor_dirt.dirt_map import NPZ_NAME
    with np.load(os.path.join(d, NPZ_NAME)) as z:
        g = z["grid"]
    from floor_dirt.projection import GridMeta
    grid = GridMeta(float(g[0]), float(g[1]), float(g[2]), int(g[3]), int(g[4]))
    img = np.full((grid.height, grid.width), 255, np.uint8)
    map_yaml = _find(_run_info(d).get("map"), [repo_root, d, os.getcwd()])
    if map_yaml:
        from floor_dirt.viz import COL_OCC, lidar_background
        bg = lidar_background(map_yaml, grid)
        img[bg == COL_OCC] = 150
    ok, buf = cv2.imencode(".png", img[::-1])
    return buf.tobytes()


def safe_path(root, rel):
    """root 안의 실제 경로. root 밖(../ 등)이면 None."""
    root_real = os.path.realpath(root)
    p = os.path.realpath(os.path.join(root_real, rel))
    if p != root_real and not p.startswith(root_real + os.sep):
        return None
    return p


class ResultsServer:
    def __init__(self, results_dir, port=8000, host="0.0.0.0", repo_root=None):
        self.root = os.path.abspath(results_dir)
        if repo_root is None:
            from floor_dirt.config import REPO_ROOT as repo_root
        self.repo_root = repo_root
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code, ctype, body):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _json(self, obj, code=200):
                self._send(code, "application/json; charset=utf-8", json.dumps(obj, ensure_ascii=False).encode("utf-8"))

            def do_GET(self):
                path = unquote(self.path.split("?", 1)[0])
                if path in ("/", "/index.html"):
                    return self._send(200, "text/html; charset=utf-8", PAGE.encode("utf-8"))
                if path == "/api/runs":
                    return self._json(list_runs(server.root))
                if path.startswith("/api/run/"):
                    run = path[len("/api/run/"):].strip("/")
                    d = safe_path(server.root, run)
                    if d is None or "/" in run or not os.path.isfile(os.path.join(d, "dirt_regions.json")):
                        return self._json({"error": "없는 주행: {}".format(run)}, 404)
                    try:
                        return self._json(run_summary(server.root, run))
                    except (OSError, ValueError) as e:   # 쓰는 도중에 읽은 경우 등
                        return self._json({"error": str(e)}, 503)
                if path.startswith("/api/cells/") or (path.startswith("/map/") and path.endswith(".png")):
                    cells = path.startswith("/api/cells/")
                    run = path[len("/api/cells/"):].strip("/") if cells else path[len("/map/"):-len(".png")]
                    d = safe_path(server.root, run)
                    if d is None or "/" in run or not os.path.isfile(os.path.join(d, "dirt_map.npz")):
                        return self._json({"error": "dirt_map.npz 없음: {}".format(run)}, 404)
                    try:
                        if cells:
                            return self._json(region_cells(d))
                        return self._send(200, "image/png", base_map_png(d, server.repo_root))
                    except (OSError, ValueError, KeyError) as e:
                        return self._json({"error": str(e)}, 503)
                if path.startswith("/files/"):
                    p = safe_path(server.root, path[len("/files/"):])
                    if p is None or not os.path.isfile(p):
                        return self._send(404, "text/plain; charset=utf-8", b"not found")
                    with open(p, "rb") as f:
                        body = f.read()
                    ctype = mimetypes.guess_type(p)[0] or "application/octet-stream"
                    return self._send(200, ctype, body)
                self._send(404, "text/plain; charset=utf-8", b"not found")

        self.httpd = ThreadingHTTPServer((host, int(port)), Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self._thread = None

    def start(self):
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def serve_forever(self):
        self.httpd.serve_forever()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


PAGE = r"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>청소 구역 결과</title>
<style>
  :root { --bg:#f6f6f4; --card:#fff; --ink:#222; --dim:#777; --line:#e2e2de; --accent:#b0209a; --truth:#0a84c8; --bad:#d23c3c; --ok:#2e8b57; --pick:#f6e6f3; }
  @media (prefers-color-scheme: dark) { :root { --bg:#181818; --card:#232323; --ink:#e6e6e6; --dim:#9a9a9a; --line:#333; --pick:#3a2436; } }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--ink); font-family: system-ui, "Malgun Gothic", sans-serif; }
  header { display:flex; flex-wrap:wrap; gap:12px; align-items:center; padding:12px 16px; border-bottom:1px solid var(--line); }
  h1 { font-size:18px; margin:0 12px 0 0; }
  select, button { font-size:14px; padding:4px 8px; }
  button { cursor:pointer; }
  #status { color:var(--dim); font-size:13px; }
  .top { display:grid; grid-template-columns: minmax(0, 1fr) 280px; gap:16px; padding:16px 16px 0; }
  main { display:grid; grid-template-columns: minmax(0, 3fr) minmax(280px, 2fr); gap:16px; padding:16px; }
  @media (max-width: 900px) { .top, main { grid-template-columns: 1fr; } }
  .card { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:12px; margin-bottom:16px; }
  .top .card { margin-bottom:0; }
  .card h2 { font-size:15px; margin:0 0 8px; }
  .mapwrap { position:relative; line-height:0; }
  #map { width:100%; height:auto; image-rendering: pixelated; border-radius:4px; background:#fff; border:1px solid var(--line); }
  #mosaic { position:absolute; inset:0; width:100%; height:100%; pointer-events:none; }
  #overlay { position:absolute; inset:0; width:100%; height:100%; pointer-events:none; }
  #mapwarn { font-size:12px; color:var(--bad); margin-top:6px; }
  .tools { display:flex; flex-wrap:wrap; gap:6px; margin-bottom:8px; }
  .tools button { font-size:12px; padding:3px 8px; }
  #picker { max-height:70vh; overflow:auto; border-top:1px solid var(--line); }
  #picker label { display:flex; gap:8px; align-items:center; padding:5px 4px; border-bottom:1px solid var(--line); font-size:13px; cursor:pointer; }
  #picker label.on { background:var(--pick); }
  #picker .tag { margin-left:auto; font-size:11px; color:var(--dim); white-space:nowrap; }
  #picker .tag.ok { color:var(--ok); }
  .stats { display:grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap:8px; }
  .stat { border:1px solid var(--line); border-radius:6px; padding:8px; }
  .stat b { display:block; font-size:20px; }
  .stat span { color:var(--dim); font-size:12px; }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  th, td { border-bottom:1px solid var(--line); padding:6px 4px; text-align:left; vertical-align:middle; }
  th { color:var(--dim); font-weight:normal; }
  td img { height:56px; border-radius:4px; }
  #regions tr[data-id] { cursor:pointer; }
  #regions tr.on { background:var(--pick); }
  .num { font-variant-numeric: tabular-nums; }
  .empty { color:var(--dim); }
  .bad { color:var(--bad); } .ok { color:var(--ok); }
</style>
</head>
<body>
<header>
  <h1>청소 구역 탐지 결과</h1>
  <label>주행 <select id="run"></select></label>
  <button id="reload">새로고침</button>
  <span id="status">불러오는 중…</span>
</header>
<div class="top">
  <div class="card"><h2>오염 지도</h2>
    <div class="mapwrap"><img id="map" alt="오염 지도"><img id="mosaic" alt="" hidden><svg id="overlay" shape-rendering="crispEdges"></svg></div>
    <div class="tools" style="margin-top:8px;font-size:13px;align-items:center">
      <label id="mosaicopt" hidden><input type="checkbox" id="showmosaic" checked> 바닥 사진</label>
      <label>빨강 진하기 <input type="range" id="alpha" min="0.2" max="1" step="0.1" value="0.6" style="vertical-align:middle"></label>
    </div>
    <div id="mapwarn"></div>
  </div>
  <div class="card"><h2>지도에 표시할 구역</h2>
    <div class="tools">
      <button id="all">전체</button><button id="none">해제</button>
      <button id="hits" hidden>정답에 맞은 것</button><button id="fps" hidden>오탐만</button>
    </div>
    <label id="truthopt" hidden style="font-size:13px;display:block;margin-bottom:6px"><input type="checkbox" id="truth"> 정답 위치 표시 (원 = 짝짓기 반경)</label>
    <div id="picker"></div>
  </div>
</div>
<main>
  <section>
    <div class="card"><h2>오염 구역 <span style="font-size:12px;color:var(--dim);font-weight:normal">(줄을 누르면 지도에 표시 켜기/끄기)</span></h2><div id="regions"></div></div>
  </section>
  <section>
    <div class="card"><h2>요약</h2><div class="stats" id="stats"></div></div>
    <div class="card" id="rvcard" hidden><h2>재방문 검증</h2><div id="rv"></div></div>
    <div class="card" id="evalcard" hidden><h2>평가 (정답과 비교)</h2><div id="eval"></div></div>
    <div class="card"><h2>프레임당 처리 시간 (중앙값)</h2><div id="timing"></div></div>
    <div class="card" id="rescard" hidden><h2>젯슨 자원 사용 (tegrastats)</h2><div id="res"></div></div>
  </section>
</main>
<script>
const $ = (id) => document.getElementById(id);
let current = null, data = null, cells = null;
let selected = new Set(), hover = null;
const fmt = (v, d=2) => (v === null || v === undefined) ? "-" : Number(v).toFixed(d);
const cm = (m) => (m === null || m === undefined) ? "-" : (m * 100).toFixed(1);
const esc = (t) => String(t).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));

async function loadRuns() {
  const runs = await (await fetch("/api/runs")).json();
  const sel = $("run"), keep = sel.value;
  sel.innerHTML = runs.map(r => `<option value="${esc(r.name)}">${esc(r.name)} (구역 ${r.n_regions ?? "?"})</option>`).join("");
  if (!runs.length) { $("status").textContent = "results/ 에 정찰 결과가 없습니다"; return; }
  sel.value = runs.some(r => r.name === keep) ? keep : runs[0].name;
  if (sel.value !== current) switchRun(sel.value);
}

function switchRun(name) {
  current = name; data = null; cells = null; selected = new Set(); hover = null;
  $("map").src = `/map/${encodeURIComponent(name)}.png?t=${Date.now()}`;
  refresh();
}

function stat(label, value) { return `<div class="stat"><b class="num">${value}</b><span>${label}</span></div>`; }

// 정답과 짝지어진 구역 번호 → 정답 이름
function matchedNames(d) {
  const m = {};
  for (const it of ((d.evaluation || {}).items || [])) if (it.found && it.region != null) m[it.region] = it.name;
  return m;
}

// ---- 지도 위 겹쳐 그리기: 고른 구역의 의심 칸(빨강), 정답 위치. 단위 = 격자 칸 (지도 그림 1픽셀 = 1칸, 위쪽 = +y)
function drawOverlay() {
  const svg = $("overlay");
  if (!cells || !cells.grid) { svg.innerHTML = ""; return; }
  const g = cells.grid, W = g.width, H = g.height;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const path = (id) => (cells.cells[id] || []).map(([r, c]) => `M${c} ${H - 1 - r}h1v1h-1z`).join("");
  let out = "";
  const a = +$("alpha").value;
  for (const id of selected) out += `<path d="${path(id)}" fill="#e0201c" fill-opacity="${a}"/>`;
  if (hover != null && !selected.has(hover)) out += `<path d="${path(hover)}" fill="#e0201c" fill-opacity="${a / 2}"/>`;
  const ev = data && data.evaluation;
  if (ev && $("truth").checked) {
    const rad = (ev.match_radius_m || 0.05) / g.resolution;
    for (const it of ev.items) {
      const u = (it.x - g.origin_x) / g.resolution, v = H - (it.y - g.origin_y) / g.resolution;
      const col = it.found ? "#2e8b57" : "#d23c3c";
      out += `<g shape-rendering="geometricPrecision"><circle cx="${u}" cy="${v}" r="${rad}" fill="none" stroke="${col}" stroke-width="0.5" stroke-dasharray="1 1"/>`;
      out += `<path d="M${u - 2} ${v}h4M${u} ${v - 2}v4" stroke="${col}" stroke-width="0.5"/>`;
      out += `<text x="${u + rad + 1}" y="${v + 1.2}" font-size="3.5" fill="${col}">${esc(it.name)}</text></g>`;
    }
  }
  svg.innerHTML = out;
}

function renderPicker() {
  const d = data, names = matchedNames(d), ev = d.evaluation;
  $("hits").hidden = $("fps").hidden = $("truthopt").hidden = !ev;
  $("picker").innerHTML = d.regions.length ? d.regions.map(r => {
    const tag = names[r.id] ? `<span class="tag ok">${esc(names[r.id])}</span>` : (ev ? `<span class="tag">오탐</span>` : "");
    return `<label data-id="${r.id}" class="${selected.has(r.id) ? "on" : ""}"><input type="checkbox" ${selected.has(r.id) ? "checked" : ""}>
      <b>${r.id}</b><span class="num">${cm(r.size[0])}×${cm(r.size[1])} cm · p ${fmt(r.max_p)}</span>${tag}</label>`;
  }).join("") : `<p class="empty">구역 없음</p>`;
}

function setSelected(ids) { selected = new Set(ids); renderPicker(); markRows(); drawOverlay(); }
function toggle(id) { selected.has(id) ? selected.delete(id) : selected.add(id); setSelected(selected); }
function markRows() { document.querySelectorAll("#regions tr[data-id]").forEach(tr => tr.classList.toggle("on", selected.has(+tr.dataset.id))); }

$("picker").addEventListener("click", (e) => {
  const lab = e.target.closest("label[data-id]"); if (!lab) return;
  e.preventDefault(); toggle(+lab.dataset.id);
});
$("picker").addEventListener("mouseover", (e) => {
  const lab = e.target.closest("label[data-id]"); const id = lab ? +lab.dataset.id : null;
  if (id !== hover) { hover = id; drawOverlay(); }
});
$("picker").addEventListener("mouseleave", () => { hover = null; drawOverlay(); });
$("regions").addEventListener("click", (e) => {
  if (e.target.closest("a")) return;
  const tr = e.target.closest("tr[data-id]"); if (tr) toggle(+tr.dataset.id);
});
$("all").onclick = () => data && setSelected(data.regions.map(r => r.id));
$("none").onclick = () => setSelected([]);
$("hits").onclick = () => data && setSelected(Object.keys(matchedNames(data)).map(Number));
$("fps").onclick = () => data && setSelected(((data.evaluation || {}).false_positive_regions || []).map(r => r.id));
$("truth").onchange = drawOverlay;
$("alpha").oninput = drawOverlay;
$("showmosaic").onchange = showMosaic;
function showMosaic() {
  const m = $("mosaic"), has = data && data.mosaic_mtime;
  $("mosaicopt").hidden = !has;
  m.hidden = !(has && $("showmosaic").checked);
  if (has) {
    const src = `/files/${encodeURIComponent(current)}/floor_mosaic.png?t=${data.mosaic_mtime}`;
    if (m.dataset.src !== src) { m.src = src; m.dataset.src = src; }
  }
}
$("reload").onclick = () => { loadRuns(); if (current) { cells = null; $("map").src = `/map/${encodeURIComponent(current)}.png?t=${Date.now()}`; refresh(); } };

async function refresh() {
  if (!current) return;
  let d;
  try { d = await (await fetch(`/api/run/${encodeURIComponent(current)}`)).json(); }
  catch (e) { $("status").textContent = "연결 끊김"; return; }
  if (d.error) { $("status").textContent = d.error; return; }
  data = d;
  const ids = new Set(d.regions.map(r => r.id));
  selected = new Set([...selected].filter(id => ids.has(id)));   // 다시 처리돼 없어진 번호는 뺀다
  if (!cells) {
    try { cells = await (await fetch(`/api/cells/${encodeURIComponent(current)}`)).json(); }
    catch (e) { cells = { error: "칸 정보를 못 불러옴" }; }
  }
  $("mapwarn").textContent = cells.error || cells.warning || "";
  showMosaic();
  renderPicker();
  drawOverlay();
  const s = d.summary || {};
  $("stats").innerHTML = stat("오염 구역", d.n_regions) + stat("의심 넓이 m²", fmt(s.suspect_m2, 3)) +
    stat("깨끗함 m²", fmt(s.clean_m2)) + stat("확인 불가 m²", fmt(s.unknown_m2)) +
    stat("처리 프레임", d.frames ?? "-") + stat("조명 변화 (밝기)", fmt(d.light_offset_median, 1));
  const photos = d.photos || {}, names = matchedNames(d);
  $("regions").innerHTML = d.regions.length ? `<table><tr><th>#</th><th>중심 x, y [m]</th><th>크기 [cm]</th><th>넓이 [cm²]</th><th>확률</th>${d.evaluation ? "<th>정답</th>" : ""}<th>사진</th></tr>` +
    d.regions.map(r => `<tr data-id="${r.id}"><td>${r.id}</td><td class="num">${fmt(r.center[0])}, ${fmt(r.center[1])}</td>
      <td class="num">${cm(r.size[0])} × ${cm(r.size[1])}</td><td class="num">${(r.area_m2 * 1e4).toFixed(0)}</td>
      <td class="num">${fmt(r.max_p)}</td>${d.evaluation ? `<td class="${names[r.id] ? "ok" : ""}">${names[r.id] ? esc(names[r.id]) : "-"}</td>` : ""}
      <td>${photos[r.id] ? `<a href="/files/${encodeURIComponent(current)}/${photos[r.id]}" target="_blank"><img src="/files/${encodeURIComponent(current)}/${photos[r.id]}"></a>` : "-"}</td></tr>`).join("") + `</table>`
    : `<p class="empty">아직 오염 구역이 없습니다</p>`;
  markRows();
  const rv = d.revisit;
  $("rvcard").hidden = !rv;
  if (rv) {
    const cls = { cleaned: "ok", needs_cleaning: "bad", unverified: "" };
    $("rv").innerHTML = `<div class="stats">` + stat("처리 완료", rv.summary.cleaned) + stat("재청소 필요", rv.summary.needs_cleaning) +
      stat("확인 불가", rv.summary.unverified) + `</div><table style="margin-top:8px"><tr><th>구역</th><th>판정</th><th>복원율</th><th>본 비율</th><th>사진</th></tr>` +
      rv.regions.map(r => `<tr><td>${r.id}</td><td class="${cls[r.status]}">${r.status_ko}</td>
        <td class="num">${r.restoration_ratio === null ? "-" : Math.round(r.restoration_ratio * 100) + "%"}</td>
        <td class="num">${Math.round(r.coverage * 100)}%</td><td class="num">${r.frames}</td></tr>`).join("") + `</table>`;
  }
  const ev = d.evaluation;
  $("evalcard").hidden = !ev;
  if (ev) {
    $("eval").innerHTML = `<div class="stats">` + stat("재현율", ev.recall === null ? "-" : Math.round(ev.recall * 100) + "%") +
      stat("오탐 구역", ev.false_positives) + stat("위치 오차 평균 cm", cm(ev.error_mean_m)) + stat("최대 cm", cm(ev.error_max_m)) + `</div>` +
      `<table style="margin-top:8px"><tr><th>정답</th><th>위치 [m]</th><th>검출</th><th>구역</th><th>오차 [cm]</th><th>가장 가까운 구역 (cm)</th></tr>` +
      ev.items.map(it => `<tr><td>${esc(it.name)}</td><td class="num">${fmt(it.x)}, ${fmt(it.y)}</td>
        <td class="${it.found ? "ok" : "bad"}">${it.found ? "O" : "X"}</td><td>${it.region ?? "-"}</td><td class="num">${cm(it.error_m)}</td>
        <td class="num">${it.nearest ? `${it.nearest.region}번 ${cm(it.nearest.dist_m)}` : "-"}</td></tr>`).join("") + `</table>`;
  }
  const t = d.timing;
  $("timing").innerHTML = t ? `<table>` + Object.entries(t).filter(([k]) => k !== "frames")
      .map(([k, v]) => `<tr><td>${k === "total" ? "<b>합계</b>" : k}</td><td class="num">${v} ms</td></tr>`).join("") + `</table>`
    : `<p class="empty">timing.csv 없음</p>`;
  const rs = d.resources;
  $("rescard").hidden = !rs;
  if (rs) {
    const temps = Object.entries(rs.temp_max_c || {}).sort((a, b) => b[1] - a[1]).slice(0, 3)
      .map(([k, v]) => `${k} ${v.toFixed(1)}°C`).join(", ");
    $("res").innerHTML = `<div class="stats">` + stat("메모리 최대 MB", `${rs.ram_max_mb} / ${rs.ram_total_mb}`) +
      stat("CPU 평균 %", fmt(rs.cpu_mean_pct, 0)) + stat("GPU 평균 %", fmt(rs.gpu_mean_pct, 0)) +
      stat("GPU 최대 %", rs.gpu_max_pct ?? "-") + `</div><p style="font-size:12px;color:var(--dim)">최고 온도: ${temps || "-"} (${rs.samples}초 기록)</p>`;
  }
  $("status").textContent = `갱신 ${new Date().toLocaleTimeString()}`;
}

$("run").onchange = () => switchRun($("run").value);
loadRuns();
</script>
</body>
</html>
"""
