"""조종 명령(/cmd_vel) 녹화·재생 데이터. ROS와 무관.

teleop으로 주행하는 동안 속도 명령(직진 v [m/s], 회전 w [rad/s])을 시각과 함께 기록해 두고,
나중에 같은 시각에 같은 명령을 다시 내보내 같은 주행을 반복한다 (SLAM·기준 주행·정찰을 같은 경로로).

- 명령이 바뀐 순간만 저장한다 (teleop은 같은 명령을 계속 보내므로). 재생 때는 직전 명령을 유지한다.
- 첫 번째 움직이는 명령 전의 대기 시간은 버린다 (재생을 켜면 바로 출발).
- 열린 루프 재생이다: 바퀴 미끄러짐·출발 자세 차이만큼 경로가 조금씩 어긋난다.
  출발 위치·방향을 매번 같게 두는 것이 중요하다.

파일 형식 (routes/<이름>.csv): t, v, w  (t = 출발 후 초). 마지막 줄은 정지 명령(0, 0).
"""

import csv
import math
import os
from typing import List, NamedTuple, Optional, Tuple

EPS = 1e-6


class Command(NamedTuple):
    t: float   # 출발 후 [s]
    v: float   # 직진 [m/s]
    w: float   # 회전 [rad/s], 왼쪽 +


class DriveLog:
    """명령 변화 목록."""

    def __init__(self, commands=None):
        # type: (Optional[List[Command]]) -> None
        self.commands = list(commands or [])

    # ------------------------------------------------------------ 녹화

    @classmethod
    def from_samples(cls, samples):
        # type: (List[Tuple[float, float, float]]) -> DriveLog
        """받은 순서대로의 (수신 시각, v, w) → 출발(첫 움직임) 기준, 바뀐 명령만, 끝은 정지."""
        start = None
        out = []  # type: List[Command]
        last_t = None
        for t, v, w in samples:
            moving = abs(v) > EPS or abs(w) > EPS
            if start is None:
                if not moving:
                    continue
                start = t
            rel = float(t - start)
            last_t = rel
            if out and abs(out[-1].v - v) < EPS and abs(out[-1].w - w) < EPS:
                continue
            out.append(Command(rel, float(v), float(w)))
        if not out:
            return cls([])
        if abs(out[-1].v) > EPS or abs(out[-1].w) > EPS:      # 정지 명령 없이 끝났으면 마지막 수신 시각에 정지
            out.append(Command(max(last_t, out[-1].t), 0.0, 0.0))
        return cls(out)

    # ------------------------------------------------------------ 재생

    @property
    def duration(self):
        # type: () -> float
        return self.commands[-1].t if self.commands else 0.0

    def command_at(self, t):
        # type: (float) -> Tuple[float, float]
        """t초 시점에 내보낼 명령 (직전 명령 유지). 끝난 뒤는 정지."""
        v, w = 0.0, 0.0
        for c in self.commands:
            if c.t > t:
                break
            v, w = c.v, c.w
        return v, w

    def simulate(self, start=(0.0, 0.0, 0.0), dt=0.01):
        # type: (Tuple[float, float, float], float) -> List[Tuple[float, float, float]]
        """명령대로 정확히 움직였을 때의 경로 (x, y, yaw). 미리보기·요약용 (실제는 미끄러짐만큼 다름)."""
        x, y, th = start
        path = [(x, y, th)]
        t = 0.0
        while t < self.duration:
            v, w = self.command_at(t)
            x += v * math.cos(th) * dt
            y += v * math.sin(th) * dt
            th += w * dt
            t += dt
            path.append((x, y, th))
        return path

    def summary(self):
        # type: () -> dict
        p = self.simulate()
        dist = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(p, p[1:]))
        turn = sum(abs(b[2] - a[2]) for a, b in zip(p, p[1:]))
        return {"duration_s": round(self.duration, 1), "commands": len(self.commands),
                "distance_m": round(dist, 2), "turn_deg": round(math.degrees(turn)),
                "end": (round(p[-1][0], 2), round(p[-1][1], 2), round(math.degrees(p[-1][2])))}

    # ------------------------------------------------------------ 저장

    def save(self, path):
        # type: (str) -> None
        d = os.path.dirname(os.path.abspath(path))
        os.makedirs(d, exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["t", "v", "w"])
            for c in self.commands:
                wr.writerow(["{:.3f}".format(c.t), "{:.4f}".format(c.v), "{:.4f}".format(c.w)])
        os.replace(tmp, path)

    @classmethod
    def load(cls, path):
        # type: (str) -> DriveLog
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        return cls([Command(float(r["t"]), float(r["v"]), float(r["w"])) for r in rows])


def render_preview(log, size=500, margin=30):
    """명령대로 움직였을 때의 경로 그림 (BGR). 출발 = 초록 점, 끝 = 빨간 점, 위쪽 = 출발 방향 왼쪽(+y)."""
    import cv2
    import numpy as np
    p = np.array(log.simulate(dt=0.02))
    img = np.full((size, size, 3), 255, np.uint8)
    if len(p) < 2:
        return img
    lo, hi = p[:, :2].min(axis=0), p[:, :2].max(axis=0)
    span = max(float((hi - lo).max()), 0.1)
    s = (size - 2 * margin) / span

    def px(xy):
        return int(margin + (xy[0] - lo[0]) * s), int(size - margin - (xy[1] - lo[1]) * s)

    pts = np.array([px(q) for q in p], np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [pts], False, (200, 120, 0), 2, cv2.LINE_AA)
    cv2.circle(img, px(p[0]), 6, (0, 170, 0), -1)
    cv2.circle(img, px(p[-1]), 6, (0, 0, 220), -1)
    cv2.putText(img, "span {:.2f} m, {} s".format(span, int(log.duration)), (8, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1, cv2.LINE_AA)
    return img
