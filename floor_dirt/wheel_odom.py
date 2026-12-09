"""바퀴 엔코더(/joint_states)로 로봇 위치·회전(odom)을 직접 계산한다. ROS와 무관.

만든 이유 (docs/실험_기록.md 2026-12-02): 설치된 turtlebot3_node 2.1.1의 odom 계산은 로봇 자세 변수(robot_pose_)를
초기화하지 않고 쓴다. 실행할 때마다 그 메모리에 남아 있던 값에 따라
  - 0에 가까우면 정상 동작,
  - 아주 큰 값이면 회전 증분이 더해져도 값이 바뀌지 않아(부동소수점 흡수) yaw가 한 값에 멈추고 계속 직진으로 계산된다.
같은 설정으로 켜도 실행마다 정상/멈춤이 갈렸고, 그때도 엔코더 값(joint_states) 자체는 정확했다
(멈춘 실행의 bag: /odom yaw 변화 0°, 엔코더로 계산하면 +760°, LiDAR 실측 +728°, 명령 767°).
그래서 /odom과 TF odom → base_footprint를 이 계산으로 대신 낸다 (ros_nodes/robot_fix.py).

계산은 turtlebot3_node와 같은 차동 구동 식:
  ds = r (dR + dL) / 2,  dθ = r (dR − dL) / b,  x += ds cos(θ + dθ/2),  y += ds sin(θ + dθ/2),  θ += dθ
다른 점: 자세를 0으로 시작, 첫 엔코더 값은 기준으로만 씀(시작 때 튀지 않음), 속도(v, w)를 실제 시간 간격으로 계산,
엔코더 값이 한 번에 비정상적으로 튀면 그 구간은 버림.
"""

import math
from typing import NamedTuple, Optional


class OdomState(NamedTuple):
    x: float
    y: float
    yaw: float      # [rad], −π ~ π
    v: float        # 직진 속도 [m/s]
    w: float        # 회전 속도 [rad/s], 왼쪽 +


class WheelOdometry:
    def __init__(self, radius=0.033, separation=0.287, max_step=3.0):
        # type: (float, float, float) -> None
        """radius: 바퀴 반지름 [m], separation: 좌우 바퀴 간격 [m] (waffle_pi 공식값).
        max_step: 한 번에 이보다 크게 변한 엔코더 값 [rad]은 튄 값으로 보고 버림 (20 Hz에서 3 rad = 약 2 m/s)."""
        self.r = float(radius)
        self.b = float(separation)
        self.max_step = float(max_step)
        self.x = self.y = self.yaw = 0.0
        self.total_yaw = 0.0          # 누적 회전 [rad] (감기지 않음, 확인용)
        self.distance = 0.0           # 누적 이동 거리 [m]
        self._last = None             # type: Optional[tuple]
        self.glitches = 0

    def update(self, left, right, stamp):
        # type: (float, float, float) -> OdomState
        """left, right: 바퀴 누적 각도 [rad], stamp: 시각 [s]. 현재 자세와 속도를 돌려준다."""
        if not (math.isfinite(left) and math.isfinite(right)):
            self.glitches += 1
            return OdomState(self.x, self.y, self.yaw, 0.0, 0.0)
        if self._last is None:
            self._last = (left, right, stamp)
            return OdomState(self.x, self.y, self.yaw, 0.0, 0.0)
        dl, dr, dt = left - self._last[0], right - self._last[1], stamp - self._last[2]
        self._last = (left, right, stamp)
        if abs(dl) > self.max_step or abs(dr) > self.max_step:
            self.glitches += 1                       # 엔코더 값 튐: 이 구간은 움직이지 않은 것으로
            return OdomState(self.x, self.y, self.yaw, 0.0, 0.0)
        ds = self.r * (dr + dl) / 2.0
        dth = self.r * (dr - dl) / self.b
        self.x += ds * math.cos(self.yaw + dth / 2.0)
        self.y += ds * math.sin(self.yaw + dth / 2.0)
        self.yaw = math.atan2(math.sin(self.yaw + dth), math.cos(self.yaw + dth))
        self.total_yaw += dth
        self.distance += abs(ds)
        v, w = (ds / dt, dth / dt) if dt > 1e-6 else (0.0, 0.0)
        return OdomState(self.x, self.y, self.yaw, v, w)
