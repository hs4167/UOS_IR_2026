"""로봇 모델 파일(URDF)의 LiDAR 위치를 실제 장착 위치로 바꾼다. ROS와 무관, 표준 라이브러리만 쓴다.

공식 turtlebot3_waffle_pi.urdf는 LiDAR(base_scan)를 바퀴 축 중심에서 뒤로 6.4 cm에 둔다
(scan_joint origin xyz="-0.064 0 0.122"). 우리 로봇은 LiDAR가 바퀴 축 중심 위에 있다 (docs/실험_기록.md 2026-12-02).
위치가 틀리면 slam_toolbox가 구한 로봇 위치가 진행 방향으로 그만큼 밀리고, 제자리 회전 때마다 위치가 튄다.

launch/robot_lds02.launch.py가 이 모듈로 고친 임시 URDF를 robot_state_publisher에 넘긴다.
"""

import os
import tempfile
import xml.etree.ElementTree as ET
from typing import Sequence, Tuple


def joint_origin_xyz(urdf_text, joint="scan_joint"):
    # type: (str, str) -> Tuple[float, float, float]
    """URDF에서 joint의 origin xyz."""
    origin = _origin(ET.fromstring(urdf_text), joint)
    x, y, z = (float(v) for v in origin.get("xyz", "0 0 0").split())
    return x, y, z


def set_joint_origin_xy(urdf_text, xy, joint="scan_joint"):
    # type: (str, Sequence[float], str) -> str
    """joint의 origin x, y를 xy [m]로 바꾼 URDF 문자열. z와 rpy, 나머지 내용은 그대로 둔다."""
    root = ET.fromstring(urdf_text)
    origin = _origin(root, joint)
    z = origin.get("xyz", "0 0 0").split()[2]
    origin.set("xyz", "{:g} {:g} {}".format(float(xy[0]), float(xy[1]), z))
    return '<?xml version="1.0" ?>\n' + ET.tostring(root, encoding="unicode")


def write_temp(urdf_text, prefix="tb3_urdf_"):
    # type: (str, str) -> str
    fd, path = tempfile.mkstemp(prefix=prefix, suffix=".urdf")
    with os.fdopen(fd, "w") as f:
        f.write(urdf_text)
    return path


def _origin(root, joint):
    for j in root.iter("joint"):
        if j.get("name") == joint:
            origin = j.find("origin")
            if origin is None:
                raise ValueError("URDF의 {}에 origin이 없습니다".format(joint))
            return origin
    raise ValueError("URDF에 joint {}가 없습니다".format(joint))
