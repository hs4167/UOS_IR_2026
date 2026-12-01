"""slam_toolbox 설정 파일 만들기 (지도 만들기·위치 추정 공통). ROS와 무관, yaml만 쓴다.

launch 파일에서 dict로 값을 덮어쓰면 Foxy에서는 파일의 노드별 값이 우선해 적용되지 않는다
(docs/실험_기록.md 2026-11-27, AMCL 지도 경로 문제). 그래서 설정 파일 자체를 고친 임시 파일을 만들어 넘긴다.
"""

import os
import tempfile
from typing import Optional, Sequence

import yaml

NODE = "slam_toolbox"


def load(path):
    # type: (str) -> dict
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if NODE not in cfg or "ros__parameters" not in cfg[NODE]:
        raise ValueError("{}에 {}: ros__parameters: 가 없습니다".format(path, NODE))
    return cfg


def posegraph_exists(map_noext):
    # type: (str) -> bool
    """slam_toolbox serialize_map 결과(<이름>.posegraph + <이름>.data)가 있는지."""
    return os.path.isfile(map_noext + ".posegraph") and os.path.isfile(map_noext + ".data")


def localization_config(cfg, map_noext, start_pose=(0.0, 0.0, 0.0), use_sim_time=False):
    # type: (dict, str, Sequence[float], bool) -> dict
    """위치 추정 모드 설정: 저장된 지도(posegraph)를 불러와 start_pose (x, y, yaw[rad])에서 시작.

    use_sim_time: 주행 후 bag 재생으로 위치를 계산할 때 (/clock = bag 시각)."""
    out = yaml.safe_load(yaml.safe_dump(cfg))       # 깊은 복사
    p = out[NODE]["ros__parameters"]
    p["mode"] = "localization"
    p["use_sim_time"] = bool(use_sim_time)
    p["map_file_name"] = os.path.abspath(map_noext)
    p["map_start_pose"] = [float(v) for v in start_pose]
    p.pop("map_start_at_dock", None)
    return out


def mapping_config(cfg):
    # type: (dict) -> dict
    out = yaml.safe_load(yaml.safe_dump(cfg))
    p = out[NODE]["ros__parameters"]
    p["mode"] = "mapping"
    p.pop("map_file_name", None)
    p.pop("map_start_pose", None)
    return out


def write_temp(cfg, prefix="slam_toolbox_"):
    # type: (dict, str) -> str
    fd, path = tempfile.mkstemp(prefix=prefix, suffix=".yaml")
    with os.fdopen(fd, "w") as f:
        yaml.safe_dump(cfg, f)
    return path


def map_noext_from(path):
    # type: (Optional[str]) -> str
    """maps/box.yaml, maps/box.posegraph, maps/box → maps/box (절대 경로)."""
    base, ext = os.path.splitext(os.path.abspath(path))
    return base if ext in (".yaml", ".pgm", ".posegraph", ".data") else os.path.abspath(path)
