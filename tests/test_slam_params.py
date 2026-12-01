import os

import pytest
import yaml

from floor_dirt.config import REPO_ROOT
from floor_dirt.slam_params import (
    load, localization_config, map_noext_from, mapping_config, posegraph_exists, write_temp,
)

CFG = os.path.join(REPO_ROOT, "config", "slam_toolbox.yaml")


def test_config_for_turtlebot3_box():
    p = load(CFG)["slam_toolbox"]["ros__parameters"]
    assert (p["odom_frame"], p["map_frame"], p["base_frame"], p["scan_topic"]) == ("odom", "map", "base_footprint", "/scan")
    assert p["use_sim_time"] is False and p["mode"] == "mapping"
    # 스캔 매칭을 자주 해야 회전이 늦게 반영되지 않는다 (공식 기본값 0.5 m, 0.5 rad)
    assert p["minimum_travel_distance"] <= 0.1 and p["minimum_travel_heading"] <= 0.15
    assert p["max_laser_range"] <= 4.0


def test_localization_config_sets_map_and_start(tmp_path):
    base = load(CFG)
    cfg = localization_config(base, str(tmp_path / "box"), (0.1, -0.2, 0.5))
    p = cfg["slam_toolbox"]["ros__parameters"]
    assert p["mode"] == "localization"
    assert p["map_file_name"] == str(tmp_path / "box") and p["map_start_pose"] == [0.1, -0.2, 0.5]
    assert base["slam_toolbox"]["ros__parameters"]["mode"] == "mapping"          # 원본은 그대로
    # 공통 값은 SLAM과 같음
    for k in ("minimum_travel_distance", "minimum_travel_heading", "coarse_search_angle_offset", "resolution"):
        assert p[k] == base["slam_toolbox"]["ros__parameters"][k]
    back = yaml.safe_load(open(write_temp(cfg)))
    assert back == cfg
    m = mapping_config(cfg)["slam_toolbox"]["ros__parameters"]
    assert m["mode"] == "mapping" and "map_file_name" not in m


def test_posegraph_and_names(tmp_path):
    noext = str(tmp_path / "box")
    assert not posegraph_exists(noext)
    for ext in ("posegraph", "data"):
        open(noext + "." + ext, "w").close()
    assert posegraph_exists(noext)
    assert map_noext_from(noext + ".yaml") == noext
    assert map_noext_from(noext) == noext


def test_bad_config_rejected(tmp_path):
    p = tmp_path / "x.yaml"
    p.write_text("amcl:\n  ros__parameters: {}\n")
    with pytest.raises(ValueError):
        load(str(p))


def test_localization_sim_time(tmp_path):
    p = localization_config(load(CFG), str(tmp_path / "box"), use_sim_time=True)["slam_toolbox"]["ros__parameters"]
    assert p["use_sim_time"] is True
    p = localization_config(load(CFG), str(tmp_path / "box"))["slam_toolbox"]["ros__parameters"]
    assert p["use_sim_time"] is False
