"""URDF의 LiDAR 위치 바꾸기 (floor_dirt/urdf_fix.py)."""

import pytest

from floor_dirt.urdf_fix import joint_origin_xyz, set_joint_origin_xy

# 공식 turtlebot3_waffle_pi.urdf에서 관련 부분만 옮긴 것 (젯슨 2026-12-02 확인)
URDF = """<?xml version="1.0" ?>
<robot name="turtlebot3_waffle_pi">
  <link name="base_footprint"/>
  <joint name="base_joint" type="fixed">
    <parent link="base_footprint"/>
    <child link="base_link"/>
    <origin xyz="0 0 0.010" rpy="0 0 0"/>
  </joint>
  <link name="base_link"/>
  <joint name="imu_joint" type="fixed">
    <parent link="base_link"/>
    <child link="imu_link"/>
    <origin xyz="0.0 0 0.068" rpy="0 0 0"/>
  </joint>
  <link name="imu_link"/>
  <joint name="scan_joint" type="fixed">
    <parent link="base_link"/>
    <child link="base_scan"/>
    <origin xyz="-0.064 0 0.122" rpy="0 0 0"/>
  </joint>
  <link name="base_scan"/>
</robot>
"""


def test_reads_official_lidar_offset():
    assert joint_origin_xyz(URDF) == (-0.064, 0.0, 0.122)


def test_sets_lidar_to_axle_center_and_keeps_the_rest():
    out = set_joint_origin_xy(URDF, (0.0, 0.0))
    assert joint_origin_xyz(out) == (0.0, 0.0, 0.122)          # 높이는 그대로
    assert joint_origin_xyz(out, "imu_joint") == (0.0, 0.0, 0.068)
    assert joint_origin_xyz(out, "base_joint") == (0.0, 0.0, 0.010)
    assert 'rpy="0 0 0"' in out and out.startswith("<?xml")


def test_other_offset_round_trips():
    out = set_joint_origin_xy(URDF, (-0.02, 0.005))
    assert joint_origin_xyz(out) == pytest.approx((-0.02, 0.005, 0.122))


def test_missing_joint_raises():
    with pytest.raises(ValueError):
        set_joint_origin_xy(URDF, (0.0, 0.0), joint="no_such_joint")
