"""사진 먼저, 위치 나중: raw 사진 기록 → 시각별 위치·스캔을 붙여 FrameDataset."""

import math
import os

import numpy as np

from floor_dirt.dataset import FrameDataset
from floor_dirt.offline_pose import ImageLogWriter, ScanIndex, assemble_dataset, read_image_log


def _raw(tmp_path, n=6, t0=100.0, dt=1 / 3.0):
    run = str(tmp_path / "data" / "patrol")
    log = ImageLogWriter(run)
    for i in range(n):
        img = np.full((8, 8, 3), i * 10, np.uint8)
        log.write(t0 + i * dt, img)
    log.close()
    return run


def test_image_log_roundtrip(tmp_path):
    run = _raw(tmp_path)
    rows = read_image_log(run)
    assert [r[0] for r in rows] == list(range(6))
    assert abs(rows[1][1] - rows[0][1] - 1 / 3.0) < 1e-5
    assert os.path.exists(os.path.join(run, "raw", "frames", "000005.png"))


def test_scan_index_nearest_within_slop():
    idx = ScanIndex([(10.0, np.zeros((1, 2))), (10.1, np.ones((1, 2))), (9.9, np.full((1, 2), 2.0))])
    assert idx.nearest(10.04, 0.05)[0, 0] == 0.0
    assert idx.nearest(10.08, 0.05)[0, 0] == 1.0
    assert idx.nearest(11.0, 0.05) is None
    assert ScanIndex([]).nearest(1.0, 1.0) is None


def test_assemble_dataset_with_poses_and_gaps(tmp_path):
    """위치를 못 구한 사진은 빼고, 나머지는 기존 FrameDataset 형식으로 (segnet_patrol이 그대로 읽음)."""
    run = _raw(tmp_path)
    rows = read_image_log(run)
    no_pose = rows[2][1]

    def pose_at(t):
        if abs(t - no_pose) < 1e-6:
            return None
        return (t - 100.0, 0.5, math.radians(10))

    scans = ScanIndex([(rows[0][1] + 0.01, np.array([[1.0, 2.0]], np.float32))])
    st = assemble_dataset(run, pose_at, scans, slop=0.05, meta={"note": "t"})
    assert st == {"images": 6, "saved": 5, "no_pose": 1, "no_scan": 4}
    ds = FrameDataset(run)
    assert len(ds) == 5 and ds.meta["source"] == "offline_localize"
    f0 = ds[0]
    assert f0.frame_id == 0 and abs(f0.pose[0]) < 1e-9 and f0.scan is not None
    assert f0.image.shape == (8, 8, 3)
    assert abs(ds[2].stamp - rows[3][1]) < 1e-5      # raw 2번은 빠지고 3번이 이어짐


def test_read_bag_sqlite_without_rosbag2_py(tmp_path):
    """Foxy rosbag2 sqlite3 형식(topics, messages 표)을 파이썬 기본 sqlite3로 읽는다."""
    import sqlite3

    from floor_dirt.offline_pose import read_bag_sqlite

    bag = tmp_path / "bag"
    bag.mkdir()
    con = sqlite3.connect(str(bag / "bag_0.db3"))
    con.execute("CREATE TABLE topics(id INTEGER PRIMARY KEY, name TEXT, type TEXT, serialization_format TEXT, "
                "offered_qos_profiles TEXT)")
    con.execute("CREATE TABLE messages(id INTEGER PRIMARY KEY, topic_id INTEGER, timestamp INTEGER, data BLOB)")
    con.executemany("INSERT INTO topics VALUES (?,?,?,?,?)", [(1, "/scan", "sensor_msgs/msg/LaserScan", "cdr", ""),
                                                               (2, "/odom", "nav_msgs/msg/Odometry", "cdr", ""),
                                                               (3, "/rosout", "rcl_interfaces/msg/Log", "cdr", "")])
    con.executemany("INSERT INTO messages(topic_id, timestamp, data) VALUES (?,?,?)",
                    [(2, 30, b"o1"), (1, 10, b"s1"), (3, 20, b"x"), (1, 40, b"s2")])
    con.commit()
    con.close()
    types, msgs = read_bag_sqlite(str(bag), ("/scan", "/odom"))
    assert types["/scan"] == "sensor_msgs/msg/LaserScan"
    assert msgs == [(10, "/scan", b"s1"), (30, "/odom", b"o1"), (40, "/scan", b"s2")]   # 시각순, 다른 토픽 제외
    import pytest
    with pytest.raises(FileNotFoundError):
        read_bag_sqlite(str(tmp_path), ("/scan",))


def test_localization_check_image(tmp_path):
    """맞는 위치면 스캔이 지도 벽(검정) 위에, 30° 틀리면 벽에서 벗어난다."""
    import cv2

    from floor_dirt.offline_pose import render_localization_check
    from floor_dirt.projection import map_to_robot

    res, w, h = 0.05, 40, 30                     # 2 m x 1.5 m 방, 원점 (-0.5, -0.5)
    pgm = np.full((h, w), 254, np.uint8)
    pgm[0, :] = pgm[-1, :] = 0
    pgm[:, 0] = pgm[:, -1] = 0
    cv2.imwrite(str(tmp_path / "m.pgm"), pgm)
    (tmp_path / "m.yaml").write_text("image: m.pgm\nresolution: 0.05\norigin: [-0.5, -0.5, 0.0]\nnegate: 0\n"
                                     "occupied_thresh: 0.65\nfree_thresh: 0.196\n")
    x0, y0, x1, y1 = -0.5 + 0.025, -0.5 + 0.025, 1.5 - 0.025, 1.0 - 0.025   # 벽 칸 중심선
    wall = np.array([[x, y0] for x in np.linspace(x0, x1, 60)] + [[x1, y] for y in np.linspace(y0, y1, 40)])
    pose = (0.5, 0.2, 0.3)
    scan = map_to_robot(pose, wall)

    def on_wall(img_pose):
        """벽(검정) 근처에 찍힌 스캔 점(파랑) 픽셀 수. 경로·화살표·출발점 표시는 두 경우 같다."""
        img = render_localization_check(str(tmp_path / "m.yaml"), [(img_pose, scan)], every=1, margin_m=5.0)
        blue = (img[..., 0].astype(int) > 200) & (img[..., 2].astype(int) < 60)
        dark = cv2.dilate((img.max(axis=2) < 60).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        return int((blue & dark).sum())

    good = on_wall(pose)
    bad = on_wall((pose[0], pose[1], pose[2] + math.radians(30)))
    assert good >= 80 and bad < good * 0.4, (good, bad)
