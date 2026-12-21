#!/usr/bin/env python3
"""Rewrite Point-LIO livox_ros_driver → livox_ros_driver2 and Release/OMP,
bound its queues for a live lidar, let it start on a device that is
turning (patch_start_in_motion), and put its buffers under their lock
(patch_buffer_lock)."""

import sys
from pathlib import Path


def patch_livox_names(root: Path) -> None:
    suffixes = {".cpp", ".h", ".hpp", ".xml", ".txt", ".cmake"}
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix not in suffixes and path.name not in {"CMakeLists.txt", "package.xml"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        new = text.replace("livox_ros_driver2", "___LIVOX_DRV2___")
        new = new.replace("livox_ros_driver/CustomMsg", "livox_ros_driver2/CustomMsg")
        new = new.replace("livox_ros_driver::", "livox_ros_driver2::")
        new = new.replace(
            "<build_depend>livox_ros_driver</build_depend>",
            "<build_depend>livox_ros_driver2</build_depend>",
        )
        new = new.replace(
            "<run_depend>livox_ros_driver</run_depend>",
            "<run_depend>livox_ros_driver2</run_depend>",
        )
        new = new.replace(
            "<exec_depend>livox_ros_driver</exec_depend>",
            "<exec_depend>livox_ros_driver2</exec_depend>",
        )
        new = new.replace(" livox_ros_driver\n", " livox_ros_driver2\n")
        new = new.replace("___LIVOX_DRV2___", "livox_ros_driver2")
        if new != text:
            path.write_text(new, encoding="utf-8")
            print("patched", path)


def patch_live_queues(root: Path) -> None:
    """A live Mid-360 must drop scans it cannot keep up with.

    Upstream Point-LIO subscribes with a queue of 200000 and appends every
    scan to an unbounded deque. That is for rosbag playback. On the board,
    once matching falls behind, the deque retains every frame until the
    process is ~14 GB and the kernel OOM-kills it. SSH and the viewer stall
    while memory is being reclaimed; ping still answers.
    """
    mapping = root / "src" / "laserMapping.cpp"
    text = mapping.read_text(encoding="utf-8")
    text2 = text.replace(
        "nh.subscribe(lid_topic, 200000,",
        "nh.subscribe(lid_topic, 2,",
    ).replace(
        "nh.subscribe(imu_topic, 200000,",
        "nh.subscribe(imu_topic, 400,",
    )
    lines = []
    for line in text2.splitlines(keepends=True):
        if "advertise" in line and ", 1000)" in line:
            line = line.replace(", 1000)", ", 2)")
        lines.append(line)
    text2 = "".join(lines)
    if text2 != text:
        mapping.write_text(text2, encoding="utf-8")
        print("patched", mapping, "subscriber/publisher queues")

    init = root / "src" / "li_initialization.cpp"
    src = init.read_text(encoding="utf-8")
    if "drop_old_lidar_frames" not in src:
        src = src.replace(
            "std::deque<sensor_msgs::Imu::Ptr> imu_deque;\n",
            "std::deque<sensor_msgs::Imu::Ptr> imu_deque;\n"
            "\n"
            "// Live lidar: keep the newest frames only. Two scans is enough\n"
            "// for sync; anything older is already late for the filter.\n"
            "static void drop_old_lidar_frames()\n"
            "{\n"
            "    while (lidar_buffer.size() >= 2)\n"
            "    {\n"
            "        lidar_buffer.pop_front();\n"
            "        if (!time_buffer.empty()) time_buffer.pop_front();\n"
            "    }\n"
            "}\n",
            1,
        )
        src = src.replace(
            "lidar_buffer.push_back(",
            "drop_old_lidar_frames(); lidar_buffer.push_back(",
        )
        src = src.replace(
            "lidar_buffer.emplace_back(",
            "drop_old_lidar_frames(); lidar_buffer.emplace_back(",
        )
        src = src.replace(
            "imu_deque.emplace_back(msg);",
            "while (imu_deque.size() >= 400) imu_deque.pop_front();\n"
            "    imu_deque.emplace_back(msg);",
            1,
        )
        init.write_text(src, encoding="utf-8")
        print("patched", init, "bounded lidar/imu buffers")


def replace_once(path: Path, old: str, new: str) -> None:
    """Upstream is cloned unpinned: say so if it has moved from under a patch."""
    text = path.read_text(encoding="utf-8")
    if text.count(old) != 1:
        raise SystemExit(f"patch-point-lio: {path.name}: expected once, found {text.count(old)} times: {old!r}")
    path.write_text(text.replace(old, new), encoding="utf-8")


def patch_start_in_motion(root: Path) -> None:
    """A Point-LIO started on somebody walking must not lay its map tilted.

    Upstream takes the mean of the accelerometer over its first three scans
    (0.3 s) for "down", and lays the third scan at that attitude as the start
    of its map. The device lying still, that is right. Worn by somebody
    walking (map_frame.py restarts Point-LIO in mid-mission; so do the
    watchdogs) the trunk turns 0.5-1 rad/s, and the mean is where "down" was
    0.2 s earlier: 3.4 deg from where it is at the median, 10 deg in one
    start of ten, on a recorded walk -- with lio_imu.py handing it gravity
    alone, and twice that without. The whole map then lies that far off
    level, and gravity pulls the estimate sideways wherever the lidar does
    not hold it: it slid 3-40 m in corridors and lift cars.

    So each sample is also carried by the gyro to where the device is at the
    last one. When that differs from the plain mean by more than
    INIT_CARRY_MIN_DEG the device is turning, the carried one is used, and
    the first scan's points are turned by the gyro to the scan's end before
    they are laid. Held still, nothing changes.
    mapping/init_carry_down: false leaves it as upstream.

    Replayed (replay-walk.sh, REPLAY_KILL_AT) on that walk, killed at twelve
    moments of it, lio_imu.py on both times: upstream ended a median 1.5 m
    from the same walk not killed, three times of thirteen 7-20 m, once
    missing a lift ride; its restarted map lay a median 2.3 deg off level, at
    worst 11.6. With this: 0.7 m, 28 of 29 within 2.1 m, no ride missed;
    1.3 deg, at worst 3.1 (one started lying still reads 0.5-1.0 by the same
    measure). Not a cure: the one left of the 29 started 1 deg off, leant
    to 2.6 within ten seconds (why is not known), slid 3.5 m in a corridor
    90 s later and ended 4.6 m out. And what lio_imu.py hands over as "down"
    is itself 1 deg off on a walker at the median and up to 3.6 (see there);
    this can do no better than what it is given. Not killed, the two give the
    same poses to the last digit, and a walk with Point-LIO restarted twice
    in a lift car, the wearer standing, comes out within 0.16 m.

    The anchors below are those of hku-mars/Point-LIO 4b86a46. If upstream
    has moved and one is not found, this stops the build rather than leave
    the start half patched: build with POINT_LIO_REF set to a tag or branch
    that still has them, or bring the anchors up to date.
    """
    header = root / "src" / "IMU_Processing.h"
    if "carried_acc" in header.read_text(encoding="utf-8"):
        return
    replace_once(
        header,
        "#define MAX_INI_COUNT (100)\n",
        "#define MAX_INI_COUNT (100)\n"
        "#define INIT_CARRY_MIN_DEG (0.5)   // less between the two means: the device is held still\n",
    )
    replace_once(
        header,
        "  V3D    mean_acc;\n",
        "  V3D    mean_acc;\n"
        "  // The accelerometer's samples of the start, each carried by the gyro to\n"
        "  // where the device is at the last of them (see IMU_init).\n"
        "  V3D    carried_acc = V3D(0, 0, 0);\n"
        "  int    carried_n = 0;\n"
        "  double carried_stamp = 0.0;\n"
        "  bool   carried = false;   // and that was used: the device was turning\n",
    )
    source = root / "src" / "IMU_Processing.cpp"
    replace_once(
        source,
        "  imu_need_init_    = true;\n  init_iter_num     = 1;\n",
        "  imu_need_init_    = true;\n  init_iter_num     = 1;\n"
        "  carried_acc       = V3D(0, 0, 0);\n"
        "  carried_n         = 0;\n"
        "  carried_stamp     = 0.0;\n"
        "  carried           = false;\n",
    )
    replace_once(
        source,
        "    cur_gyr << gyr_acc.x, gyr_acc.y, gyr_acc.z;\n",
        "    cur_gyr << gyr_acc.x, gyr_acc.y, gyr_acc.z;\n"
        "\n"
        "    // meas.imu still holds the scans before this one: each sample once.\n"
        "    double stamp = imu->header.stamp.toSec();\n"
        "    if (stamp > carried_stamp)\n"
        "    {\n"
        "      if (carried_n > 0)\n"
        "      {\n"
        "        // A direction fixed in the world, seen from the turning device.\n"
        "        double dt = std::min(stamp - carried_stamp, 0.05);\n"
        "        carried_acc = Exp(cur_gyr, dt).transpose() * carried_acc;\n"
        "      }\n"
        "      carried_acc += cur_acc;\n"
        "      carried_n ++;\n"
        "      carried_stamp = stamp;\n"
        "    }\n",
    )
    replace_once(
        source,
        "        if (init_iter_num > MAX_INI_COUNT)\n        {\n",
        "        if (init_iter_num > MAX_INI_COUNT)\n        {\n"
        "          bool carry = true;\n"
        "          ros::param::param<bool>(\"~mapping/init_carry_down\", carry, true);\n"
        "          if (carry && carried_n > 0 && mean_acc.norm() > 1e-6 && carried_acc.norm() > 1e-6)\n"
        "          {\n"
        "            V3D down = carried_acc.normalized();\n"
        "            double off = std::acos(std::max(-1.0, std::min(1.0, down.dot(mean_acc.normalized())))) * 57.29578;\n"
        "            if (off > INIT_CARRY_MIN_DEG)\n"
        "            {\n"
        "              ROS_WARN(\"started on a device that is turning: down taken where the gyro carried it, \"\n"
        "                       \"%.1f deg from the mean of the accelerometer\", off);\n"
        "              mean_acc = down * mean_acc.norm();\n"
        "              carried = true;\n"
        "            }\n"
        "          }\n",
    )
    mapping = root / "src" / "laserMapping.cpp"
    replace_once(
        mapping,
        "int main(int argc, char** argv)\n{\n",
        "// The scan the map starts from is laid as one, at the attitude the device\n"
        "// has at its end. Started on a wearer who is turning, bring each point there\n"
        "// by the gyro first: at 1 rad/s its first points are 6 deg from its last.\n"
        "static void turn_first_scan_to_its_end(const MeasureGroup &meas, PointCloudXYZI::Ptr &scan)\n"
        "{\n"
        "    std::vector<double> stamps;   // newest first\n"
        "    std::vector<M3D> to_end;      // from the device as it is at that sample to as it is at the scan's end\n"
        "    M3D turn = Eye3d;\n"
        "    double later = meas.lidar_last_time;\n"
        "    for (auto it = meas.imu.rbegin(); it != meas.imu.rend(); ++it)\n"
        "    {\n"
        "        double stamp = (*it)->header.stamp.toSec();\n"
        "        if (stamp > later) continue;\n"
        "        V3D gyr((*it)->angular_velocity.x, (*it)->angular_velocity.y, (*it)->angular_velocity.z);\n"
        "        turn = turn * Exp(gyr, std::min(later - stamp, 0.05)).transpose();\n"
        "        stamps.push_back(stamp);\n"
        "        to_end.push_back(turn);\n"
        "        later = stamp;\n"
        "        if (stamp < meas.lidar_beg_time) break;\n"
        "    }\n"
        "    if (stamps.empty()) return;\n"
        "    for (auto &point : scan->points)\n"
        "    {\n"
        "        double t = meas.lidar_beg_time + point.curvature / 1000.0;\n"
        "        size_t k = 0;\n"
        "        while (k + 1 < stamps.size() && stamps[k] > t) k++;\n"
        "        V3D p = Lidar_R_wrt_IMU * V3D(point.x, point.y, point.z) + Lidar_T_wrt_IMU;\n"
        "        p = Lidar_R_wrt_IMU.transpose() * (to_end[k] * p - Lidar_T_wrt_IMU);\n"
        "        point.x = p(0);\n"
        "        point.y = p(1);\n"
        "        point.z = p(2);\n"
        "    }\n"
        "}\n"
        "\n"
        "int main(int argc, char** argv)\n{\n",
    )
    replace_once(
        mapping,
        "            if(!init_map)\n            {\n",
        "            if(!init_map)\n            {\n"
        "                if (p_imu->carried) turn_first_scan_to_its_end(Measures, feats_undistort);\n",
    )
    print("patched", source, header, mapping, "start in motion")


def patch_buffer_lock(root: Path) -> None:
    """The scans and IMU samples waiting for the filter are handed over under a lock.

    Upstream fills lidar_buffer, time_buffer and imu_deque from the callbacks
    of an AsyncSpinner's threads and empties them in main()'s loop, and has
    every mtx_buffer.lock() commented out. Two threads in one std::deque is
    undefined behaviour at any time; with patch_live_queues the callbacks
    pop as well, once the loop is two scans behind, and then both threads pop
    the same front: time_buffer is popped empty, and the next front() reads
    whatever is in memory past it.

    It came once, the device lying still on a desk and the board busy with a
    replay: one pose stamped 0.1 s (a scan's time read as 0), the filter then
    stepped 1.8e9 s to the next scan, and every pose after 1e17 m away. That it
    was this is from reading the code: it was not made to happen again.

    So each callback holds mtx_buffer, and the loop holds it from after
    spinOnce() (which runs callbacks itself) to before it sleeps. Callbacks
    wait meanwhile, their messages in the subscribers' queues, where
    patch_live_queues has bounded them.

    And the callbacks no longer drop the scan sync_packages has taken and is
    waiting for IMU samples with (lidar_pushed): it popped the front again
    when done, which by then was a scan not yet looked at.
    """
    init = root / "src" / "li_initialization.cpp"
    if "buffers(mtx_buffer)" in init.read_text(encoding="utf-8"):
        return
    text = init.read_text(encoding="utf-8")
    locks = text.count("    // mtx_buffer.lock();\n")
    if locks != 3:
        raise SystemExit(f"patch-point-lio: {init.name}: expected 3 callbacks with their lock commented out, found {locks}")
    init.write_text(
        text.replace("    // mtx_buffer.lock();\n", "    std::lock_guard<std::mutex> buffers(mtx_buffer);\n"),
        encoding="utf-8",
    )
    replace_once(
        init,
        "    while (lidar_buffer.size() >= 2)\n"
        "    {\n"
        "        lidar_buffer.pop_front();\n"
        "        if (!time_buffer.empty()) time_buffer.pop_front();\n"
        "    }\n",
        "    // Not the one sync_packages has taken: it pops that itself.\n"
        "    size_t taken = lidar_pushed ? 1 : 0;\n"
        "    while (lidar_buffer.size() >= 2 + taken)\n"
        "    {\n"
        "        lidar_buffer.erase(lidar_buffer.begin() + taken);\n"
        "        if (time_buffer.size() > taken) time_buffer.erase(time_buffer.begin() + taken);\n"
        "    }\n",
    )
    mapping = root / "src" / "laserMapping.cpp"
    replace_once(
        mapping,
        "        ros::spinOnce();\n        if(sync_packages(Measures)) \n",
        "        ros::spinOnce();\n"
        "        // Held while the buffers are read; not across spinOnce(), whose callbacks take it.\n"
        "        std::unique_lock<std::mutex> buffers(mtx_buffer);\n"
        "        if(sync_packages(Measures)) \n",
    )
    replace_once(
        mapping,
        "        status = ros::ok();\n        loop_rate.sleep();\n",
        "        buffers.unlock();\n        status = ros::ok();\n        loop_rate.sleep();\n",
    )
    print("patched", init, mapping, "buffers under their lock")


def patch_tunnel_hold(root: Path) -> None:
    """In a tunnel the filter's speed along it is held by the wearer's steps.

    What it is for, and the arithmetic, are in tunnel_hold.hpp beside this
    script, which is put in Point-LIO's include/. Here it is wired in:
    laserMapping.cpp hears map_frame.py on /pointlio/pace (twist.linear: the
    wearer's speed by his steps in m/s or -1, how good that is, the most it
    can be; twist.angular: x 1 in a tunnel, y which way he was going when
    this Point-LIO was started, rad in its frame, or -10) and lays it on the
    filter after each scan's points, before the pose goes out. What it did goes out on
    /pointlio/paced for the ride log: twist.linear the filter's velocity
    after; twist.angular which was laid (tunnel_hold::Kind), which way it
    has the wearer going (rad in its frame, -10: not known), and how far
    from its frame's own it has "down" (rad).

    With nobody on /pointlio/pace, or out of a tunnel, nothing is laid:
    Point-LIO as it was. Only with the IMU as an output of the filter
    (use_imu_as_input: false), as it is run here.
    """
    ours = Path(__file__).with_name("tunnel_hold.hpp")
    if not ours.is_file():
        raise SystemExit(f"patch-point-lio: {ours} is not there: it goes with this script")
    (root / "include" / "tunnel_hold.hpp").write_text(ours.read_text(encoding="utf-8"), encoding="utf-8")
    mapping = root / "src" / "laserMapping.cpp"
    if "tunnel_hold" in mapping.read_text(encoding="utf-8"):
        return
    replace_once(
        mapping,
        '#include "li_initialization.h"\n',
        '#include "li_initialization.h"\n'
        "#include <geometry_msgs/TwistStamped.h>\n"
        '#include "tunnel_hold.hpp"\n',
    )
    replace_once(
        mapping,
        "int main(int argc, char** argv)\n",
        "// Held along a tunnel by the wearer's steps (tunnel_hold.hpp).\n"
        "tunnel_hold::Pace pace_said;\n"
        "tunnel_hold::Way way_kept;\n"
        "double held_last = -1.0;\n"
        "\n"
        "void pace_cbk(const geometry_msgs::TwistStamped::ConstPtr &msg)\n"
        "{\n"
        "    std::lock_guard<std::mutex> buffers(mtx_buffer);   // the loop reads it under this\n"
        "    pace_said.t = msg->header.stamp.toSec();\n"
        "    pace_said.speed = msg->twist.linear.x;\n"
        "    pace_said.sigma = msg->twist.linear.y;\n"
        "    pace_said.most = msg->twist.linear.z;\n"
        "    pace_said.tunnel = msg->twist.angular.x > 0.5;\n"
        "    pace_said.hint = msg->twist.angular.y;\n"
        "}\n"
        "\n"
        "void hold_in_tunnel(const ros::Publisher &pubPaced, double now)\n"
        "{\n"
        "    Eigen::Vector3d v = kf_output.x_.vel, down = kf_output.x_.gravity;\n"
        "    Eigen::Matrix3d turned = kf_output.x_.rot;\n"
        "    way_kept.see(pace_said, now, v, down, atan2(turned(1, 0), turned(0, 0)));\n"
        "    Eigen::Matrix3d h;\n"
        "    Eigen::Vector3d z;\n"
        "    int rows = 0;\n"
        "    double sigma = 0.0;\n"
        "    int kind = tunnel_hold::measure(pace_said, now, v, down, way_kept, h, z, rows, sigma);\n"
        "    if (kind != tunnel_hold::NONE)\n"
        "    {\n"
        "        if (kind != tunnel_hold::MOST && held_last > 0.0 && now > held_last && now - held_last < 1.0)\n"
        "        {\n"
        "            tunnel_hold::loosen<30>(kf_output.P_, down, now - held_last);\n"
        "        }\n"
        "        Eigen::Matrix<double, 30, 1> dx;\n"
        "        tunnel_hold::lay<30>(kf_output.P_, h, z, rows, sigma, dx);\n"
        "        kf_output.x_.boxplus(dx);\n"
        "        Eigen::Vector3d g = kf_output.x_.gravity;\n"
        "        kf_output.x_.gravity = g * (G_m_s2 / g.norm());   // its length is known\n"
        "    }\n"
        "    held_last = now;\n"
        "    if (fabs(now - pace_said.t) > tunnel_hold::STALE_S)\n"
        "    {\n"
        "        return;   // nobody is saying anything: nothing to report\n"
        "    }\n"
        "    geometry_msgs::TwistStamped said;\n"
        "    said.header.stamp = ros::Time().fromSec(now);\n"
        "    said.twist.linear.x = kf_output.x_.vel(0);\n"
        "    said.twist.linear.y = kf_output.x_.vel(1);\n"
        "    said.twist.linear.z = kf_output.x_.vel(2);\n"
        "    said.twist.angular.x = kind;\n"
        "    said.twist.angular.y = way_kept.known ? atan2(way_kept.d(1), way_kept.d(0)) : -10.0;\n"
        "    said.twist.angular.z = acos(std::min(1.0, -kf_output.x_.gravity(2) / G_m_s2));\n"
        "    pubPaced.publish(said);\n"
        "}\n"
        "\n"
        "int main(int argc, char** argv)\n",
    )
    replace_once(
        mapping,
        "    ros::Subscriber sub_imu = nh.subscribe(imu_topic, 400, imu_cbk);\n",
        "    ros::Subscriber sub_imu = nh.subscribe(imu_topic, 400, imu_cbk);\n"
        '    ros::Subscriber sub_pace = nh.subscribe("/pointlio/pace", 5, pace_cbk);\n'
        '    ros::Publisher pubPaced = nh.advertise<geometry_msgs::TwistStamped>("/pointlio/paced", 5);\n',
    )
    replace_once(
        mapping,
        "            /******* Publish odometry downsample *******/\n",
        "            if (!use_imu_as_input)\n"
        "            {\n"
        "                hold_in_tunnel(pubPaced, lidar_end_time);   // before the pose goes out\n"
        "            }\n"
        "            /******* Publish odometry downsample *******/\n",
    )
    print("patched", mapping, "held along a tunnel by the steps")


def patch_cmake(root: Path) -> None:
    cmake = root / "CMakeLists.txt"
    text = cmake.read_text(encoding="utf-8")
    text = text.replace('SET(CMAKE_BUILD_TYPE "Debug")', 'SET(CMAKE_BUILD_TYPE "Release")')
    text = text.replace(
        "add_definitions(-DMP_PROC_NUM=1)",
        "add_definitions(-DMP_EN)\n  add_definitions(-DMP_PROC_NUM=4)",
    )
    cmake.write_text(text, encoding="utf-8")
    print("patched", cmake, "build-type/omp")


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: patch-point-lio.py POINT_LIO_DIR", file=sys.stderr)
        return 2
    root = Path(sys.argv[1])
    if not root.is_dir():
        print("not a directory:", root, file=sys.stderr)
        return 1
    patch_livox_names(root)
    patch_cmake(root)
    patch_live_queues(root)
    patch_start_in_motion(root)
    patch_buffer_lock(root)
    patch_tunnel_hold(root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
