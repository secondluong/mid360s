"""tunnel_hold.hpp, the part of the tunnel hold that is built into Point-LIO,
and the patch that wires it in. Needs g++ and Eigen, so run it in the
container:

    docker exec myview-lidar-bridge-ros bash -c 'cd /opt/myview-relay/scripts && python3 test_tunnel_hold.py'
"""

import importlib.util
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def test_the_arithmetic_built_and_run():
    if not shutil.which("g++") or not os.path.isdir("/usr/include/eigen3"):
        print("      (no g++ or no Eigen here: not run)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        exe = os.path.join(tmp, "test_tunnel_hold")
        built = subprocess.run(["g++", "-std=c++14", "-O1", "-Wall", "-I/usr/include/eigen3", "-I", str(HERE),
                                str(HERE / "test_tunnel_hold.cpp"), "-o", exe], capture_output=True, text=True)
        assert built.returncode == 0, built.stderr[-3000:]
        ran = subprocess.run([exe], capture_output=True, text=True)
        assert ran.returncode == 0 and ran.stdout.strip() == "ok", ran.stdout + ran.stderr


def _patch():
    spec = importlib.util.spec_from_file_location("patch_point_lio", str(HERE / "patch-point-lio.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# As much of upstream's laserMapping.cpp as the patch takes hold of.
UPSTREAM = '''#include "li_initialization.h"
#include <malloc.h>

int main(int argc, char** argv)
{
    ros::Subscriber sub_imu = nh.subscribe(imu_topic, 400, imu_cbk);
    while (status)
    {
            if (!use_imu_as_input)
            {
            }
            /******* Publish odometry downsample *******/
            if (!publish_odometry_without_downsample)
            {
                publish_odometry(pubOdomAftMapped);
            }
    }
}
'''


def _tree(tmp, text=UPSTREAM):
    root = Path(tmp)
    (root / "src").mkdir()
    (root / "include").mkdir()
    (root / "src" / "laserMapping.cpp").write_text(text)
    return root


def test_the_patch_wires_it_in_once():
    patch = _patch()
    with tempfile.TemporaryDirectory() as tmp:
        root = _tree(tmp)
        patch.patch_tunnel_hold(root)
        assert (root / "include" / "tunnel_hold.hpp").read_text() == (HERE / "tunnel_hold.hpp").read_text()
        text = (root / "src" / "laserMapping.cpp").read_text()
        assert text.count('#include "tunnel_hold.hpp"') == 1
        assert text.count('nh.subscribe("/pointlio/pace", 5, pace_cbk)') == 1
        assert text.count('advertise<geometry_msgs::TwistStamped>("/pointlio/paced", 5)') == 1
        # Laid after the scan's points and before the pose goes out, and only with the IMU as an output.
        laid, out = text.index("hold_in_tunnel(pubPaced, lidar_end_time)"), text.index("publish_odometry(pubOdomAftMapped)")
        assert text.index("/******* Publish odometry downsample") > laid and out > laid
        assert "if (!use_imu_as_input)\n            {\n                hold_in_tunnel(" in text
        assert "std::lock_guard<std::mutex> buffers(mtx_buffer);" in text   # the callback is on another thread
        patch.patch_tunnel_hold(root)   # the image built over again
        assert (root / "src" / "laserMapping.cpp").read_text() == text


def test_the_patch_says_so_when_upstream_has_moved():
    patch = _patch()
    with tempfile.TemporaryDirectory() as tmp:
        root = _tree(tmp, UPSTREAM.replace("/******* Publish odometry downsample *******/", "/* publish */"))
        try:
            patch.patch_tunnel_hold(root)
        except SystemExit as e:
            assert "expected once, found 0 times" in str(e), e
        else:
            raise AssertionError("patched a file it does not know")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok  ", name)
