"""Live viewer protocol checks, with no ROS master, disk or external clients."""

import time
import unittest

import numpy as np
from aiohttp.test_utils import TestClient, TestServer

import server


class LiveViewer(unittest.IsolatedAsyncioTestCase):
    async def test_fresh_greeting_reset_and_stall(self):
        h = server.Hub(.1, 1000)
        h._odom_frame = "map-1"
        h._last_odom_at = time.monotonic()
        h._raw_pose = dict(p=[2., 3., 1.], q=[0., 0., 2**-.5, 2**-.5])
        self.assertTrue(h.reset_map())
        np.testing.assert_allclose(h.rebase_points([[2., 4., 1.]]), [[1., 0., 0.]], atol=1e-6)
        for i in range(300):
            h.on_sight(dict(state="blind", seconds=i, frame=h._odom_frame, at=[2., 4., 1.]))
        async with TestClient(TestServer(server.build_app(h))) as c:
            ws = await c.ws_connect("/ws")
            hello, pose, sight = [await ws.receive_json(timeout=2) for _ in range(3)]
            self.assertTrue(hello["ready"])
            self.assertEqual(pose["p"], [0, 0, 0])
            self.assertEqual(sight["seconds"], 299)
            self.assertEqual(sight["at"], [1., 0., 0.])
            self.assertEqual((await ws.receive_json(timeout=2))["type"], "walls")
            h._last_odom_at -= 2
            status = await (await c.get("/api/status")).json()
            self.assertFalse(status["ready"])
            h.on_sight(dict(state="clear", frame=h._odom_frame))
            self.assertEqual((await ws.receive_json(timeout=2))["state"], "clear")
            h.bump_session("pointlio-restart")
            self.assertEqual((await ws.receive_json(timeout=2))["type"], "mapSession")
            self.assertFalse(h.reset_map())
            await ws.close()

    def test_voxel_order_capacity_and_confirmed_delivery(self):
        h = server.Hub(.1, 4)
        pts = np.array([[i, 0, 0] for i in range(6)], np.float32)
        h.map.add_points(pts, return_added=False)
        self.assertEqual(h.map.stats(), (4, 0))
        self.assertEqual(len(h.map.add_points(pts[3:])), 0)
        keys, chunk = h.take_cloud_chunk(2)
        np.testing.assert_allclose(chunk[:, 0], [5.05, 4.05])
        h.note_inflight(keys, chunk, 2)
        np.testing.assert_allclose(h.take_cloud_chunk()[1][:, 0], [3.05, 2.05])
        h.ack_cloud()
        self.assertEqual(h.map.stats(), (4, 0))
        h.ack_cloud()
        self.assertEqual(h.map.stats(), (2, 0))
        keys, chunk = h.take_cloud_chunk(1)
        h.note_inflight(keys, chunk, 1)
        self.assertTrue(h.expire_inflight(timeout=0))
        self.assertEqual(h.take_cloud_chunk(1)[0], keys)
        self.assertEqual(h.map.discard_points(chunk), 1)
        h.map.add_pose(0, 0, 0)
        self.assertEqual(h.map.stats(), (1, 1))
        h.map.clear()
        self.assertEqual(h.map.stats(), (0, 0))


if __name__ == "__main__":
    unittest.main()
