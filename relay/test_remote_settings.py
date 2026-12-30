"""Run without ROS: python3 relay/test_remote_settings.py."""
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import myview_settings as ms
import remote_settings as remote


class SettingsTest(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        env = patch.dict(os.environ, {"MYVIEW_SETTINGS_DIR": root.name, "RECORD_TEST": "false",
                                     "LIDAR_BAG_DIR": os.path.join(root.name, "bags"),
                                     "RECORD_TEST_LOG_DIR": os.path.join(root.name, "logs")},
                         clear=True)
        env.start()
        self.addCleanup(env.stop)
        ms.save({"deviceId": "demo", "host": "10.0.0.2", "enabled": True})

    def apply(self, **settings):
        return remote.handle({"type": "settings:set", "requestId": "test", "settings": settings})

    def test_presets_custom_and_record(self):
        for name, numbers in ms.CLOUD_QUALITY.items():
            reply = self.apply(cloudQuality=name, **numbers)
            self.assertTrue(reply["ok"])
            self.assertEqual(reply["settings"], dict(numbers, recordTest=False, cloudQuality=name))
        custom = dict(cloudQuality="custom", cloudVoxel=0.05, cloudMaxPoints=100000, cloudHz=0.2)
        self.assertTrue(self.apply(**custom, recordTest=True)["ok"])
        self.assertTrue(ms.record_on())
        self.assertEqual(remote.snapshot(), dict(custom, recordTest=True))
        with patch.object(ms, "save", side_effect=AssertionError("unnecessary relay restart")):
            self.assertTrue(self.apply(**custom, recordTest=True)["ok"])
            self.assertTrue(self.apply(recordTest=False)["ok"])
        self.assertFalse(ms.record_on())
        self.assertEqual(ms.load()["deviceId"], "demo")
        self.assertEqual(ms.load()["host"], "10.0.0.2")

    def test_rejected_changes(self):
        start = remote.snapshot()
        for invalid in ({"enabled": False}, {"recordTest": 1}, {"cloudHz": 10},
                        dict(start, cloudQuality="custom", cloudVoxel=0.01, recordTest=True),
                        dict(start, cloudQuality="custom", cloudHz=21),
                        dict(start, cloudQuality="custom", cloudMaxPoints=501.5)):
            self.assertFalse(self.apply(**invalid)["ok"])
            self.assertEqual(remote.snapshot(), start)
        with patch.object(ms, "set_record", side_effect=OSError("disk")):
            self.assertFalse(self.apply(recordTest=True)["ok"])

    def test_remote_test_data(self):
        keep = os.path.join(ms.bag_dir(), "keep")
        os.makedirs(keep)
        for name in ("walk.bag", "new.bag.active", "keep/saved.bag"):
            with open(os.path.join(ms.bag_dir(), name), "wb") as f:
                f.write(b"test")
        info = remote.handle({"type": "testData:get", "requestId": "view"})
        self.assertTrue(info["ok"])
        self.assertEqual(info["record"]["files"], 2)
        self.assertEqual(info["record"]["keptFiles"], 1)
        self.assertEqual(set(info), {"type", "requestId", "record", "ok"})
        clear = {"type": "testData:clear", "requestId": "clear"}
        self.assertFalse(remote.handle(clear)["ok"])
        self.assertFalse(remote.handle(dict(clear, kept="false"))["ok"])
        done = remote.handle(dict(clear, kept=False))
        self.assertEqual((done["removed"], done["freedBytes"], done["busy"]), (1, 4, 1))
        self.assertEqual(done["record"]["keptFiles"], 1)
        done = remote.handle(dict(clear, kept=True))
        self.assertEqual(done["record"]["keptFiles"], 0)
        self.assertEqual(done["record"]["files"], 1)
        with patch.object(ms, "record_view", side_effect=OSError("disk")):
            self.assertFalse(remote.handle({"type": "testData:get", "requestId": "view"})["ok"])

    def test_socket(self):
        requests = iter(["not json", '{"action":"stop"}', json.dumps({
            "type": "settings:set", "requestId": "a", "settings": {"recordTest": True},
        }), '{"type":"testData:get","requestId":"b"}', ""])
        replies = []

        class Socket:
            def send(self, message):
                replies.append(json.loads(message))

            def recv(self):
                return next(requests)

        remote.listen(Socket(), lambda: True, TimeoutError)
        self.assertEqual([m["type"] for m in replies], ["settings:report", "settings:ack", "testData:result"])
        self.assertTrue(replies[0]["testData"])
        self.assertTrue(replies[2]["record"]["on"])
        self.assertEqual(replies[1]["requestId"], "a")
        self.assertEqual(set(replies[0]["settings"]),
                         {"recordTest", "cloudQuality", "cloudHz", "cloudVoxel", "cloudMaxPoints"})
        self.assertTrue(replies[1]["settings"]["recordTest"])


if __name__ == "__main__":
    unittest.main()
