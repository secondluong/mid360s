"""Same-instance loop geometry, continuity and asynchronous handoff. No ROS."""

import math
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import map_frame as mf
from revisit import Frame, History, Loop, Transition


def room():
    rng = np.random.default_rng(5)
    walls = []
    for i in range(24):
        side = rng.integers(-60, 60)
        run = np.arange(rng.integers(-65, 25), 60)
        xy = np.column_stack((run, np.full_like(run, side)))
        walls.extend(xy if i % 2 else xy[:, ::-1])
    xy = np.asarray(walls)*.1+.05
    x, y = np.mgrid[-25:25, -25:25].reshape(2, -1)*.2+.1
    return xy, np.column_stack((x, y, 2.+.4*(x > 2.)))


def visit(xy, top, offset=(0., 0., 0.), t=500.):
    return [Frame(t+i, (i-4.+offset[0], offset[1], offset[2]),
                  xy+offset[:2], top+offset) for i in range(10)]


class RevisitTest(unittest.TestCase):
    def setUp(self):
        self.xy, self.top = room()
        self.ref = visit(self.xy, self.top, t=0.)

    def fit(self, current):
        return mf.match_revisit(self.ref, current[:5], current[5:])

    def test_both_halves_constrain_walls_and_ceiling(self):
        status, loop = self.fit(visit(self.xy, self.top, (-.3, -1.8, -1.5)))
        self.assertEqual(status, "candidate")
        np.testing.assert_allclose(loop.delta, (.3, 1.8, 1.5), atol=1e-5)
        self.assertGreater(loop.after-loop.before, .2)
        self.assertIsNone(self.fit(visit(self.xy, self.top))[1])
        status, loop = self.fit(visit(self.xy, self.top, (0., 0., -.45)))
        self.assertEqual(status, "candidate")
        np.testing.assert_allclose(loop.delta, (0., 0., .45), atol=1e-5)

    def test_disagreement_missing_ceiling_and_stacked_rooms(self):
        cur = visit(self.xy, self.top, (.7, -.4, -.3))
        for bad in (visit(self.xy, self.top, (1.4, -.4, -.3)),
                    visit(self.xy, self.top, (.7, -.4, -.65)),
                    visit(self.xy, self.top[:10], (.7, -.4, -.3))):
            self.assertIsNone(self.fit(cur[:5]+bad[5:])[1])
        self.assertIsNone(self.fit(visit(self.xy, self.top, (.7, -.4, -3.)))[1])
        self.top[:, 2] = 2.
        self.ref = visit(self.xy, self.top, t=0.)
        self.assertEqual(self.fit(visit(self.xy, self.top, (.7, -.4, -1.8)))[0], "storey")
        self.assertIsNone(self.fit(visit(self.xy, self.top, (.7, -.4, -1.8), 90.))[1])

    def test_repeated_bays_veto_a_perfect_fit(self):
        xy = self.xy[::3]*.25
        self.ref = visit(np.vstack((xy, xy+[3., 0.])), self.top, t=0.)
        self.assertEqual(self.fit(visit(xy, self.top, (.3, .5, 0.)))[0], "ambiguous")

    def test_history_requires_departure_and_separates_query_from_reference(self):
        history = History()
        xyz = np.vstack((np.column_stack((self.xy, np.full(len(self.xy), .4))), self.top))

        def feed(start):
            jobs = []
            for i in range(55):
                t = start+i*.2
                job = history.add(t, (i*.2-5., 0., 0.), xyz)
                if job:
                    jobs.append(job)
            return jobs

        self.assertFalse(feed(0.))
        self.assertFalse(feed(100.))  # never left
        history.add(151., (40., 0., 0.), xyz+[40., 0., 0.])
        for i in range(1, 5):
            history.add(151.+i*.2, (40., 0., 0.), xyz+[40., 0., 0.])
        ref, a, b = feed(200.)[0]
        self.assertLess(ref[-1].t, a[0].t-75.)
        self.assertLess(a[-1].t, b[0].t)
        self.assertTrue(history.defer(211., xyz))
        loop = Loop(10., 210., b[-1].pos, 0., (.2, 0., 0.), 0., 1.)
        history.placed(211., loop)
        self.assertFalse(history.defer(212., xyz))
        move, batches = history.release()
        self.assertIs(move, loop)
        self.assertEqual(len(batches), 1)
        self.assertEqual(history.release(), (None, []))
        self.assertFalse(history.recent)
        self.assertLess(history.keys[-1].t, 181.)

    def test_bounded_transition_composes_to_one_rigid_placement(self):
        loop = Loop(0., 100., (43., -17., 1.), math.radians(3.), (1.8, .4, 1.45), .1, .9)
        shift = Transition(loop, 100.)
        pose = (40., -21., 1.)
        transform = mf.IDENTITY
        for i in range(1, 100):
            old = mf.move_point(transform, *pose)
            step = shift.step(100.+i*.1, old)
            transform = mf.shift_frame(transform, *step)
            self.assertLessEqual(math.dist(old, mf.move_point(transform, *pose)), .065001)
            if shift.progress >= 1.:
                break
        np.testing.assert_allclose(mf.move_point(transform, *pose), loop.apply(pose), atol=1e-8)
        self.assertIsNone(Transition(loop, 100.).step(101., pose))

    def test_history_interrupt_keeps_only_old_anchors(self):
        h = History()
        h.keys.append(self.ref[0])
        h.recent.append(self.ref[-1])
        h.last = 10.
        h.hold_until = 19.
        self.assertTrue(h.defer(10., self.top))
        h.add(11., self.ref[0].pos, self.top)
        self.assertFalse(h.recent)
        self.assertFalse(h.defer(11., self.top))
        self.assertEqual(len(h.keys), 1)
        move, batches = h.release()
        self.assertIsNone(move)
        self.assertEqual(len(batches), 1)

    def test_clouds_are_published_once_in_the_final_frame(self):
        node = mf.MapFrame.__new__(mf.MapFrame)
        node.lock = threading.Lock()
        node.boot = node.gen = node.inst = 1
        node.clouds = 1
        node.T = mf.IDENTITY
        node.imu_t = 100.
        node.raw_xy = node.log = node.bridge = node.lost = node.ride_z0 = None
        node.fresh_due = None
        node.late_step = node.smoke = node.leaving = node.fresh = node.refit = node.distant = None
        node.last = dict(x=0., y=0., z=0., stamp=SimpleNamespace(to_sec=lambda: 100.))
        node.pub_cloud = Mock()
        node.fusion = mf.Fusion()
        node.open_height = mf.OpenHeight()
        node._drawn_before = lambda z: False
        node._revisit_safe = lambda now: True
        node.revisit = History()
        node.revisit.hold_until = 105.
        msg = SimpleNamespace(header=SimpleNamespace(stamp=node.last["stamp"]))
        data = np.array([[.5, 0., 1.]])
        loop = Loop(0., 100., (0., 0., 0.), 0., (1., 0., 0.), .2, .9)
        with patch.multiple(mf, ACT=True, REVISIT="true", cloud_xyz=lambda msg: data,
                            xyz_cloud=lambda header, xyz: xyz):
            node.on_cloud(msg)
            node.revisit.placed(100., loop)
            node.revisit_shift = Transition(loop, 100.)
            node.on_cloud(msg)
            node.pub_cloud.publish.assert_not_called()
            node.revisit_shift = None
            node.on_cloud(msg)
            node.pub_cloud.publish.assert_called_once()
            np.testing.assert_allclose(node.pub_cloud.publish.call_args[0][0],
                                       [[.5, 0., 1.], [1.5, 0., 1.]])
            self.assertFalse(node.revisit.buffer)

    def test_offline_adjustment_holds_anchors_and_rotates_future_poses(self):
        from replay_revisit import adjust

        track = np.zeros((151, 8))
        track[:, 0] = np.arange(len(track))
        track[:, 1] = np.arange(len(track))*.5
        track[40:51, 1] = track[40, 1]
        track[51:, 1] -= 5.
        track[:, 7] = 1.
        loop = Loop(10., 100., (45., 0., 0.), math.radians(2.), (1., 0., .5), .2, .9)
        np.testing.assert_array_equal(adjust(track, []), track)
        result = adjust(track, [loop])
        np.testing.assert_allclose(result[:11], track[:11])
        np.testing.assert_allclose(np.diff(result[40:51, 1:], axis=0), 0., atol=1e-10)
        np.testing.assert_allclose(result[88:, 1:4], loop.apply(track[88:, 1:4]))
        np.testing.assert_allclose(result[88:, 6], math.sin(loop.yaw/2))
        self.assertLess(np.linalg.norm(np.diff(result[:, 1:4]-track[:, 1:4], axis=0), axis=1).max(), .06)
        with self.assertRaises(ValueError):
            adjust(track, [loop._replace(ref=97.)])

    def test_late_worker_cannot_commit_after_reset_or_in_watch_mode(self):
        for action in ("reset", "stale", "frame_changed", "blind", "watch", "apply"):
            node = mf.MapFrame.__new__(mf.MapFrame)
            node.lock = threading.Lock()
            node.boot = node.gen = node.inst = 1
            node.fusion, node.T, node.log = object(), mf.IDENTITY, None
            node.imu_t = 100.
            node.last = dict(x=0., y=0., z=0., stamp=SimpleNamespace(to_sec=lambda: 100.))
            node.open_height = mf.OpenHeight()
            node.revisit = History()
            node.revisit.add = lambda *args: ([], [], [])
            node._revisit_safe = lambda now: True
            started, release = threading.Event(), threading.Event()
            loop = Loop(0., 100., (0., 0., 0.), 0., (.4, 0., 0.), .2, .9)

            def slow(*args):
                started.set()
                release.wait(3)
                return "candidate", loop

            mode = "watch" if action == "watch" else "true"
            with patch.object(mf, "REVISIT", mode), patch.object(mf, "match_revisit", slow):
                with node.lock:
                    node._observe_revisit(100., loop.pivot, self.top)
                self.assertTrue(started.wait(2))
                with node.lock:
                    if action == "reset":
                        node._forget_revisit()
                    elif action == "stale":
                        node.imu_t += 6.
                    elif action == "frame_changed":
                        node.T = (mf.IDENTITY[0], (1., 0., 0.))
                    elif action == "blind":
                        node._revisit_safe = lambda now: False
                release.set()
                node.revisit_worker.join(3)
                self.assertFalse(node.revisit_worker.is_alive())
                self.assertIsNone(node.revisit_job)
                self.assertEqual(node.revisit_shift is not None, action == "apply")


if __name__ == "__main__":
    unittest.main()
