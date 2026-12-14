import csv
import tempfile
import unittest
from pathlib import Path
from traffic.core import Calibration, CrossingCounter, Detection, Tracker
from traffic.cli import replay


def d(x, y=0, label="car"):
    return Detection(label, x, y)


class TrafficTests(unittest.TestCase):
    def test_projection(self):
        self.assertEqual(Calibration([[2,0,0],[0,2,0],[0,0,1]]).project(3,4), (6,8))

    def test_perspective(self):
        self.assertEqual(Calibration([[1,0,0],[0,1,0],[0.5,0,1]]).project(2,4), (1,2))

    def test_singular(self):
        with self.assertRaises(ValueError):
            Calibration([[0,0,0],[0,0,0],[0,0,0]])

    def test_speed(self):
        tr = Tracker(max_gap=2)
        first = tr.update(0, [d(0)])[0]
        second = tr.update(0.5, [d(2)])[0]
        self.assertEqual(first.track_id, second.track_id)
        self.assertIsNone(first.speed_mps)
        self.assertEqual(second.speed_mps, 4)

    def test_one_to_one(self):
        tr = Tracker()
        tr.update(0, [d(0), d(2)])
        observations = tr.update(0.1, [d(1)])
        self.assertEqual(len(observations), 1)

    def test_global_matching(self):
        tr = Tracker(gate_m=2)
        tr.update(0, [d(0), d(2)])
        obs = tr.update(0.1, [d(1), d(-1)])
        self.assertEqual([(o.track_id,o.x) for o in obs], [(1,-1),(2,1)])

    def test_class_gate(self):
        tr = Tracker()
        tr.update(0, [d(0)])
        self.assertEqual(tr.update(0.1, [d(0,label="bus")])[0].track_id, 2)

    def test_distance_gate(self):
        tr = Tracker(gate_m=1)
        tr.update(0, [d(0)])
        self.assertEqual(tr.update(0.1, [d(4)])[0].track_id, 2)

    def test_occlusion_recovery(self):
        tr = Tracker(max_gap=1, gate_m=1.5)
        tr.update(0, [d(0)])
        tr.update(0.2, [d(1)])
        self.assertEqual(tr.update(0.4, []), [])
        self.assertEqual(tr.update(0.8, [d(4)])[0].track_id, 1)

    def test_expiration(self):
        tr = Tracker(max_gap=0.5)
        tr.update(0, [d(0)])
        self.assertEqual(tr.update(1, [d(0)])[0].track_id, 2)

    def test_crossing_identity(self):
        tr = Tracker(max_gap=2, gate_m=3)
        tr.update(0, [d(0), d(6)])
        tr.update(1, [d(2), d(4)])
        obs = tr.update(2, [d(2), d(4)])
        self.assertEqual([(o.track_id,o.x) for o in obs], [(1,4),(2,2)])

    def test_duplicate_time(self):
        tr = Tracker()
        tr.update(1, [])
        with self.assertRaises(ValueError):
            tr.update(1, [])

    def test_crossing_interpolation(self):
        tr = Tracker(max_gap=2)
        counter = CrossingCounter(1)
        counter.update(tr.update(0,[d(0)]))
        counter.update(tr.update(1,[d(2)]))
        event = list(counter.headways())[0]
        self.assertEqual(event["time_s"],0.5)
        self.assertIsNone(event["headway_s"])

    def test_headway_distinct_ids(self):
        tr = Tracker(max_gap=2, gate_m=3)
        c = CrossingCounter(2)
        c.update(tr.update(0,[d(1,0),d(0,10)]))
        c.update(tr.update(1,[d(3,0),d(1,10)]))
        c.update(tr.update(2,[d(5,0),d(3,10)]))
        self.assertEqual([x["headway_s"] for x in c.headways()],[None,1.0])

    def test_reverse_not_counted(self):
        tr = Tracker(max_gap=2)
        c = CrossingCounter(1)
        c.update(tr.update(0,[d(2)]))
        c.update(tr.update(1,[d(0)]))
        self.assertEqual(list(c.headways()),[])

    def test_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f = root / "input.csv"
            f.write_text("time_s,label,x_px,y_px\n0,car,0,0\n0.5,car,2,0\n")
            n = replay(f,Calibration([[1,0,0],[0,1,0],[0,0,1]]),root/"out",1)
            self.assertEqual(n,1)
            with (root/"out"/"trajectories.csv").open() as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(float(rows[1]["speed_mps"]),4)
