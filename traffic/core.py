"""Detection-independent tracking and ground-plane measurement."""
from dataclasses import dataclass
import math
import numpy as np
from scipy.optimize import linear_sum_assignment


class Calibration:
    """Project image points to a metric road plane using a 3x3 homography."""
    def __init__(self, matrix):
        self.matrix = np.asarray(matrix, dtype=float)
        if self.matrix.shape != (3, 3) or not np.isfinite(self.matrix).all():
            raise ValueError("expected a finite 3x3 homography")
        if np.linalg.matrix_rank(self.matrix) != 3:
            raise ValueError("singular homography")

    def project(self, x, y):
        p = self.matrix @ np.array([x, y, 1.0])
        if not np.isfinite(p).all() or abs(p[2]) < 1e-12:
            raise ValueError("point cannot be projected")
        return tuple(map(float, p[:2] / p[2]))


@dataclass(frozen=True)
class Detection:
    label: str
    x: float
    y: float


@dataclass(frozen=True)
class Observation:
    track_id: int
    label: str
    t: float
    x: float
    y: float
    speed_mps: float | None


@dataclass
class Track:
    obs: Observation
    vx: float = 0.0
    vy: float = 0.0


class Tracker:
    """Constant-velocity prediction, gated global assignment, no fabricated observations."""
    def __init__(self, max_gap=0.75, gate_m=3.0):
        if not math.isfinite(max_gap) or not math.isfinite(gate_m) or min(max_gap, gate_m) <= 0:
            raise ValueError("max_gap and gate_m must be positive finite values")
        self.max_gap, self.gate_m = max_gap, gate_m
        self.tracks = {}
        self.next_id = 1
        self.last_t = -math.inf

    def update(self, t, detections):
        if not math.isfinite(t) or t <= self.last_t:
            raise ValueError("frame times must be finite and strictly increasing")
        detections = list(detections)
        if any(not d.label or not math.isfinite(d.x) or not math.isfinite(d.y) for d in detections):
            raise ValueError("invalid detection")
        self.last_t = t
        self.tracks = {k: tr for k, tr in self.tracks.items() if t - tr.obs.t <= self.max_gap}
        ids = sorted(self.tracks)
        matched = set()
        result = []
        if ids and detections:
            # A forbidden edge costs more than any possible valid matching.
            forbidden = (min(len(ids), len(detections)) + 1) * (self.gate_m + 1)
            costs = np.full((len(ids), len(detections)), forbidden)
            for i, k in enumerate(ids):
                tr = self.tracks[k]
                dt = t - tr.obs.t
                px, py = tr.obs.x + tr.vx * dt, tr.obs.y + tr.vy * dt
                for j, d in enumerate(detections):
                    distance = math.hypot(d.x - px, d.y - py)
                    if d.label == tr.obs.label and distance <= self.gate_m:
                        costs[i, j] = distance
            rows, cols = linear_sum_assignment(costs)
            for i, j in zip(rows, cols):
                if costs[i, j] >= forbidden:
                    continue
                k, d = ids[i], detections[j]
                prev = self.tracks[k].obs
                dt = t - prev.t
                vx, vy = (d.x - prev.x) / dt, (d.y - prev.y) / dt
                obs = Observation(k, d.label, t, d.x, d.y, math.hypot(vx, vy))
                self.tracks[k] = Track(obs, vx, vy)
                result.append(obs)
                matched.add(j)
        for j, d in enumerate(detections):
            if j not in matched:
                obs = Observation(self.next_id, d.label, t, d.x, d.y, None)
                self.tracks[self.next_id] = Track(obs)
                self.next_id += 1
                result.append(obs)
        return sorted(result, key=lambda o: o.track_id)


class CrossingCounter:
    """One forward crossing per track at x=line_x, interpolated in time."""
    def __init__(self, line_x):
        if not math.isfinite(line_x):
            raise ValueError("line must be finite")
        self.line_x = line_x
        self.previous = {}
        self.crossed = set()
        self.events = []

    def update(self, observations):
        for o in observations:
            prev = self.previous.get(o.track_id)
            if prev and o.track_id not in self.crossed and prev.x < self.line_x <= o.x:
                fraction = (self.line_x - prev.x) / (o.x - prev.x)
                self.events.append((prev.t + fraction * (o.t - prev.t), o.track_id, o.label))
                self.crossed.add(o.track_id)
            self.previous[o.track_id] = o

    def headways(self):
        previous = None
        for t, track_id, label in sorted(self.events):
            yield dict(time_s=t, track_id=track_id, label=label,
                       headway_s=None if previous is None else t - previous)
            previous = t
