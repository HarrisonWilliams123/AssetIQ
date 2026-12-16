"""Process-local experimental streaming inference; no notification dispatch."""
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
import copy
import threading
from typing import Callable
import numpy as np

FEATURES = (
    "tp2", "tp3", "h1", "dv_pressure", "reservoirs", "oil_temperature",
    "motor_current", "comp", "dv_eletric", "towers", "mpg", "lps",
    "pressure_switch", "oil_level", "caudal_impulses",
)
DIGITAL = FEATURES[7:]
SEQUENCE_LENGTH = 60
MAX_BATCH = 512


class StreamConflict(ValueError):
    """A request conflicts with existing stream identity or chronology."""


class StreamCapacity(ValueError):
    """Process-local stream capacity has been reached."""


@dataclass(frozen=True)
class Reading:
    timestamp: datetime
    segment_id: str
    values: tuple[float, ...]


@dataclass
class Policy:
    threshold: float
    active: bool = False
    high: int = 0

    def reset(self):
        self.active = False
        self.high = 0

    def step(self, score):
        # C01 / P03: strict > threshold for 3 consecutive scored readings,
        # clear immediately on <= threshold; no suppression or cooldown.
        if score is None:
            self.reset()
            return False, False, False, False
        exceeded = score > self.threshold
        started = False
        if not exceeded:
            self.reset()
        elif not self.active:
            self.high += 1
            if self.high >= 3:
                self.active = True
                self.high = 0
                started = True
        return bool(exceeded), self.active, started, started


@dataclass
class Stream:
    asset_id: str
    partition: str
    policy: Policy
    buffer: deque = field(default_factory=lambda: deque(maxlen=SEQUENCE_LENGTH))
    last_timestamp: datetime | None = None
    segment_id: str | None = None


class StreamEngine:
    """Atomic, bounded, single-process demo state. No CPU fallback is provided."""

    def __init__(self, score_fn: Callable, threshold: float, metadata: dict, max_streams=32):
        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("Invalid frozen threshold")
        if max_streams < 1:
            raise ValueError("Invalid stream capacity")
        self.score_fn = score_fn
        self.threshold = float(threshold)
        self.metadata = dict(metadata)
        self.max_streams = int(max_streams)
        self._streams = {}
        self._lock = threading.RLock()

    def status(self, stream_id):
        with self._lock:
            state = self._streams.get(stream_id)
            if state is None:
                return None
            return {"stream_id": stream_id, "asset_id": state.asset_id,
                    "partition": state.partition, "segment_id": state.segment_id,
                    "last_timestamp": None if state.last_timestamp is None else state.last_timestamp.isoformat(),
                    "buffered_readings": len(state.buffer), "ready": len(state.buffer) == SEQUENCE_LENGTH,
                    "alert_active": state.policy.active, "real_notifications_sent": False}

    def reset(self, stream_id):
        with self._lock:
            return self._streams.pop(stream_id, None) is not None

    def process(self, stream_id, asset_id, partition, readings):
        if partition not in ("train", "validation", "demo"):
            raise ValueError("Only development or demo partitions are accepted")
        if not 1 <= len(readings) <= MAX_BATCH:
            raise ValueError("Request must contain 1 to 512 readings")
        with self._lock:
            existing = self._streams.get(stream_id)
            if existing is None:
                if len(self._streams) >= self.max_streams:
                    raise StreamCapacity("Local stream capacity reached; reset an unused stream")
                work = Stream(asset_id, partition, Policy(self.threshold))
            else:
                if (existing.asset_id, existing.partition) != (asset_id, partition):
                    raise StreamConflict("Stream asset or partition differs; use a new stream ID or reset")
                work = copy.deepcopy(existing)

            # Stage input and score windows before modifying the committed stream.
            staged, windows, ready_indices = [], [], []
            for reading in readings:
                timestamp = reading.timestamp
                if timestamp.tzinfo is not None or timestamp.microsecond != 0:
                    raise ValueError("Timestamp must be local-naive with second precision")
                arr = np.asarray(reading.values, dtype=np.float32)
                if arr.shape != (len(FEATURES),) or not np.isfinite(arr).all():
                    raise ValueError("Invalid raw sensor vector")
                if not np.isin(arr[7:], [0.0, 1.0]).all():
                    raise ValueError("Digital sensors must be binary")
                reason = None
                if work.last_timestamp is None:
                    reason = "stream_start"
                else:
                    elapsed = (timestamp - work.last_timestamp).total_seconds()
                    if elapsed <= 0:
                        raise StreamConflict("Duplicate or out-of-order timestamp")
                    if reading.segment_id != work.segment_id:
                        reason = "segment_change"
                    elif not 8 <= elapsed <= 15:
                        reason = "interval_outside_8_to_15_seconds"
                if reason is not None:
                    work.buffer.clear()
                work.buffer.append(arr)
                work.last_timestamp = timestamp
                work.segment_id = reading.segment_id
                ready = len(work.buffer) == SEQUENCE_LENGTH
                row = {"timestamp": timestamp.isoformat(), "segment_id": reading.segment_id,
                       "ready": ready, "buffered_readings": len(work.buffer),
                       "reset_reason": reason, "anomaly_score": None}
                if ready:
                    windows.append(np.stack(work.buffer))
                    ready_indices.append(len(staged))
                staged.append(row)

            if windows:
                batch = np.ascontiguousarray(np.stack(windows), dtype=np.float32)
                try:
                    scores = np.asarray(self.score_fn(batch))
                except Exception as exc:
                    raise RuntimeError("Model inference failed") from exc
                if scores.shape != (len(windows),) or not np.isfinite(scores).all() or (scores < 0).any():
                    raise RuntimeError("Scorer returned invalid results")
                for idx, score in zip(ready_indices, scores):
                    staged[idx]["anomaly_score"] = float(score)

            # Replay the fixed policy in chronological order.
            for row in staged:
                if row["reset_reason"] is not None:
                    work.policy.reset()
                exceeded, active, started, notify = work.policy.step(row["anomaly_score"])
                row.update({"status": "scored" if row["ready"] else "warming_up",
                            "threshold_exceeded": exceeded, "alert_active": active,
                            "alert_episode_started": started, "simulated_notification": notify,
                            "real_notification_sent": False})
            self._streams[stream_id] = work
            return staged
