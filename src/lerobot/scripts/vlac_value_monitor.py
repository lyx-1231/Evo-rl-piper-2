"""Value-only progress and stagnation monitoring, without final correctness claims."""

import math
from collections import deque
from dataclasses import dataclass
from statistics import median


@dataclass(frozen=True)
class ValueDecision:
    value: float | None
    state: str
    reasons: tuple[tuple[str, str], ...] = ()


class ValueMonitor:
    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self):
        self.raw = deque(maxlen=self.config.value_smoothing_samples)
        self.history = deque()
        self.started = None
        self.last_timestamp = None
        self.conditions = {}

    def _confirmed(self, key, condition, timestamp, duration):
        if not condition:
            self.conditions.pop(key, None)
            return False
        since, count = self.conditions.get(key, (timestamp, 0))
        self.conditions[key] = (since, count + 1)
        return count + 1 >= self.config.value_confirm_samples and timestamp - since >= duration

    def update(self, result):
        timestamp = result["timestamp"]
        value = result.get("value")
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not 0 <= value <= 100):
            self.reset()
            return ValueDecision(None, "unknown")
        if self.last_timestamp is not None:
            if timestamp <= self.last_timestamp:
                return ValueDecision(None, "ignored")
            if timestamp - self.last_timestamp > self.config.max_result_age_s:
                self.reset()
        self.last_timestamp = timestamp
        if self.started is None:
            self.started = timestamp
        self.raw.append(value)
        smooth = median(self.raw)
        self.history.append((timestamp, smooth))
        while self.history and self.history[0][0] < timestamp - self.config.stall_window_s:
            self.history.popleft()
        warmed = len(self.raw) >= self.config.value_smoothing_samples
        elapsed = timestamp - self.started
        reasons = []

        high_value = (
            warmed and value >= self.config.value_high_threshold
            and smooth >= self.config.value_high_threshold
        )
        if self._confirmed("high_value", high_value, timestamp, self.config.value_high_confirm_s):
            self.history.clear()
            self.history.append((timestamp, smooth))
            self.conditions.pop("stall", None)
            return ValueDecision(smooth, "likely_complete")

        coverage = self.history[-1][0] - self.history[0][0]
        early = [sample for stamp, sample in self.history if stamp <= self.history[0][0] + self.config.value_trend_s]
        late = [sample for stamp, sample in self.history if stamp >= timestamp - self.config.value_trend_s]
        gain = median(late) - median(early)
        current_gain = smooth - median(early)
        stall = (
            warmed and elapsed >= self.config.startup_grace_s
            and coverage >= self.config.stall_window_s - self.config.sample_interval_s
            and len(self.history) >= self.config.stall_min_samples
            and gain < self.config.value_min_progress and current_gain < self.config.value_min_progress
            and smooth < self.config.value_high_threshold and not high_value
        )
        if self._confirmed("stall", stall, timestamp, self.config.stall_confirm_s):
            reasons.append(("stalled", f"长期无明显进展，已观察约 {self.config.stall_window_s:g} 秒并持续确认 {self.config.stall_confirm_s:g} 秒 (value={smooth:.1f}, progress={gain:+.1f})"))
        if high_value:
            state = "confirming_high_value"
        elif elapsed < self.config.startup_grace_s:
            state = "startup_grace"
        elif stall:
            state = "confirming_stall"
        else:
            state = "running"
        return ValueDecision(smooth, state, tuple(reasons))
