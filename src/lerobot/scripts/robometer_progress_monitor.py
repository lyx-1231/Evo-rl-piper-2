"""Temporal progress, success, stall, and regression decisions for Robometer."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from statistics import median


@dataclass(frozen=True)
class RobometerDecision:
    progress: float | None
    success: float | None
    state: str
    completion_confirmed: bool = False
    reasons: tuple[tuple[str, str], ...] = ()


class RobometerProgressMonitor:
    """Monitor one active stage using causal Robometer progress/success outputs."""

    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self) -> None:
        self.raw_progress = deque(maxlen=self.config.progress_smoothing_samples)
        self.progress_history: deque[tuple[float, float]] = deque()
        self.started = None
        self.last_timestamp = None
        self.conditions: dict[str, tuple[float, int]] = {}
        self._reset_evidence()

    def _reset_evidence(self) -> None:
        self.raw_progress.clear()
        self.progress_history.clear()
        self.started = None
        self.conditions.clear()

    def _confirmed(
        self,
        key: str,
        condition: bool,
        timestamp: float,
        duration: float,
        min_samples: int,
    ) -> bool:
        if not condition:
            self.conditions.pop(key, None)
            return False
        since, count = self.conditions.get(key, (timestamp, 0))
        self.conditions[key] = (since, count + 1)
        return count + 1 >= min_samples and timestamp - since >= duration

    def update(
        self,
        *,
        timestamp: float,
        progress: float,
        success: float,
    ) -> RobometerDecision:
        values = (progress, success)
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 <= value <= 1
            for value in values
        ):
            self._reset_evidence()
            return RobometerDecision(None, None, "unknown")

        if self.last_timestamp is not None:
            if timestamp <= self.last_timestamp:
                return RobometerDecision(progress, success, "ignored")
            if timestamp - self.last_timestamp > self.config.max_result_age_s:
                self._reset_evidence()
        self.last_timestamp = timestamp
        if self.started is None:
            self.started = timestamp

        self.raw_progress.append(float(progress))
        smooth_progress = float(median(self.raw_progress))
        self.progress_history.append((timestamp, smooth_progress))
        while (
            self.progress_history
            and self.progress_history[0][0] < timestamp - self.config.stall_window_s
        ):
            self.progress_history.popleft()

        warmed = len(self.raw_progress) >= self.config.progress_smoothing_samples
        elapsed = timestamp - self.started
        reasons: list[tuple[str, str]] = []

        completion = self._confirmed(
            "completion",
            success >= self.config.stage_success_threshold,
            timestamp,
            self.config.stage_success_confirm_s,
            self.config.stage_success_confirm_samples,
        )
        if completion:
            return RobometerDecision(
                smooth_progress,
                float(success),
                "completion_confirmed",
                completion_confirmed=True,
            )

        coverage = self.progress_history[-1][0] - self.progress_history[0][0]
        earliest = median(
            value for _, value in self.progress_history
            if _ <= self.progress_history[0][0] + self.config.progress_trend_s
        )
        gain = smooth_progress - earliest
        stall = (
            warmed
            and elapsed >= self.config.startup_grace_s
            and coverage >= self.config.stall_window_s - self.config.sample_interval_s
            and len(self.progress_history) >= self.config.stall_min_samples
            and gain < self.config.stall_min_progress
        )
        if self._confirmed(
            "stall",
            stall,
            timestamp,
            self.config.stall_confirm_s,
            self.config.stall_confirm_samples,
        ):
            reasons.append(
                (
                    "stalled",
                    f"Stage 长期无明显进展 (progress={smooth_progress:.3f}, gain={gain:+.3f})",
                )
            )

        recent = [
            (stamp, value)
            for stamp, value in self.progress_history
            if stamp >= timestamp - self.config.regression_window_s
        ]
        regression = False
        drop = 0.0
        if warmed and len(recent) >= 2:
            high = max(value for _, value in recent)
            drop = smooth_progress - high
            regression = drop <= -self.config.regression_delta
        if self._confirmed(
            "regression",
            regression,
            timestamp,
            self.config.regression_confirm_s,
            self.config.regression_confirm_samples,
        ):
            reasons.append(
                (
                    "regressed",
                    f"Stage 进展明显回退 (progress={smooth_progress:.3f}, drop={drop:+.3f})",
                )
            )

        if elapsed < self.config.startup_grace_s:
            state = "startup_grace"
        elif reasons:
            state = "intervention_candidate"
        else:
            state = "running"
        return RobometerDecision(
            smooth_progress,
            float(success),
            state,
            reasons=tuple(reasons),
        )
