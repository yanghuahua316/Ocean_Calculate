"""Time prediction and performance statistics"""

import time
from collections import deque
from typing import Optional

import numpy as np


class TimePredictor:
    """Time predictor - Provides accurate progress and time estimates"""

    def __init__(self, total_steps: int, window_size: int = 10):
        """Initialize time predictor

        Args:
            total_steps: Total number of steps
            window_size: Historical window size for prediction
        """
        self.total_steps = total_steps
        self.window_size = window_size
        self.start_time = time.time()
        self.completed_steps = 0
        self.last_update_time = self.start_time

        # Use deque to store recent step times
        self.step_times = deque(maxlen=window_size)

    def update(self, steps_completed: int = 1) -> float:
        """Update completed steps count and record time

        Args:
            steps_completed: Number of steps completed this time

        Returns:
            Duration of this step (seconds)
        """
        current_time = time.time()
        step_duration = current_time - self.last_update_time

        # Record step time
        self.step_times.append(step_duration)

        self.completed_steps += steps_completed
        self.last_update_time = current_time

        return step_duration

    def get_estimates(self) -> dict:
        """Get time and progress estimates

        Returns:
            Dictionary containing various estimates
        """
        current_time = time.time()
        elapsed_seconds = current_time - self.start_time

        # Progress percentage
        progress_percent = (self.completed_steps / self.total_steps) * 100

        # Estimate remaining time
        if self.completed_steps > 0 and len(self.step_times) > 0:
            # Use recent average step time
            recent_avg = np.mean(list(self.step_times))

            # Use overall average step time
            overall_avg = elapsed_seconds / self.completed_steps

            # Weighted average: recent data has higher weight
            if len(self.step_times) >= 3:
                avg_step_time = 0.3 * overall_avg + 0.7 * recent_avg
            else:
                avg_step_time = recent_avg

            remaining_steps = self.total_steps - self.completed_steps
            estimated_remaining_seconds = avg_step_time * remaining_steps

            estimated_total_seconds = elapsed_seconds + estimated_remaining_seconds
            estimated_completion_time = time.strftime(
                "%H:%M:%S",
                time.localtime(current_time + estimated_remaining_seconds)
            )
        else:
            estimated_remaining_seconds = float('inf')
            estimated_total_seconds = float('inf')
            estimated_completion_time = "Unknown"
            recent_avg = 0.0

        return {
            'elapsed_seconds': elapsed_seconds,
            'elapsed_formatted': format_time(elapsed_seconds),
            'progress_percent': progress_percent,
            'avg_step_time': recent_avg,
            'estimated_remaining_seconds': estimated_remaining_seconds,
            'estimated_remaining_formatted': format_time(estimated_remaining_seconds),
            'estimated_total_seconds': estimated_total_seconds,
            'estimated_total_formatted': format_time(estimated_total_seconds),
            'estimated_completion_time': estimated_completion_time,
            'steps_per_second': (
                self.completed_steps / elapsed_seconds
                if elapsed_seconds > 0 else 0
            )
        }

    @property
    def progress(self) -> float:
        """Current progress (0-1)"""
        return self.completed_steps / self.total_steps

    @property
    def is_complete(self) -> bool:
        """Whether task is complete"""
        return self.completed_steps >= self.total_steps


def format_time(seconds: float) -> str:
    """Format seconds into human-readable form

    Args:
        seconds: Number of seconds

    Returns:
        Formatted time string
    """
    if not np.isfinite(seconds):
        return "Unknown"

    hours, remainder = divmod(int(seconds), 3600)
    minutes, secs = divmod(remainder, 60)

    if hours > 0:
        return f"{hours}h{minutes}m{secs}s"
    elif minutes > 0:
        return f"{minutes}m{secs}s"
    else:
        return f"{seconds:.1f}s"


class PerformanceTracker:
    """Performance tracker - Records and analyzes performance metrics"""

    def __init__(self):
        self.metrics = {}
        self.start_times = {}

    def start(self, name: str):
        """Start recording time for an operation

        Args:
            name: Operation name
        """
        self.start_times[name] = time.time()

    def stop(self, name: str) -> Optional[float]:
        """Stop recording and return elapsed time

        Args:
            name: Operation name

        Returns:
            Elapsed time (seconds), or None if operation not started
        """
        if name not in self.start_times:
            return None

        elapsed = time.time() - self.start_times[name]

        if name not in self.metrics:
            self.metrics[name] = []

        self.metrics[name].append(elapsed)
        del self.start_times[name]

        return elapsed

    def get_stats(self, name: str) -> Optional[dict]:
        """Get statistics for an operation

        Args:
            name: Operation name

        Returns:
            Statistics dictionary, or None if operation doesn't exist
        """
        if name not in self.metrics or len(self.metrics[name]) == 0:
            return None

        times = self.metrics[name]
        return {
            'count': len(times),
            'total': sum(times),
            'mean': np.mean(times),
            'std': np.std(times),
            'min': min(times),
            'max': max(times),
            'median': np.median(times)
        }

    def summary(self) -> dict:
        """Get summary of all operations

        Returns:
            Statistics for all operations
        """
        return {
            name: self.get_stats(name)
            for name in self.metrics.keys()
        }
