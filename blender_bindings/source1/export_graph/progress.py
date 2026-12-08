"""Blender's progress indicator for one export action."""
from __future__ import annotations

_progress = None


class export_progress:
    """Drive Blender's progress indicator for one export action.

    Uses ``WindowManager.progress_*``. Export steps call ``tick()``; the
    step total is an estimate, values past it are clamped.
    """

    def __init__(self, window_manager, total):
        self.window_manager = window_manager
        self.total = max(int(total), 1)
        self.done = 0

    def __enter__(self):
        global _progress
        self.window_manager.progress_begin(0, self.total)
        _progress = self
        return self

    def __exit__(self, *exc):
        global _progress
        _progress = None
        self.window_manager.progress_end()
        return False

    def step(self):
        self.done += 1
        self.window_manager.progress_update(min(self.done, self.total))


def tick():
    if _progress is not None:
        _progress.step()
