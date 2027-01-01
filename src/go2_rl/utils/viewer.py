"""Lifecycle management for MuJoCo's public passive viewer API."""

from contextlib import contextmanager
import threading


@contextmanager
def passive_viewer(model, data):
    from mujoco import viewer

    existing = set(threading.enumerate())
    handle = viewer.launch_passive(model, data)
    workers = set(threading.enumerate()) - existing
    try:
        yield handle
    finally:
        handle.close()
        for thread in workers:
            thread.join(timeout=5.0)
            if thread.is_alive():
                raise RuntimeError("MuJoCo viewer did not finish closing")
