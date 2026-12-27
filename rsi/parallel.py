"""Host-local admission control for independent trials across search methods."""

import asyncio
import fcntl
import threading
import time
import tomllib
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
from contextvars import ContextVar
from pathlib import Path

from infra.cleanup import ROOT

BASELINES = ("meta", "ahe")
METHODS = (*BASELINES, "ours")
SLOTS = 2
POOL_MIB = 24 * 1024
WORKER_MIB = 2048
STOP = ContextVar("trial_stop", default=None)


def legacy_active(root):
    """Old controllers can see only the original four slots. Check actual run locks."""
    for lock in (root.parents[2] / "runs/evolution").glob("*/run.lock"):
        if (lock.parent / "three-way-pool").exists():
            continue
        with lock.open("rb") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
    return False


def task_memory(path):
    with (Path(path) / "task.toml").open("rb") as stream:
        size = tomllib.load(stream)["environment"]["memory_mb"]
    if type(size) is not int or size <= 0 or size + WORKER_MIB > POOL_MIB:
        raise ValueError(f"invalid task memory reservation: {size}")
    return size + WORKER_MIB


class HostPool:
    """An open file description owns one slot. Crashed processes release it automatically."""

    def __init__(self, method, root=None):
        if method not in METHODS:
            raise ValueError("unsupported parallel method")
        self.method = method
        self.root = Path(root) if root is not None else ROOT / "task-slots"
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)

    def reserve(self, waiting):
        """Pick the first task that fits. Only locked files count."""
        with (self.root / "admission.lock").open("a") as gate, ExitStack() as files:
            fcntl.flock(gate, fcntl.LOCK_EX)
            available = POOL_MIB
            slot = None
            compat = (
                self.method == "ours"
                and self.root == ROOT / "task-slots"
                and legacy_active(self.root)
            )
            mirror = None
            for method in METHODS:
                for i in range(SLOTS):
                    f = (self.root / f"{method}-{i}").open("a+")
                    try:
                        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        with f:
                            f.seek(0)
                            weight = int(f.read())
                            if not (0 < weight <= POOL_MIB or (method == "ours" and weight == 0)):
                                raise ValueError("invalid occupied slot")
                            available -= weight
                    else:
                        if method == self.method and slot is None:
                            slot = f
                            files.callback(slot.close)
                        elif compat and method in BASELINES and mirror is None:
                            mirror = f
                            files.callback(mirror.close)
                        else:
                            f.close()
            if slot is not None and (not compat or mirror is not None):
                for name, weight in waiting.items():
                    if weight <= available:
                        # During a rolling upgrade, charge an old visible slot and
                        # use our own zero-cost lock only for the per-method cap.
                        for handle, charge in [
                            (slot, weight if not compat else 0),
                            (mirror, weight),
                        ]:
                            if handle is not None:
                                handle.seek(0)
                                handle.truncate()
                                handle.write(str(charge))
                                handle.flush()
                        return name, files.pop_all()
        return None


async def interruptible(coro):
    """Forward controller interrupts to Harbor's normal async cancellation path."""
    signal = STOP.get()
    if signal is None:
        return await coro
    task = asyncio.current_task()
    loop = asyncio.get_running_loop()

    def poll():
        nonlocal timer
        if signal.is_set():
            task.cancel()
        else:
            timer = loop.call_later(0.25, poll)

    timer = loop.call_later(0.25, poll)
    try:
        return await coro
    finally:
        timer.cancel()


def dispatch(pool, weights, execute, collect):
    """Do not queue futures without capacity. Keep reservations through teardown."""
    waiting = dict(weights)
    if any(type(v) is not int or not 0 < v <= POOL_MIB for v in waiting.values()):
        raise ValueError("invalid task reservation")
    stop = threading.Event()
    running = {}

    def worker(name):
        token = STOP.set(stop)
        try:
            return execute(name)
        finally:
            STOP.reset(token)

    try:
        with ThreadPoolExecutor(max_workers=SLOTS, thread_name_prefix=pool.method) as workers:
            try:
                while waiting or running:
                    for future in list(running):
                        if future.done():
                            name, lease = running.pop(future)
                            lease.close()
                            collect(name, future.result())
                    while waiting and len(running) < SLOTS:
                        admission = pool.reserve(waiting)
                        if admission is None:
                            break
                        name, lease = admission
                        del waiting[name]
                        try:
                            running[workers.submit(worker, name)] = name, lease
                        except BaseException:
                            lease.close()
                            raise
                    if running:
                        wait(running, timeout=0.5, return_when=FIRST_COMPLETED)
                    elif waiting:
                        time.sleep(0.5)
            except KeyboardInterrupt:
                stop.set()
                raise
    finally:
        for _, lease in running.values():
            lease.close()
