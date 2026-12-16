"""Channel Access reads through pyepics. v1 is read-only: this module only ever reads.

- frames(): every DTOTR2 frame published during a capture, with its pulse ID
- get(): one read of a scalar PV in pvs.READ; camera_settings(): the DTOTR2 camera's ROI, orientation, exposure,
  gain, pixel size, and where its array comes from and its size
- updates(): every update of some scalar PVs while a block runs (the TCAV readbacks during frames())
- describe(): one read of several PVs with their metadata (the magnets at each step, check_pvs()); describe_later()
  the same in a thread of its own
- arrays(): one read of several waveform PVs, every element (the BSA history buffers of a slice scan, slicescan.py)
"""
from __future__ import annotations

import concurrent.futures
import contextlib
import time
from typing import NamedTuple

import epics
import numpy as np

from . import pvs


class Frame(NamedTuple):
    pulse_id: int       # timestamp nanoseconds & 0x1ffff
    timestamp: float    # EPICS timestamp of the frame, POSIX seconds
    received: float     # when the callback got it, POSIX seconds on this host
    data: np.ndarray    # the raw flat array as published; screen.trained_frame reshapes and orients it


class Update(NamedTuple):
    name: str           # the PV
    pulse_id: int       # timestamp nanoseconds & 0x1ffff
    timestamp: float    # EPICS timestamp of the value, POSIX seconds
    value: float


def frames(seconds: float) -> list[Frame]:
    """Every DTOTR2 frame the camera publishes during the next `seconds`.

    Subscribes for this call only and disconnects at the end. Each frame comes from one monitor callback,
    so its data, timestamp and pulse ID belong to the same update. The first frame is the IOC's current
    one when the subscription starts: it is old if the camera has stopped (compare received and timestamp).
    """
    got = []

    def keep(value, nanoseconds, timestamp, **_):   # runs in pyepics' Channel Access thread: only append
        got.append(Frame(nanoseconds & 0x1ffff, timestamp, time.time(), value))

    # A frame is larger than pyepics monitors by default, so the monitor is requested explicitly. DBE_VALUE
    # only: alarm-state changes would resend the current frame.
    pv = epics.PV(pvs.CAMERA, auto_monitor=epics.dbr.DBE_VALUE, callback=keep)
    try:
        time.sleep(seconds)
    finally:    # also on an interrupt: on 12-03 a capture stopped by Ctrl-C kept its subscription, and every frame
        pv.disconnect()     # after it (~25 MB/s) piled up in its list until the kernel died at ~40 GB, twice
    return got


def get(name: str, as_string: bool = False):
    """One read of a scalar PV, without subscribing. Raises ValueError if the name isn't in pvs.READ, so
    only reviewed PVs are read, and TimeoutError if the PV doesn't answer within 2 s. A Ctrl-C during the read always
    surfaces (actuate.sure_interrupt), so a loop of reads (a wait for the jaws or the pots) stops at it.

    as_string gives an enum's label (e.g. "Positive") instead of its index.
    """
    from .actuate import sure_interrupt     # here: actuate imports this module

    if name not in pvs.READ:
        raise ValueError(f"{name} is not in pvs.READ")
    with sure_interrupt():      # a Ctrl-C that lands while the PV object is deleted is dropped there: raised here
        pv = epics.PV(name, auto_monitor=False)
        value = pv.get(timeout=2, as_string=as_string)
        pv.disconnect()
        del pv
    if value is None:
        raise TimeoutError(f"no answer from {name}")
    return value


def camera_settings() -> dict:
    """The DTOTR2 camera readbacks in pvs.CAMERA_SETTINGS, keyed by PV suffix (e.g. "MinX_RBV").

    The orientations and reverses are enums, read as their labels ("Positive", "No").
    """
    enums = ("_ORIENT", "ReverseX_RBV", "ReverseY_RBV")
    return {name.rsplit(":", 1)[1]: get(name, as_string=name.endswith(enums)) for name in pvs.CAMERA_SETTINGS}


class Updates(list):
    """updates()'s list, with `missing`: the PVs of `names` that didn't connect (not required, so left out)."""
    missing: list[str]


@contextlib.contextmanager
def updates(names: list[str], required: list[str] | None = None):
    """Every update of the scalar PVs `names` while the `with` block runs, in the list it yields.

    Subscribes when the block starts and disconnects when it ends. The first update of each PV is its current
    value, which can be old. Raises ValueError if a name isn't in pvs.READ, and TimeoutError if a PV in `required`
    (default: all of `names`) doesn't connect within 2 s; the others that don't are left out and listed in the
    list's `missing` (12-02: a PV only recorded, its IOC rebooting, no longer stops a step).
    """
    for name in names:
        if name not in pvs.READ:
            raise ValueError(f"{name} is not in pvs.READ")
    required = set(names if required is None else required)
    got = Updates()
    got.missing = []

    def keep(pvname, value, nanoseconds, timestamp, **_):     # runs in pyepics' Channel Access thread: only append
        got.append(Update(pvname, nanoseconds & 0x1ffff, timestamp, value))

    monitors = [epics.PV(name, auto_monitor=epics.dbr.DBE_VALUE, callback=keep) for name in names]
    try:
        deadline = time.time() + 2                      # 2 s for them all: they connect side by side
        for pv in monitors:
            if not pv.wait_for_connection(timeout=max(deadline - time.time(), 0.01)):
                if pv.pvname in required:
                    raise TimeoutError(f"no answer from {pv.pvname}")
                got.missing.append(pv.pvname)
        yield got
    finally:
        for pv in monitors:
            pv.disconnect()


def describe(names: list[str]) -> dict:
    """One read of each PV in `names` with its metadata, without subscribing: {name: {"value", "elements", "units",
    "host", "timestamp", "severity"}}, or {name: None} if it doesn't connect within 2 s of the call or then doesn't
    answer within 2 s. Raises ValueError if a name isn't in pvs.READ.

    Connects to all of them at once, with one 2 s deadline, so PVs that don't exist cost 2 s in all, not 2 s each.
    Reads one element: an array's value is its first element, and "elements" its length.
    """
    for name in names:
        if name not in pvs.READ:
            raise ValueError(f"{name} is not in pvs.READ")
    channels = [epics.PV(name, auto_monitor=False) for name in names]
    deadline = time.time() + 2
    try:
        got = {}
        for pv in channels:
            meta = None
            if pv.wait_for_connection(timeout=max(0.0, deadline - time.time())):
                meta = pv.get_with_metadata(count=1, timeout=2, form="time", with_ctrlvars=True, use_monitor=False)
            if meta is None:
                got[pv.pvname] = None
                continue
            value = meta["value"]
            got[pv.pvname] = {"value": value.item() if hasattr(value, "item") else value, "elements": pv.nelm,
                              "units": meta.get("units"), "host": pv.host, "timestamp": meta["timestamp"],
                              "severity": meta["severity"]}
        return got
    finally:
        for pv in channels:
            pv.disconnect()


def arrays(names: list[str]) -> dict:
    """One read of each waveform PV in `names`, without subscribing: {name: float array of the elements it holds now},
    or {name: None} if it doesn't connect within 2 s of the call or then doesn't answer within 2 s. Raises ValueError
    if a name isn't in pvs.READ. Connects to all of them at once, as describe() does, so names that don't exist cost
    2 s in all.
    """
    for name in names:
        if name not in pvs.READ:
            raise ValueError(f"{name} is not in pvs.READ")
    channels = [epics.PV(name, auto_monitor=False) for name in names]
    deadline = time.time() + 2
    try:
        got = {}
        for pv in channels:
            value = None
            if pv.wait_for_connection(timeout=max(0.0, deadline - time.time())):
                value = pv.get(timeout=2, use_monitor=False)
            got[pv.pvname] = None if value is None else np.atleast_1d(np.asarray(value, float))
        return got
    finally:
        for pv in channels:
            pv.disconnect()


_reader = concurrent.futures.ThreadPoolExecutor(max_workers=1, initializer=epics.ca.use_initial_context)


def describe_later(names: list[str]) -> concurrent.futures.Future:
    """describe(names) in a thread of its own, attached to pyepics' initial context as the PV log's thread is, so the
    reads overlap other work. Its result() waits for describe()'s dict (and raises what describe() raised)."""
    return _reader.submit(describe, names)
