"""Calls the notebooks make:
- check_env(): where and with what a session runs; save_record() saves records under DATA
- capture_test() of the camera frames and pulse IDs; geometry_test() of the camera settings and the hand crop
- backgrounds (take_background, pedestal, load_background), peek() and processing_test(); peek() shows the newest
  frame's TCAV tag
- tcav_test() of the TCAV readbacks and tags
- step(), one measurement step
- phases_test() of the L1 and L2 PVs, drift_test() of the bunch-length and drift PVs, optics_test() of the magnets;
  step() records all of them
- check_pvs() and status() for the console; watch() and peek_strip() to look at the frames between steps
- hold_test() and staircase() for the write sessions with the beam stopped at TD11 (the writes themselves are in
  actuate.py)
- start_pv_log() and stop_pv_log(), an optional record of the phase, bunch-length and TCAV PVs over a whole session

Records go in one folder per shift, data/<shift>/ (12-06), with a subfolder per kind:
  steps/        each step's record, frames and figure
  backgrounds/  the backgrounds and pedestals the steps are read with
  logs/         the episode, plan and ledger logs, pre_shift()'s session record and the PV log
  tests/        the camera, PV, processing and write tests, peeks and watches
  notebooks/    copies of the console and monitor notebooks (from_srv01.sh); plots/: the monitor's figures
Each file is named <name>_<time> (<time>: YYYYMMDD_HHMMSS), so a shift past midnight never repeats a name. A record
names other records by their path relative to data/, so the records stay valid wherever data/ is copied (local()).
Records from before 12-06 are in day folders, data/<date>_<stage>/ (S1-S9, V2), and name others by absolute paths on
the host; the readers (monitor.py, tools/session_table.py) read both."""
from __future__ import annotations

import concurrent.futures
import datetime
import getpass
import hashlib
import importlib
import importlib.metadata
import json
import os
import platform
import socket
import sys
import time
from collections import Counter
from pathlib import Path
from typing import NamedTuple

REPO = Path(__file__).resolve().parents[1]
# Where every record goes, the armed-session lock, the ledgers and the goals among them: the repo's data/, or
# TWOBUNCH_DATA when it is set. On srv01 it is set before Jupyter starts, so every kernel shares one directory: the
# shared area /u1/facet/physics/data/twobunch_rl, since srv01's own disk has 4-8 GB free and two days of steps take
# 15-40 GB (ops, 12-01). The docstrings below say data/ for it.
DATA = Path(os.environ.get("TWOBUNCH_DATA", REPO / "data"))


def _shift_name(name: str) -> str:
    """`name`, if it is one folder name: a shift's records must sit in a folder directly in DATA, where the ledger
    bookkeeping (actuate._reversed), the monitor and check_pull look."""
    if not name or name in (".", "..") or "/" in name:
        raise ValueError(f"shift {name!r}: one folder name, e.g. 2027-01-10_mbrl")
    return name


# The shift's folder in DATA (12-06): TWOBUNCH_SHIFT, set before Jupyter starts like TWOBUNCH_DATA so every kernel
# shares it (e.g. 2027-01-10_mbrl), or set_shift() in the console's settings cell; unset, the date this kernel started,
# which it keeps past midnight.
SHIFT = _shift_name(os.environ.get("TWOBUNCH_SHIFT") or f"{datetime.date.today():%Y-%m-%d}")

# (module the package imports, its distribution name for the version)
DEPENDENCIES = [("numpy", "numpy"), ("scipy", "scipy"), ("matplotlib", "matplotlib"), ("epics", "pyepics")]
# Channel Access settings. pyepics sets EPICS_CA_MAX_ARRAY_BYTES itself on its first CA call when it is
# unset, so check_env reads these before importing anything.
EPICS_VARS = ["EPICS_CA_ADDR_LIST", "EPICS_CA_AUTO_ADDR_LIST", "EPICS_CA_SERVER_PORT",
              "EPICS_CA_MAX_ARRAY_BYTES", "PYEPICS_LIBCA"]
# Pulse IDs count the 360 Hz pulses from 0 to 131039, then wrap. At 10 Hz, consecutive frames are 36 apart.
PULSE_ID_PERIOD = 131040
PULSE_IDS_PER_FRAME = 36
PULSES_PER_SECOND = 360


def check_env() -> dict:
    """Host, user, Python, package versions and EPICS settings of this session, the code it runs and where its
    records go (DATA, and the shift's folder in it).

    Imports the runtime dependencies (importing pyepics loads no Channel Access library) and reads no PV.
    """
    epics_env = {k: os.environ.get(k) for k in EPICS_VARS}
    env = {"time": datetime.datetime.now().isoformat(timespec="seconds"), "host": socket.gethostname(),
           "user": getpass.getuser(), "python": sys.version.split()[0], "executable": sys.executable,
           "platform": platform.platform(), "git_commit": git_commit(), "code_sha256": code_sha256(),
           "epics_env": epics_env, "data": str(DATA), "shift": SHIFT, "packages": {}, "import_errors": {}}
    for module, dist in DEPENDENCIES:
        try:
            importlib.import_module(module)
            env["packages"][dist] = importlib.metadata.version(dist)
        except Exception as e:                      # record every failure, not only the first
            env["import_errors"][dist] = repr(e)
    return env


def git_commit() -> str:
    """Commit checked out in REPO, read from .git without running git; "unknown" if it can't be read."""
    try:
        head = (REPO / ".git" / "HEAD").read_text().strip()
        if not head.startswith("ref: "):
            return head                             # detached HEAD
        ref = head.removeprefix("ref: ")
        if (REPO / ".git" / ref).exists():
            return (REPO / ".git" / ref).read_text().strip()
        for line in (REPO / ".git" / "packed-refs").read_text().splitlines():
            if line.endswith(" " + ref):
                return line.split()[0]
    except OSError:
        pass
    return "unknown"


def code_sha256() -> str:
    """sha256 over the package's .py files (name and content, sorted by name).

    Identifies the code that runs whether or not it is committed; `pixi run code-hash` and CI print the
    same value for a checkout.
    """
    h = hashlib.sha256()
    for f in sorted((REPO / "twobunch_deploy").glob("*.py")):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def set_shift(name: str) -> None:
    """Records from here on go to data/<name>/, for this kernel only (the console's settings cell, 12-06)."""
    global SHIFT
    SHIFT = _shift_name(name)


def folder(kind: str) -> Path:
    """The shift's folder for `kind` (steps, backgrounds, logs, tests, notebooks, plots), made if needed."""
    path = DATA / SHIFT / kind
    path.mkdir(parents=True, exist_ok=True)
    return path


def new_path(kind: str, name: str, suffix: str) -> Path:
    """A new file's path: <shift>/<kind>/<name>_<YYYYMMDD>_<HHMMSS><suffix>."""
    return folder(kind) / f"{name}_{datetime.datetime.now():%Y%m%d_%H%M%S}{suffix}"


def relative(path: str | Path) -> str:
    """`path` as records keep it: relative to DATA (or absolute, if it isn't in DATA). A relative path is taken as
    one already."""
    if not Path(path).is_absolute():
        return str(path)
    path = Path(path).resolve()
    try:
        return str(path.relative_to(DATA.resolve()))
    except ValueError:
        return str(path)


def local(recorded: str | Path) -> Path:
    """A path a record holds, here: a relative one is under DATA. An absolute one (records before 12-06) is used as it
    is if it exists, else the same <day folder>/<file> under DATA (records copied back from the host)."""
    path = Path(recorded)
    if not path.is_absolute():
        return DATA / path
    return path if path.exists() else DATA.joinpath(*path.parts[-2:])


def save_record(kind: str, name: str, record: dict) -> Path:
    """Write record as JSON to <shift>/<kind>/<name>_<YYYYMMDD>_<HHMMSS>.json and return the path."""
    path = new_path(kind, name, ".json")
    path.write_text(json.dumps(record, indent=1))
    return path


def pulse_id_steps(pulse_ids: list[int]) -> dict[int, int]:
    """How often each step between consecutive pulse IDs occurs, counted across the wrap.

    36 is the next frame and 72 one frame missed. The IOC sometimes stamps a frame with a neighbouring
    pulse ID: in the 33,779 frames of the DAQ runs, two consecutive frames shared an ID 6 times (a 0 step,
    with a 72 just before it in TEST_15668) and a frame was one pulse early twice (a 35 step, then a 37).
    """
    steps = Counter((b - a) % PULSE_ID_PERIOD for a, b in zip(pulse_ids, pulse_ids[1:]))
    return dict(sorted(steps.items()))


def capture_test(seconds: float = 30, n_saved: int = 10) -> dict:
    """Capture the DTOTR2 camera for `seconds` and summarise what arrived.

    Saves the summary to tests/capture_test_<time>.json and, next to it (.npz), every frame's
    pulse ID, timestamp and arrival time, plus `n_saved` raw frames spread over the capture.
    """
    import numpy as np                  # imported here, so that check_env() runs even without numpy or pyepics
    from . import machine

    frames = machine.frames(seconds)
    summary = {"seconds": seconds, "frames": len(frames)}
    if frames:
        steps = pulse_id_steps([f.pulse_id for f in frames])
        per_frame = max(steps, key=steps.get) if steps else PULSE_IDS_PER_FRAME   # the beam rate's: 36 at 10 Hz
        expected = sum(s * n for s, n in steps.items()) // per_frame + 1
        latency = [f.received - f.timestamp for f in frames]
        summary.update({
            "capture_fraction": len(frames) / expected, "pulse_ids_per_frame": per_frame,
            "pulse_id_steps": steps,
            "latency_s": {"first": latency[0], "median": float(np.median(latency)), "max": max(latency)},
            "dtype": str(frames[0].data.dtype),
            "lengths": sorted({f.data.size for f in frames}),
            "min": int(min(f.data.min() for f in frames)),
            "max": int(max(f.data.max() for f in frames)),
        })
    path = save_record("tests", "capture_test", summary)
    if frames:
        saved = frames[::max(1, len(frames) // n_saved)][:n_saved]
        np.savez_compressed(path.with_suffix(".npz"), pulse_id=[f.pulse_id for f in frames],
                            timestamp=[f.timestamp for f in frames], received=[f.received for f in frames],
                            saved_pulse_id=[f.pulse_id for f in saved],
                            saved_data=np.stack([f.data for f in saved]))
    return summary


def geometry_test(seconds: float = 3) -> dict:
    """The camera settings, then the hand crop of every frame captured for `seconds` (screen.trained_frame).

    Saves the summary to tests/geometry_test_<time>.json and, next to it, every frame's pulse ID,
    the newest raw frame and every frame's hand crop (.npz), and viz.geometry's figure of the newest frame
    (.png).
    """
    import numpy as np                  # imported here, so that check_env() runs even without them
    from . import machine, screen, viz

    camera = machine.camera_settings()
    frames = machine.frames(seconds)
    if not frames:
        raise NoFrames(f"no frame in {seconds} s: is the camera publishing?")
    trained = np.stack([screen.trained_frame(f.data, camera) for f in frames])
    summary = {"camera": camera, "trained": screen.TRAINED,
               "differs": [k for k in screen.TRAINED if camera[k] != screen.TRAINED[k]],
               "frames": len(frames), "trained_shape": list(trained.shape[1:])}
    path = save_record("tests", "geometry_test", summary)
    np.savez_compressed(path.with_suffix(".npz"), pulse_id=[f.pulse_id for f in frames], raw=frames[-1].data,
                        trained=trained)
    fig = viz.geometry(frames[-1].data, camera, f"DTOTR2, pulse ID {frames[-1].pulse_id}")
    fig.savefig(path.with_suffix(".png"))
    return summary


class NoFrames(RuntimeError):
    """A step got no camera frame: the camera isn't publishing (or the beam rate is 0). advise.run() and plan count it
    as an acquisition hold, as a step whose TCAV or camera readbacks didn't answer (TimeoutError)."""


class Background(NamedTuple):
    """A background for screen.process, as take_background(), pedestal() and load_background() return it."""
    image: np.ndarray   # subtracted from each hand crop; 0 in the padding rows
    path: str           # the .npz it is saved in
    record: dict        # the JSON record saved next to it: how it was taken, and the camera settings then


def hand_crops(seconds: float):
    """The camera readbacks, every frame captured for `seconds` after them, and each frame's hand crop."""
    import numpy as np
    from . import machine, screen

    camera = machine.camera_settings()
    frames = machine.frames(seconds)
    if not frames:
        raise NoFrames(f"no frame in {seconds} s: is the camera publishing?")
    return camera, frames, np.stack([screen.trained_frame(f.data, camera) for f in frames])


def take_background(seconds: float = 5) -> Background:
    """A background taken with no beam on DTOTR2 (ops block it, or a beam-off window): the mean of the hand
    crops of every frame captured for `seconds`.

    Nothing here checks that the frames have no beam: the console's background checklist does, from the record and
    the figure.
    Saves backgrounds/background_<time>.json, .npz and .png (save_background).
    """
    camera, frames, crops = hand_crops(seconds)
    return save_background("background", crops.mean(axis=0), camera, frames, crops)


def pedestal(seconds: float = 5) -> Background:
    """A constant background, for a session without a beam-off window: the median of every hand-crop pixel of
    every frame captured for `seconds` with beam on (screen.pedestal).

    Records the fraction of pixels THRESHOLD or more above the median: the beam's share of the crop, a few percent
    in the DAQ runs. Saves backgrounds/pedestal_<time>.json, .npz and .png (save_background).
    """
    import numpy as np
    from . import screen

    camera, frames, crops = hand_crops(seconds)
    image = screen.pedestal(crops)
    rows = screen.PIXEL_ROWS
    above = float(np.mean(crops[:, :rows] - image[:rows] >= screen.THRESHOLD))
    return save_background("pedestal", image, camera, frames, crops, fraction_above_threshold=above)


def save_background(name: str, image: np.ndarray, camera: dict, frames: list, crops: np.ndarray,
                    **extra) -> Background:
    """Save a background to backgrounds/<name>_<time>: the record (.json: camera settings, frame count, each
    frame's max and mean, the background's min, mean and max, and `extra`), the background with every frame's
    hand crop and pulse ID (.npz), and viz.background's figure (.png)."""
    import numpy as np
    from . import screen, viz

    pixels = image[:screen.PIXEL_ROWS]
    record = {"camera": camera, "frames": len(frames), "frame_max": [int(c.max()) for c in crops],
              "frame_mean": [round(float(c[:screen.PIXEL_ROWS].mean()), 2) for c in crops],
              "background": {"min": float(pixels.min()), "mean": float(pixels.mean()), "max": float(pixels.max())},
              **extra}
    path = save_record("backgrounds", name, record)
    np.savez_compressed(path.with_suffix(".npz"), background=image, crops=crops,
                        pulse_id=[f.pulse_id for f in frames])
    brightest = int(np.argmax(record["frame_max"]))
    fig = viz.background(image, crops[brightest], f"{path.stem}: {len(frames)} frames; "
                         f"brightest pulse ID {frames[brightest].pulse_id}")
    fig.savefig(path.with_suffix(".png"))
    return Background(image, relative(path.with_suffix(".npz")), record)


def load_background(path: str | Path) -> Background:
    """A background saved by take_background() or pedestal() (its .npz, as a step record names it: relative to
    DATA, or absolute), with its record."""
    import numpy as np

    path = local(path)
    with np.load(path) as saved:
        image = saved["background"]
    return Background(image, relative(path), json.loads(path.with_suffix(".json").read_text()))


def peek(background: Background, seconds: float = 0.5) -> dict:
    """The newest frame through the processing, drawn with its energy cut and band statistics (newest), with
    its TCAV tag and readbacks.

    Captures for `seconds` with the TCAV readbacks (acquire.capture) and takes the last frame. Saves the summary to
    tests/peek_<time>.json and, next to it, the raw frame and its hand crop (.npz) and the figure (.png).
    """
    import numpy as np
    from . import acquire

    capture = acquire.capture(seconds)
    if not capture.frames:
        raise NoFrames(f"no frame in {seconds} s: is the camera publishing?")
    summary, crop, fig = newest(capture, background)
    path = save_record("tests", "peek", summary)
    np.savez_compressed(path.with_suffix(".npz"), raw=capture.frames[-1].data, crop=crop)
    fig.savefig(path.with_suffix(".png"))
    return summary


def newest(capture, background: Background):
    """A capture's last frame through the processing, for peek() and watch(): its summary, its hand crop and its figure
    (viz.peek). The cut is the frame's own valley and the frame is not row-corrected: one frame has neither a step cut
    nor an off reference (step() has both)."""
    import numpy as np
    from . import screen, viz

    frame, camera = capture.frames[-1], capture.camera
    crop = screen.trained_frame(frame.data, camera)
    start = time.perf_counter()
    processed = screen.process(crop, background.image)
    valley = screen.regions(processed)
    x = screen.x_positions(camera["RESOLUTION"])
    stats = None if valley.cut is None else screen.band_stats(processed, x, valley.cut)
    processing_s = time.perf_counter() - start
    amplitude, phase = float(capture.amplitude[-1]), float(capture.phase[-1])
    summary = {"pulse_id": frame.pulse_id, "age_s": frame.received - frame.timestamp, "frames": len(capture.frames),
               "tcav": {"tag": str(capture.tags[-1]), "amplitude": None if np.isnan(amplitude) else amplitude,
                        "phase": None if np.isnan(phase) else phase},
               "background": background.path, "camera": camera, "processing_s": processing_s,
               "intensity": float(processed.sum()), "band_stats": stats}
    title = (f"DTOTR2, pulse ID {frame.pulse_id}, {summary['age_s']:.2f} s old; TCAV {capture.tags[-1]} "
             f"(A {amplitude:.2f} MV, P {phase:.2f} deg); own valley, no row correction\n"
             + ("no valley: no cut" if stats is None else
                f"x_d - x_w {1e3 * (stats['x_d'] - stats['x_w']):.3f} mm, drive fraction {stats['frac_d']:.3f}, "
                f"edge fraction {stats['edge_frac']:.4f}"))
    return summary, crop, viz.peek(crop, processed, valley, stats, x, title)


def watch(background: Background, seconds: float = 30, every_s: float = 1.0) -> list:
    """Peek() about every `every_s` for `seconds`, each figure replacing the last in the notebook. Each look
    captures 0.5 s, subscribing to the camera and the monitored PVs, so it takes longer than that. Holds the kernel
    while it runs: only between steps.

    Saves no frames: each look's pulse ID, TCAV tag, x_d - x_w (m) and drive fraction (None without a cut), to
    tests/watch_<time>.json. Returns the same list.
    """
    import matplotlib.pyplot as plt
    from IPython.display import clear_output, display
    from . import acquire

    looks = []
    end = time.time() + seconds
    while time.time() < end:
        start = time.time()
        capture = acquire.capture(0.5)
        if capture.frames:
            summary, _, fig = newest(capture, background)
            clear_output(wait=True)
            display(fig)
            plt.close(fig)
            stats = summary["band_stats"]
            looks.append({"pulse_id": summary["pulse_id"], "tag": summary["tcav"]["tag"],
                          "x_d - x_w": None if stats is None else stats["x_d"] - stats["x_w"],
                          "frac_d": None if stats is None else stats["frac_d"]})
        time.sleep(max(0.0, every_s - (time.time() - start)))
    save_record("tests", "watch", {"seconds": seconds, "every_s": every_s, "background": background.path,
                                "looks": looks})
    return looks


def peek_strip(background: Background, seconds: float = 4, streak_um_per_deg: float | None = None) -> dict:
    """Every frame of a `seconds` capture through the processing, each with its own valley as in peek(): the
    frames as small images with their tags (viz.strip), and each + and - frame's x_d - x_w against time. Given
    `streak_um_per_deg`, also one spacing from the newest + frame with a cut and the newest - frame, read at the +
    frame's cut (screen.reading): one pair without row correction, so not the controller's reading, which takes the
    medians of a step's frames (step()).

    Saves the summary (each frame's pulse ID, tag, cut and band statistics) to tests/peek_strip_<time>.json
    and, next to it, every frame's hand crop, pulse ID and tag (.npz) and the figure (.png).
    """
    import numpy as np
    from . import acquire, screen, viz

    capture = acquire.capture(seconds)
    if not capture.frames:
        raise NoFrames(f"no frame in {seconds} s: is the camera publishing?")
    x = screen.x_positions(capture.camera["RESOLUTION"])
    crops = np.stack([screen.trained_frame(f.data, capture.camera) for f in capture.frames])
    processed = [screen.process(crop, background.image) for crop in crops]
    cuts = [screen.regions(image).cut for image in processed]
    stats = [None if cut is None else screen.band_stats(image, x, cut) for image, cut in zip(processed, cuts)]
    pair = None
    plus = [i for i, t in enumerate(capture.tags) if t == "+" and stats[i] is not None]
    minus = [i for i, t in enumerate(capture.tags) if t == "-"]
    if streak_um_per_deg is not None and plus and minus:
        p, m = plus[-1], minus[-1]
        at_cut = screen.band_stats(processed[m], x, cuts[p])
        if at_cut is not None:
            r = screen.reading([stats[p]], [at_cut], streak_um_per_deg)
            pair = {"plus_pulse_id": capture.frames[p].pulse_id, "minus_pulse_id": capture.frames[m].pulse_id,
                    "spacing_um": 1e6 * r["spacing"]}
    pulse_ids = [f.pulse_id for f in capture.frames]
    summary = {"seconds": seconds, "frames": len(capture.frames), "tags": dict(Counter(capture.tags)),
               "background": background.path, "camera": capture.camera, "streak_um_per_deg": streak_um_per_deg,
               "one_pair": pair, "per_frame": {"pulse_id": pulse_ids, "tag": [str(t) for t in capture.tags],
                                               "cut": cuts, "band_stats": stats}}
    path = save_record("tests", "peek_strip", summary)
    np.savez_compressed(path.with_suffix(".npz"), crops=crops, pulse_id=pulse_ids, tag=capture.tags.astype(str))
    t = [(pulse_id - pulse_ids[0]) % PULSE_ID_PERIOD / PULSES_PER_SECOND for pulse_id in pulse_ids]
    title = (f"{len(capture.frames)} frames, own valleys, no row correction; "
             + ("no spacing" if pair is None else
                f"one pair's spacing {pair['spacing_um']:.1f} um (not the controller reading)"))
    viz.strip(processed, capture.tags, stats, t, x, title).savefig(path.with_suffix(".png"))
    return summary


def processing_test(backgrounds: list[Background], seconds: float = 10) -> dict:
    """Every frame captured for `seconds` through the processing, once with each background. For each: the
    fraction of frames whose own valley gives a cut, the processing time per frame (hand crop to band
    statistics), and the medians of the summed intensity and of the band statistics.

    Saves the summary to tests/processing_test_<time>.json and, next to it, every frame's pulse ID
    and hand crop (.npz): with the backgrounds' .npz, each frame's processing can be redone offline.
    """
    import numpy as np
    from . import machine, screen

    camera = machine.camera_settings()
    frames = machine.frames(seconds)
    if not frames:
        raise NoFrames(f"no frame in {seconds} s: is the camera publishing?")
    x = screen.x_positions(camera["RESOLUTION"])
    summary = {"camera": camera, "frames": len(frames), "backgrounds": []}
    for background in backgrounds:
        stats, intensity, seconds_per_frame = [], [], []
        for f in frames:
            start = time.perf_counter()
            processed = screen.process(screen.trained_frame(f.data, camera), background.image)
            cut = screen.regions(processed).cut
            stats.append(None if cut is None else screen.band_stats(processed, x, cut))
            seconds_per_frame.append(time.perf_counter() - start)
            intensity.append(float(processed.sum()))
        found = [{**s, "x_d - x_w": s["x_d"] - s["x_w"]} for s in stats if s is not None]
        keys = ("x_d", "x_w", "x_d - x_w", "frac_d", "edge_frac")
        summary["backgrounds"].append({
            "background": background.path, "cut_found": len(found) / len(frames),
            "processing_s": {"median": float(np.median(seconds_per_frame)), "max": max(seconds_per_frame)},
            "intensity_median": float(np.median(intensity)),
            "median": {k: float(np.median([s[k] for s in found])) for k in keys} if found else {}})
    path = save_record("tests", "processing_test", summary)
    np.savez_compressed(path.with_suffix(".npz"), pulse_id=[f.pulse_id for f in frames],
                        crops=np.stack([screen.trained_frame(f.data, camera) for f in frames]))
    return summary


def tcav_test(seconds: float = 10) -> dict:
    """Capture for `seconds` with the TCAV amplitude and phase readbacks (acquire.capture) and summarise how they
    arrive, in whatever state the TCAV is: each PV's number of updates and the pulse-ID steps between them; the
    fraction of frames with both readbacks of their pulse; the tags and the frames dropped; each readback's minimum,
    median and maximum per tag; the two taggings (tagging).

    Saves the summary to tests/tcav_test_<time>.json and, next to it (.npz), every frame's pulse ID,
    timestamp, readbacks, tags and drop, and every update.
    """
    import numpy as np
    from . import acquire, pvs

    capture = acquire.capture(seconds)
    if not capture.frames:
        raise NoFrames(f"no frame in {seconds} s: is the camera publishing?")
    summary = {"seconds": seconds, "frames": len(capture.frames), "updates": {}}
    for name in (pvs.TCAV_AMPLITUDE, pvs.TCAV_PHASE):
        pulse_ids = [u.pulse_id for u in capture.updates if u.name == name]
        summary["updates"][name] = {"count": len(pulse_ids), "pulse_id_steps": pulse_id_steps(pulse_ids)}
    matched = ~(np.isnan(capture.amplitude) | np.isnan(capture.phase))
    summary.update({"matched_fraction": float(matched.mean()), "tags": dict(Counter(capture.tags)),
                    "dropped": int(capture.drop.sum()), "tagging": tagging(capture), "range": {}})
    for t in summary["tags"]:
        if t != "unmatched":
            summary["range"][t] = {k: [float(f(v[capture.tags == t])) for f in (np.min, np.median, np.max)]
                                   for k, v in (("amplitude", capture.amplitude), ("phase", capture.phase))}
    path = save_record("tests", "tcav_test", summary)
    np.savez_compressed(path.with_suffix(".npz"), **frame_arrays(capture))
    return summary


def frame_arrays(capture) -> dict:
    """A capture's per-frame and per-update arrays, for an .npz: the tags and drop read, and both taggings (switch_tag
    only if the capture has it)."""
    import numpy as np

    return {"pulse_id": [f.pulse_id for f in capture.frames], "timestamp": [f.timestamp for f in capture.frames],
            "amplitude": capture.amplitude, "phase": capture.phase, "tag": capture.tags.astype(str),
            "drop": capture.drop, "readback_tag": capture.readback_tags.astype(str),
            "readback_drop": capture.readback_drop,
            **({} if capture.switch_tags is None else {"switch_tag": capture.switch_tags.astype(str)}),
            "update_name": [u.name for u in capture.updates],
            "update_pulse_id": [u.pulse_id for u in capture.updates],
            "update_timestamp": [u.timestamp for u in capture.updates],
            "update_value": [u.value for u in capture.updates]}


def tagging(capture, kept: dict | None = None) -> dict:
    """A capture's two taggings (acquire.capture), for its record: which were asked for (acquire.TAGS) and which are
    read (the readback tags when the switch tags were asked for but the capture has none), each one's tag counts,
    the frames the other offers the reading (its + and - frames not dropped, and its off frames) and, given the frames
    read (`kept`, screen.read_step's), how many of them it offers too, and how many of the off frames in use it tags
    off too. The other's offer is before the streak filter, which only the reading applies: reading the other tags as
    well would add ~5 s a step. Without switch tags their counts and the comparison are None."""
    import numpy as np
    from . import acquire

    tags, drop = ((capture.readback_tags, capture.readback_drop) if capture.tagged_by == "switches"
                  else (capture.switch_tags, np.zeros(len(capture.frames), bool)))
    summary = {"asked": acquire.TAGS, "used": capture.tagged_by, "readback": dict(Counter(capture.readback_tags)),
               "switches": None if capture.switch_tags is None else dict(Counter(capture.switch_tags)),
               "other_offers": None, "kept_in_other": None, "off_in_other": None}
    if tags is not None:
        offers = {t: (tags == t) & ~drop for t in ("+", "-", "off")}
        summary.update(other_offers={t: int(o.sum()) for t, o in offers.items()},
                       kept_in_other=None if kept is None else {s: int(offers[s][kept[s]].sum()) for s in ("+", "-")},
                       off_in_other=int(np.sum(offers["off"] & (capture.tags == "off"))))
    return summary


_npz_writer = concurrent.futures.ThreadPoolExecutor(max_workers=1)   # step()'s .npz, written in the background
_npz_saving = None                                                   # the newest step's .npz write (a Future)


class Reading(NamedTuple):
    """A step()'s reading: its record (saved as JSON at `path`), each polarity's median frame and the capture's
    updates (machine.Update), for show()."""
    record: dict
    path: str
    medians: dict
    updates: list

    def show(self) -> None:
        """Draw the step (viz.step) and save the figure next to its record (.png)."""
        from . import viz

        viz.step(self.record, self.medians, self.updates).savefig(local(self.path).with_suffix(".png"))


def step(background: Background, streak_um_per_deg: float, seconds: float = 15, drop_s: float = 1.0,
         cut_polarity: str = "+") -> Reading:
    """One measurement step. Captures for `seconds` with the TCAV readbacks (acquire.capture: each frame tagged from
    them, with the + and - frames less than `drop_s` after their polarity window began dropped, and from the toggler's
    switches; acquire.TAGS chooses which are read), then reads the frames as the deployed analysis does
    (screen.read_step) with `background`, the TCAV calibration `streak_um_per_deg` and the
    energy cut from the `cut_polarity` frames (the session's, from its TCAV sign pairing). The calibration is in
    um on the screen per degree at the live pixel size (RESOLUTION): one measured at another pixel size must be
    rescaled first.

    Without both polarities, an off frame or a cut the reading is invalid (its checks say which), but everything the
    frames allow is still computed and recorded. Saves steps/step_<time>.json (the reading and its checks,
    counts, the reference fit and its off frames' beam width, the summary of each L1 and L2 PV, each bunch-length
    and drift PV and each beam PV over the capture (acquire.summarise), each magnet and slow PV (pvs.SLOW) read once
    just after it, while the frames are processed (None if it didn't answer), timing (reads_after_reading: how long
    the step waited for those reads after the processing), peak memory, and each frame's pulse ID, timestamp,
    readbacks, tag, drop, intensity, beam x RMS and band statistics) and .npz (every frame's hand crop with the same,
    every update, the reference and the two median frames). The .npz is written in a background thread, so step()
    returns once the record is saved; the next step() waits for it and raises if writing it failed. Tag and drop are
    those read; both taggings are recorded beside them, and summarised and compared under tagging (tagging).
    """
    import resource
    import numpy as np
    from . import acquire, machine, pvs, screen

    start = time.perf_counter()
    capture = acquire.capture(seconds, drop_s)
    if not capture.frames:
        raise NoFrames(f"no frame in {seconds} s: is the camera publishing?")
    captured = time.perf_counter()
    # one read each, outside the capture (SLC among them), while the frames are processed (12-14: ~1 s off each step)
    reads = machine.describe_later([*pvs.MAGNETS, *pvs.SLOW])
    crops = np.stack([screen.trained_frame(f.data, capture.camera) for f in capture.frames])
    x = screen.x_positions(capture.camera["RESOLUTION"])
    read = screen.read_step(crops, capture.tags, capture.drop, background.image, x, streak_um_per_deg, cut_polarity)
    done = time.perf_counter()
    read_once = reads.result()

    reference = None
    if read.reference is not None:
        fitted = np.isfinite(read.reference.centroids)
        shifts = read.reference.shifts[fitted]
        widths = [1e3 * w for w, t in zip(read.x_rms, capture.tags) if t == "off" and w is not None]
        reference = {"off_frames": int(np.sum(capture.tags == "off")),
                     "unstreaked_off_frames": sum(w < 1e3 * screen.UNSTREAKED_X_RMS for w in widths),
                     "rows_fitted": int(fitted.sum()),
                     "shift_columns": {"min": float(shifts.min()), "max": float(shifts.max())},
                     "off_x_rms_mm": {"median": float(np.median(widths)), "max": max(widths)}}
    polarity = {}
    for sign in ("+", "-"):
        kept = read.kept[sign]
        stats = [read.stats[i] for i in kept if read.stats[i] is not None]
        polarity[sign] = {"frames": len(kept), "kept": len(stats),
                          "dropped": int(np.sum((capture.tags == sign) & capture.drop)),
                          "unstreaked": int(np.sum((capture.tags == sign) & ~capture.drop)) - len(kept)}
        if kept:
            polarity[sign]["intensity"] = float(np.median([read.intensity[i] for i in kept]))
        if stats:
            polarity[sign].update({k: float(np.median([s[k] for s in stats])) for k in ("x_d", "x_w")})
            polarity[sign]["x_d - x_w"] = float(np.median([s["x_d"] - s["x_w"] for s in stats]))
            polarity[sign]["witness_low"] = bool(np.mean([s["witness_low"] for s in stats]) > 0.5)
    r = read.reading
    record = {
        "background": background.path, "streak_um_per_deg": streak_um_per_deg, "cut_polarity": cut_polarity,
        "seconds": seconds, "drop_s": drop_s,
        "camera": capture.camera, "frames": len(capture.frames),
        "updates": dict(Counter(u.name for u in capture.updates)), "missing_pvs": list(capture.missing),
        "tags": dict(Counter(capture.tags)), "tagging": tagging(capture, read.kept), "reference": reference,
        "cut_row": read.cut, "polarity": polarity,
        "reading": None if r is None else {
            "spacing_um": 1e6 * r["spacing"], "drive_sigma_z_um": 1e6 * r["drive_sigma_z"],
            "witness_sigma_z_um": 1e6 * r["witness_sigma_z"],
            "drive_charge_fraction": r["drive_charge_fraction"], "edge_frac": r["edge_frac"],
            "cut_sens_um": 1e6 * r["cut_sens"], "polarity_disagreement": r["polarity_disagreement"]},
        "checks": read.checks, "valid": all(read.checks.values()),
        "phases": {name: acquire.summarise(capture.updates, name) for name in [*pvs.L1, *pvs.L2]},
        "drift": {name: acquire.summarise(capture.updates, name) for name in [*pvs.BLEN, *pvs.DRIFT]},
        "beam": {name: acquire.summarise(capture.updates, name) for name in pvs.BEAM},
        "magnets": {name: None if read_once[name] is None else read_once[name]["value"] for name in pvs.MAGNETS},
        "slow": {name: None if read_once[name] is None else read_once[name]["value"] for name in pvs.SLOW},
        "timing_s": {"capture": captured - start, "reading": done - captured,
                     "reads_after_reading": time.perf_counter() - done},
        "peak_memory_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "per_frame": {"pulse_id": [f.pulse_id for f in capture.frames],
                      "timestamp": [f.timestamp for f in capture.frames],
                      "amplitude": [None if np.isnan(a) else float(a) for a in capture.amplitude],
                      "phase": [None if np.isnan(p) else float(p) for p in capture.phase],
                      "tag": [str(t) for t in capture.tags], "drop": capture.drop.tolist(),
                      "readback_tag": [str(t) for t in capture.readback_tags],
                      "readback_drop": capture.readback_drop.tolist(),
                      "switch_tag": None if capture.switch_tags is None else [str(t) for t in capture.switch_tags],
                      "intensity": read.intensity, "x_rms": read.x_rms, "band_stats": read.stats}}
    path = save_record("steps", "step", record)
    arrays = {"crops": crops, **frame_arrays(capture), **{f"median_{s}": m for s, m in read.medians.items()}}
    if read.reference is not None:
        arrays.update(reference_image=read.reference.image, reference_centroids=read.reference.centroids,
                      reference_shifts=read.reference.shifts)
    # in the background: compressing every frame takes ~3 s, which the proposal and its writes need not wait for (12-14)
    global _npz_saving
    previous, _npz_saving = _npz_saving, _npz_writer.submit(np.savez_compressed, path.with_suffix(".npz"), **arrays)
    if previous is not None:
        previous.result()           # the step before's, written long since: raises here, once, if writing it failed
    return Reading(record, relative(path), read.medians, capture.updates)


def phases_test(seconds: float = 60) -> dict:
    """Every update of the L1 and L2 PVs (pvs.L1, pvs.L2) during `seconds`, without the camera (monitor_test).
    Saves to tests/phases_test_<time>."""
    from . import pvs

    return monitor_test("tests", "phases_test", [*pvs.L1, *pvs.L2], seconds)


def drift_test(seconds: float = 60) -> dict:
    """Every update of the bunch-length and drift PVs (pvs.BLEN, pvs.DRIFT) during `seconds`, without the camera
    (monitor_test). Saves to tests/drift_test_<time>."""
    from . import pvs

    return monitor_test("tests", "drift_test", [*pvs.BLEN, *pvs.DRIFT], seconds)


def monitor_test(kind: str, name: str, names: list[str], seconds: float) -> dict:
    """Every update of the PVs `names` during `seconds`, without the camera. For each PV, what step() records
    (acquire.summarise) with the standard deviation, minimum and maximum of the finite values, the pulse-ID steps
    between updates and the age of the first update (for a setpoint, the time since it was last written).

    Saves the summary to <kind>/<name>_<time>.json and, next to it, every update (.npz) and each PV
    against time (viz.phases, .png).
    """
    import numpy as np
    from . import acquire, machine, viz

    start = time.time()
    with machine.updates(names) as updates:
        time.sleep(seconds)
    updates = list(updates)
    summary = {"seconds": seconds, "pvs": {}}
    for pv in names:
        summary["pvs"][pv] = acquire.summarise(updates, pv)
        mine = [u for u in updates if u.name == pv]
        finite = [u.value for u in mine if np.isfinite(u.value)]
        if finite:
            summary["pvs"][pv].update(std=float(np.std(finite)), min=float(min(finite)), max=float(max(finite)))
        if mine:
            summary["pvs"][pv].update(pulse_id_steps=pulse_id_steps([u.pulse_id for u in mine]),
                                      first_age_s=start - mine[0].timestamp)
    path = save_record(kind, name, summary)
    np.savez_compressed(path.with_suffix(".npz"), name=[u.name for u in updates],
                        pulse_id=[u.pulse_id for u in updates], timestamp=[u.timestamp for u in updates],
                        value=[u.value for u in updates])
    viz.phases(updates, names, start, seconds).savefig(path.with_suffix(".png"))
    return summary


def optics_test() -> dict:
    """One read of each magnet supply (pvs.MAGNETS) against its value in the DAQ runs (pvs.MAGNETS_IN_DAQ): the
    live value, the DAQ's, and the difference, in the supply's units and in percent of the DAQ's (large for the
    correctors, which sit near 0); None for a supply that doesn't answer.

    Saves the summary to tests/optics_test_<time>.json.
    """
    from . import machine, pvs

    summary = {}
    for name, m in machine.describe(list(pvs.MAGNETS)).items():
        daq = pvs.MAGNETS_IN_DAQ[name]
        summary[name] = None if m is None else {"value": m["value"], "daq": daq, "units": m["units"],
                                                "difference": m["value"] - daq,
                                                "difference_pct": 100 * (m["value"] - daq) / abs(daq)}
    save_record("tests", "optics_test", summary)
    return summary


def check_pvs() -> dict:
    """One read of every PV in pvs.READ but the slice scans' (pvs.SLICE_READ: their precheck reads what a scan needs,
    and sextupole_pv_check.py the rest; Ryan 12-14) (machine.describe), for the start of a session: how many answer, which
    don't, and each one's value (an array's first element), element count, units, host, alarm severity and age (seconds
    since its timestamp: for a setpoint, since it was last written; for the gateway's PVs, since the gateway's update).

    Saves the summary to tests/check_pvs_<time>.json.
    """
    from . import machine, pvs

    got = machine.describe([name for name in pvs.READ if name not in pvs.SLICE_READ])
    now = time.time()
    summary = {"answered": sum(m is not None for m in got.values()), "pvs": len(got),
               "missing": [name for name, m in got.items() if m is None],
               "read": {name: None if m is None else {**m, "age_s": now - m["timestamp"]} for name, m in got.items()}}
    save_record("tests", "check_pvs", summary)
    return summary


def status() -> dict:
    """The shift's session from its records on disk (data/<shift>/), so it survives a kernel restart: how many
    records and when the first and latest were saved, how many steps were taken and how many were valid, and the
    latest step's path, reading, streak calibration and background."""
    records = sorted((DATA / SHIFT).glob("*/*.json"), key=lambda p: p.stat().st_mtime)
    step_paths = sorted((DATA / SHIFT / "steps").glob("step_*.json"))
    steps = [json.loads(p.read_text()) for p in step_paths]
    saved = [datetime.datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds") for p in records]
    summary = {"shift": SHIFT, "records": len(records), "first": saved[0] if saved else None,
               "latest": saved[-1] if saved else None, "steps": len(steps),
               "valid_steps": sum(step["valid"] for step in steps)}
    if steps:
        last = steps[-1]
        summary["last_step"] = {"path": relative(step_paths[-1]), "valid": last["valid"], "reading": last["reading"],
                                "streak_um_per_deg": last["streak_um_per_deg"], "background": last["background"]}
    return summary


def hold_test(seconds: float = 600) -> dict:
    """Every update of the L1, L2 and bunch-length PVs during `seconds` with nothing written (monitor_test): with
    PREQ's feedback off, the L1 readbacks' scatter and the BC11 bunch-length drift. Saves to
    tests/hold_test_<time>."""
    from . import pvs

    return monitor_test("tests", "hold_test", [*pvs.L1, *pvs.L2, *pvs.BLEN], seconds)


def staircase(kind: str, step: float, n: int, hold_s: float = 10) -> dict:
    """The write session's staircase: `n` moves of `step` deg on L1 or L2 (actuate.move_l1, move_l2), then one more,
    which the budget must refuse, then `n` of -`step` back; `hold_s` of nothing before each move and after the last.
    Every update of the L1, L2 and bunch-length PVs is recorded throughout. For each move: its ledger entry, and the
    median of each of those PVs over the hold before it and the hold after it (each move's effect on the L1 readbacks,
    the BC11 bunch length and the subbooster setpoints). Needs an armed session.

    Saves the summary to tests/staircase_<kind>_<time>.json and every update (.npz).
    """
    import numpy as np
    from . import actuate, machine, pvs

    names = [*pvs.L1, *pvs.L2, *pvs.BLEN]
    moves, refused = [], None

    def move(delta):                    # the ledger entry, with when the move began and ended (this host's clock)
        start = time.time()
        entry = {"L1": actuate.move_l1, "L2": actuate.move_l2}[kind](delta)
        moves.append({**entry, "began": start, "ended": time.time()})

    with machine.updates(names) as updates:
        for delta in [step] * n + [None] + [-step] * n:
            time.sleep(hold_s)
            if delta is None:                                   # one more step up: the budget must refuse it
                try:
                    move(step)
                    move(-step)
                except ValueError as e:
                    refused = str(e)
                continue
            move(delta)
        time.sleep(hold_s)
    updates = list(updates)

    def medians(start, end):            # a PV that didn't update in the hold: the value it was holding
        out = {}
        for pv in names:
            mine = [u for u in updates if u.name == pv and np.isfinite(u.value)]
            values = [u.value for u in mine if start <= u.timestamp < end] or \
                [u.value for u in mine if u.timestamp < start][-1:]
            out[pv] = float(np.median(values)) if values else None
        return out

    summary = {"kind": kind, "step": step, "n": n, "hold_s": hold_s, "refused": refused,
               "moves": [{**m, "hold_before": medians(m["began"] - hold_s, m["began"]),
                          "hold_after": medians(m["ended"], m["ended"] + hold_s)} for m in moves]}
    path = save_record("tests", f"staircase_{kind}", summary)
    np.savez_compressed(path.with_suffix(".npz"), name=[u.name for u in updates],
                        pulse_id=[u.pulse_id for u in updates], timestamp=[u.timestamp for u in updates],
                        value=[u.value for u in updates])
    return summary


_pv_log: dict | None = None     # the running PV log: its thread and stop event


def start_pv_log(names: list[str] | None = None, file_s: float = 3600) -> None:
    """Optional (off unless started; Ryan 11-26): a background thread records every update of `names` (default
    the L1 and L2 phase, bunch-length, beam and TCAV PVs, about 440 a second at 10 Hz) over the whole session,
    between steps and during holds too, one file per `file_s` (logs/pvlog_<time>.npz: each update's PV,
    pulse ID, timestamp and value). Runs beside step()'s own monitors. stop_pv_log() saves the last file and ends it."""
    import threading

    import epics
    from . import pvs

    global _pv_log
    if _pv_log is not None:
        raise RuntimeError("the PV log is already running")
    names = names or [*pvs.L1, *pvs.L2, *pvs.BLEN, *pvs.BEAM, pvs.TCAV_AMPLITUDE, pvs.TCAV_PHASE]
    stop = threading.Event()
    epics.ca.use_initial_context()          # made here, in the main thread; CAThread attaches the log's thread to it
    thread = epics.ca.CAThread(target=_pv_log_loop, args=(names, file_s, stop), daemon=True)
    _pv_log = {"thread": thread, "stop": stop}
    thread.start()


def stop_pv_log() -> None:
    """End the PV log, saving its last file."""
    global _pv_log
    if _pv_log is not None:
        _pv_log["stop"].set()
        _pv_log["thread"].join()
    _pv_log = None


def _pv_log_loop(names: list[str], file_s: float, stop) -> None:
    import numpy as np
    from . import machine

    while not stop.is_set():
        began = datetime.datetime.now()
        path = folder("logs") / f"pvlog_{began:%Y%m%d_%H%M%S}.npz"     # the shift's when the file began
        try:
            with machine.updates(names) as got:
                stop.wait(file_s)
        except Exception as e:                  # a PV that doesn't answer: say so and try again, the log keeps going
            print(f"PV log: {e!r}; trying again in 10 s")
            stop.wait(10)
            continue
        np.savez_compressed(path, name=[u.name for u in got], pulse_id=[u.pulse_id for u in got],
                            timestamp=[u.timestamp for u in got], value=[u.value for u in got])

