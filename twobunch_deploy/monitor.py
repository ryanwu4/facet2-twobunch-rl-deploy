"""The monitor notebook's views (monitor.ipynb, Ryan 12-02). Read-only: everything comes from the records directory
(session.DATA), so a second kernel can draw it while the console's kernel runs a trial. It never arms and writes
nothing to the machine; it saves only its own figures and table, in the plots/ folder of each trial's shift. It reads
the shift folders and the day folders of the records from before 12-06 (session.py).

  live()             every 30 s, one screen: the status line and the LPS page, or during the sextupole block the
                     sextupole page and the return trials; saves each finished trial's figures and the tables
  lps_page()         the newest step's median frames and frame offsets, and the slew block's progress, in one figure
  sextupole_page()   the newest slice scan's x', y' and charge against energy, J, slopes, offsets and movers, in one
                     figure
  status()           armed or not and by whom, our net move, the running trial and its progress, the last step
  trials(...)        the plan's trials, and the one running, with their proposals (plan and episode logs)
  table(...)         one row per trial: its score (mean spacing error), the fraction within 10 um, holds, clips, ...
  convergence(...)   spacing and sigma_z error, goal cost and net moves against proposal number: one line per trial,
                     the latest block bold, each controller's median
  blocks(...)        each block's trials joined, against the deploy simulation's expected ranges
  slews(...)         the newest slew block: spacing and the policy's length against their stepped goals, net moves
  slew_table(...)    one row per slew trial and goal segment: its mean spacing error, proposals until within 10 um
  hold_series(t)     a hold or a watch against time, with the charge, the L2 klystron phases and ops' PREQ moves
  health(...)        charge, bunch lengths, L1 and L2 phases, step validity and period over the session
  latest_step()      the newest step's figure (viz.step)
  latest_scan()      the newest slice scan's figure (as sextupoles.slice_measure saved it) under its status line
  scan_history(...)  the slice scans against time: slopes, offsets and J; the movers and strengths at each scan
  return_table(...)  one row per sextupole return trial: block, detune, method, scans, within tolerance, misses, J;
                     each method's totals

A return trial is scored as the deploy simulation scored them: the mean spacing error over its proposals' readings,
and the fraction of them within 10 um. A slew trial (12-17) is scored the same way per goal segment (the proposals
between two goal changes, each against the goal in force), with the proposals until the first reading within 10 um.
"""
from __future__ import annotations

import csv
import datetime
import json
import time
from pathlib import Path

import numpy as np

from . import advise, controller, es, machine, pvs, session

CONTROLLERS = ("mbrl", "es", "simplex", "none")
COLOURS = {"mbrl": "C0", "es": "C3", "simplex": "C2", "none": "0.45"}
PANELS = {"spacing": "spacing error (um)", "sigma_z": "drive sigma_z error (um)", "cost": "goal cost",
          "L1": "net L1 move (deg)", "L2": "net L2 move (deg)"}
# The deploy simulation's return trials (twobunch-s2e-rl es_protocol_sim: default budget, 0.5 / 0.75 deg detunes, the
# trained delays, seed 5151), scored as score() scores a trial: the mean spacing error of the readings its 32 proposals
# were made on (the detuned start, then the readings after writes 1-31), phase noise included; the range over the
# four detune directions (um).
EXPECTED = {"mbrl": (15.9, 19.8), "es": (23.1, 42.9), "none": (28.9, 63.4)}
WITHIN_UM = 10.0
WINDOW_HOURS = 12           # the views' default window: a night shift stays in view across midnight (12-04)
NC_PER_ELECTRON = 1.602176634e-10

_steps: dict = {}           # step records read so far, by path (they don't change once written)
_scans: dict = {}           # slice-scan records read so far (without their per-shot arrays), by path
_newest_shots: dict = {}    # the newest accepted slice scan's shots and objective, recomputed from its record, by path
PAGE = (18, 8)              # in: live()'s one figure per view, about 1800 x 800 px, one screen of a landscape window
_manifests: dict = {}       # policy manifests read so far, by policy name


# --- reading the records ---------------------------------------------------------------------------------------

def _since(since) -> datetime.datetime:
    """`since` as a datetime: None is WINDOW_HOURS ago, "all" the beginning; a date or "YYYY-MM-DD HH:MM" string."""
    if since is None:
        return datetime.datetime.now() - datetime.timedelta(hours=WINDOW_HOURS)
    if since == "all":
        return datetime.datetime.min
    if isinstance(since, datetime.datetime):
        return since
    if isinstance(since, datetime.date):
        return datetime.datetime.combine(since, datetime.time())
    return datetime.datetime.fromisoformat(since)


def _plan_logs() -> list[Path]:
    """Every plan log: the shifts' (<shift>/logs/) and the day folders' before 12-06 (<day>_V2/)."""
    return [*session.DATA.glob("*/logs/plan_*.jsonl"), *session.DATA.glob("*_V2/plan_*.jsonl")]


def _jsonl(path: Path) -> list[dict]:
    """A JSON-lines file's entries; a line still being written (not yet valid JSON) is left out."""
    out = []
    for line in Path(path).read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def _step(path: str) -> dict | None:
    """A step record (cached), or None if it isn't there or is still being written."""
    p = session.local(path)
    if p not in _steps:
        try:
            _steps[p] = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            return None
    return _steps[p]


def _goal_terms(name: str | None) -> list[dict]:
    """The goals of the policy an episode was scored on, from its manifest: the episode log's first line names it
    (`goals_of`, 12-15; before that `policy`, in an MBRL episode only), and this kernel's own advise.policy() may be
    another. This kernel's policy for a log that names none."""
    if name is None:
        return advise.policy().manifest["goals"]
    if name not in _manifests:
        _manifests[name] = json.loads((controller.POLICIES / name / "policy.json").read_text())
    return _manifests[name]["goals"]


def _cost(values: dict, goal: dict, terms: list[dict]) -> float:
    """The training reward's goal term, as ES minimises it (es.py)."""
    return float(sum(es.WEIGHTS[g["key"]] * abs(controller.transform(values[g["key"]], g["transform"])
                                                - controller.transform(goal[g["key"]], g["transform"])) / g["scale"]
                     for g in terms))


def _episode(path: Path) -> dict:
    """An episode log: its controller, policy and goal, proposals (with their decisions; each against the goal in
    force when it was made, which a slew changes), holds, alerts and run lines. `length` is the policy's second goal:
    the drive's sigma_z, or the witness's for a witness policy."""
    entries = _jsonl(path)
    first = entries[0] if entries else {}
    goal, name = first.get("goal_record", {}), first.get("goal")
    terms = _goal_terms(first.get("goals_of") or first.get("policy"))
    length = terms[1]["key"]
    proposals, holds, runs, alerts, decided = [], [], [], 0, {}
    for e in entries[1:]:
        if "goal_change" in e:
            goal, name = e["goal_record"], e["goal_change"]
        elif "made" in e:
            v = e["values"]
            proposals.append({
                "n": e["proposal"], "t": datetime.datetime.fromisoformat(e["time"]), "reading": e["reading"],
                "spacing_um": 1e6 * v["bunch_spacing"], "sigma_z_um": 1e6 * v["drive_sigma_z"],
                "spacing": 1e6 * abs(v["bunch_spacing"] - goal["bunch_spacing"]),
                "sigma_z": 1e6 * abs(v["drive_sigma_z"] - goal["drive_sigma_z"]), "cost": _cost(v, goal, terms),
                "goal": name, "length": 1e6 * abs(v[length] - goal[length]), "length_um": 1e6 * v[length],
                "goal_length_um": 1e6 * goal[length],
                "L1": e["net"][0], "L2": e["net"][1], "change": e["change"], "asked": e["asked"],
                "clipped": any(abs(c - a) > 1e-9 for c, a in zip(e["change"], e["asked"])),
                "period_s": e.get("period_s"), "external": e.get("external") or {}, "armed": e.get("armed"),
                "goal_spacing_um": 1e6 * goal["bunch_spacing"], "goal_sigma_z_um": 1e6 * goal["drive_sigma_z"]})
        elif "decision" in e and "proposal" in e:
            decided[e["proposal"]] = e["decision"]
        elif "held" in e:
            holds.append({"t": datetime.datetime.fromisoformat(e["time"]), "beam_state": e.get("beam_state"),
                          "failed": e.get("failed", [])})
        elif "alert" in e:
            alerts += 1
        elif "run" in e:
            runs.append(e)
    for p in proposals:
        p["decision"] = decided.get(p["n"])
    return {"controller": first.get("label") or first.get("controller"),      # the plan's name ("mbrl:<policy>")
            "goal": first.get("goal"), "goal_record": first.get("goal_record"),
            "policy": first.get("goals_of") or first.get("policy"), "length_key": length,
            "start": datetime.datetime.fromisoformat(first["time"]) if "time" in first else None,
            "proposals": proposals, "holds": holds, "alerts": alerts, "runs": runs}


def trials(since=None, kinds=None, controller=None, goal=None) -> list[dict]:
    """The trials since `since` (None: the last WINDOW_HOURS; "all"; "YYYY-MM-DD HH:MM"), oldest first: each plan-log
    line with its episode, then the trial running now if there is one (running True, from the newest episode log with
    a run started and not stopped). Filters: `kinds` ("return", "hold", "watch"), `controller`, `goal`."""
    start = _since(since)
    out, logged = [], set()
    for plan in _plan_logs():                   # all of them: before 12-06 a kernel kept its first day's plan log
        for line in _jsonl(plan):
            t = datetime.datetime.fromisoformat(line["time"])
            log = session.local(line["episode_log"])
            logged.add(log.name)
            if t < start or not log.exists():
                continue
            out.append({"kind": line["trial"], "time": t, "block": line.get("block"), "detune": line.get("detune"),
                        "order": line.get("order"), "stop": line["stop"], "minutes": line.get("minutes"),
                        "episode_log": str(log),
                        "running": False, **_episode(log), "controller": line["controller"],
                        "goal": line["goal"]})
    out.sort(key=lambda t: t["time"])
    running = _running(start, logged)
    if running is not None:
        out.append(running)
    return [t for t in out if (kinds is None or t["kind"] in kinds) and (controller is None or t["controller"] ==
            controller) and (goal is None or t["goal"] == goal)]


def _running(start: datetime.datetime, logged: set) -> dict | None:
    """The newest episode log, if it began after `start`, is in no plan log, and its last run started and hasn't
    stopped: the trial running now (in a shift folder: the code that wrote day folders no longer runs)."""
    logs = sorted(session.DATA.glob("*/logs/episode_*.jsonl"), key=lambda p: p.name)   # names sort by date and time
    for log in reversed(logs):
        if log.name in logged:
            return None
        e = _episode(log)
        if not e["runs"] or e["runs"][-1].get("run") != "started" or (e["start"] and e["start"] < start):
            return None
        run = e["runs"][-1]
        schedule = run.get("schedule") or []
        kind = "slew" if len(schedule) > 1 else "return" if schedule else "hold" if run.get("armed") else "watch"
        return {"kind": kind, "time": e["start"], "block": None, "detune": None, "order": None, "stop": None,
                "minutes": run.get("minutes"), "planned": sum(n for _, n in run.get("schedule") or []) or None,
                "episode_log": str(log), "running": True, **e}
    return None


# --- tables -------------------------------------------------------------------------------------------------------

def score(trial: dict) -> dict:
    """A trial's numbers: the mean spacing error over its proposals' readings (the deploy simulation's score), the
    fraction within 10 um, the first reading's error, mean sigma_z error, holds, alerts, clipped proposals, median
    step period."""
    p = trial["proposals"]
    spacing = np.array([q["spacing"] for q in p])
    periods = [q["period_s"] for q in p if q["period_s"]]
    return {"proposals": len(p), "start_um": float(spacing[0]) if len(p) else None,
            "mean_um": float(spacing.mean()) if len(p) else None,
            "within_10um": float(np.mean(spacing <= WITHIN_UM)) if len(p) else None,
            "sigma_z_um": float(np.mean([q["sigma_z"] for q in p])) if len(p) else None,
            "holds": len(trial["holds"]), "alerts": trial["alerts"], "clipped": sum(q["clipped"] for q in p),
            "period_s": float(np.median(periods)) if periods else None}


def table(trial_list: list[dict] | None = None, since=None, path: Path | None = None, show: bool = True) -> list[dict]:
    """One row per trial (the last WINDOW_HOURS' by default), printed (unless not `show`); written as CSV to `path`
    if given. Returns the rows."""
    rows = []
    for t in trial_list if trial_list is not None else trials(since):
        d = t.get("detune") or {}
        rows.append({"time": t["time"].strftime("%m-%d %H:%M") if t["time"] else "", "kind": t["kind"],
                     "controller": t["controller"], "goal": t["goal"], "block": t.get("block") or "",
                     "detune_L1": d.get("L1"), "detune_L2": d.get("L2"), **score(t),
                     "stop": "running" if t["running"] else t["stop"]})
    if path is not None:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["time"])
            w.writeheader()
            w.writerows(rows)
    if not show:
        return rows
    print(f"{'time':11} {'kind':6} {'ctrl':7} {'goal':8} {'detune L1/L2':14} {'n':>3} {'start':>6} {'mean':>6} "
          f"{'<=10um':>6} {'holds':>5} {'clip':>4} {'period':>6}  stop")
    for r in rows:
        det = "" if r["detune_L1"] is None else f"{r['detune_L1']:+.2f}/{r['detune_L2']:+.2f}"
        num = lambda v, f: "" if v is None else format(v, f)   # noqa: E731
        print(f"{r['time']:11} {r['kind']:6} {r['controller']:7} {str(r['goal'])[:8]:8} {det:14} {r['proposals']:3d} "
              f"{num(r['start_um'], '6.1f')} {num(r['mean_um'], '6.1f')} {num(r['within_10um'], '6.2f')} "
              f"{r['holds']:5d} {r['clipped']:4d} {num(r['period_s'], '6.1f')}  {r['stop']}")
    return rows


def score_slew(trial: dict) -> list[dict]:
    """A slew trial's segments (the proposals between two goal changes), each scored as score() scores a return trial,
    against the goal in force: the mean spacing error over its readings, the fraction within 10 um, the mean error of
    the policy's length goal; and `settle`, the proposals until the first reading within 10 um (None: none was). A
    segment's first reading is still the last goal's, so the mean includes the transit."""
    segments = []
    for q in trial["proposals"]:
        if not segments or segments[-1]["goal"] != q["goal"]:
            segments.append({"goal": q["goal"], "first": q["n"], "rows": []})
        segments[-1]["rows"].append(q)
    for seg in segments:
        rows = seg.pop("rows")
        spacing = np.array([q["spacing"] for q in rows])
        within = np.flatnonzero(spacing <= WITHIN_UM)
        seg.update({"proposals": len(rows), "start_um": float(spacing[0]), "mean_um": float(spacing.mean()),
                    "within_10um": float(np.mean(spacing <= WITHIN_UM)),
                    "settle": int(within[0]) + 1 if len(within) else None,
                    "length_um": float(np.mean([q["length"] for q in rows]))})
    return segments


def slew_table(trial_list: list[dict] | None = None, since=None, path: Path | None = None,
               show: bool = True) -> list[dict]:
    """One row per slew trial and goal segment (the last WINDOW_HOURS' slews by default), printed (unless not `show`);
    written as CSV to `path` if given. Returns the rows."""
    rows = []
    for t in trial_list if trial_list is not None else trials(since, kinds=("slew",)):
        if t["kind"] != "slew":
            continue
        for seg in score_slew(t):
            rows.append({"time": t["time"].strftime("%m-%d %H:%M") if t["time"] else "", "controller": t["controller"],
                         "policy": t.get("policy") or "", "block": t.get("block") or "", **seg,
                         "stop": "running" if t["running"] else t["stop"]})
    if path is not None:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["time"])
            w.writeheader()
            w.writerows(rows)
    if not show:
        return rows
    print(f"{'time':11} {'ctrl':5} {'goal':4} {'from':>4} {'n':>3} {'start':>6} {'mean':>6} {'<=10um':>6} "
          f"{'settle':>6} {'length':>6}  policy")
    for r in rows:
        print(f"{r['time']:11} {r['controller'][:4]:5} {str(r['goal'])[:4]:4} {r['first']:4d} {r['proposals']:3d} "
              f"{r['start_um']:6.1f} {r['mean_um']:6.1f} {r['within_10um']:6.2f} "
              f"{'' if r['settle'] is None else r['settle']:>6} {r['length_um']:6.1f}  {r['policy']}")
    return rows


# --- figures ------------------------------------------------------------------------------------------------------

def _block_key(trial: dict) -> str | None:
    """A return trial's block: the plan's block id, or (for records from before block ids) its detune and order."""
    if trial.get("block"):
        return trial["block"]
    return json.dumps([trial.get("detune"), trial.get("order")], sort_keys=True) if trial.get("detune") else None


def _latest_block(trial_list: list[dict]) -> set:
    """The episode logs of the newest block's trials, and of the trial running now."""
    bold = {t["episode_log"] for t in trial_list if t["running"]}
    keys = [_block_key(t) for t in trial_list if _block_key(t)]
    if keys:
        bold |= {t["episode_log"] for t in trial_list if _block_key(t) == keys[-1]}
    elif trial_list:
        bold.add(trial_list[-1]["episode_log"])
    return bold


def convergence(trial_list: list[dict] | None = None, show=("spacing", "sigma_z", "cost", "moves"), since=None,
                controller=None, goal=None, axes=None):
    """Each trial's errors, goal cost and net moves against proposal number: the return trials of the last
    WINDOW_HOURS by default (and the one running), faded, the latest block's bold, each controller's median (over 2 or
    more trials) dashed. `show`: any of "spacing", "sigma_z", "cost", "L1", "L2" ("moves" is both L1 and L2). Returns
    the figure; with `axes` (one per panel), draws on those (lps_page)."""
    import matplotlib.pyplot as plt

    if trial_list is None:
        trial_list = trials(since, kinds=("return",), controller=controller, goal=goal)
    panels = [k for s in show for k in (("L1", "L2") if s == "moves" else (s,))]
    alone = axes is None
    if alone:
        fig, axes = plt.subplots(len(panels), 1, figsize=(9, 2.3 * len(panels) + 0.6), sharex=True, squeeze=False)
    else:
        fig, axes = axes[0].figure, np.reshape(axes, (-1, 1))
    bold = _latest_block(trial_list)
    for ax, key in zip(axes[:, 0], panels):
        by = {}
        for t in trial_list:
            n = [p["n"] for p in t["proposals"]]
            y = [p[key] for p in t["proposals"]]
            strong = t["episode_log"] in bold
            ax.plot(n, y, color=COLOURS.get(t["controller"], "k"), lw=2.2 if strong else 0.9,
                    alpha=1.0 if strong else 0.3, marker="o" if strong else None, ms=3)
            by.setdefault(t["controller"], []).append(dict(zip(n, y)))
        for c, curves in by.items():
            if len(curves) < 2:
                continue
            ns = sorted({k for cv in curves for k in cv})
            med = [np.median([cv[k] for cv in curves if k in cv]) for k in ns]
            ax.plot(ns, med, color=COLOURS.get(c, "k"), lw=2.0, ls="--")
        if key == "spacing":
            ax.axhline(WITHIN_UM, color="0.6", lw=0.8, ls=":")
        if key in ("L1", "L2"):
            ax.axhline(0, color="0.6", lw=0.8)
        ax.set_ylabel(PANELS[key])
    for ax in axes[-1:, 0] if alone else axes[:, 0]:
        ax.set_xlabel("proposal")
    handles = [plt.Line2D([], [], color=COLOURS[c], lw=2, label=c) for c in CONTROLLERS
               if any(t["controller"] == c for t in trial_list)]
    handles += [plt.Line2D([], [], color="k", lw=2, ls="--", label="median"),
                plt.Line2D([], [], color="k", lw=2.2, marker="o", ms=3, label="latest block")]
    axes[0, 0].legend(handles=handles, fontsize=8, ncol=len(handles), loc="upper right")
    window = f" since {_since(since):%m-%d %H:%M}" if since else f" in the last {WINDOW_HOURS} h"
    axes[0, 0].set_title(f"{len(trial_list)} trials{window}", fontsize=9)
    if alone:
        fig.tight_layout()
    return fig


def _blocks(trial_list: list[dict]) -> dict:
    """The finished return trials by block (a plan block's id; else the same detune and order), oldest first."""
    out = {}
    for t in trial_list:
        if t["kind"] == "return" and not t["running"] and _block_key(t):
            out.setdefault(_block_key(t), {})[t["controller"]] = t
    return out


def blocks(trial_list: list[dict] | None = None, since=None):
    """Each block's trials, scored (mean spacing error), joined by a line; each controller's expected range from the
    deploy simulation shaded; in the title, the median paired difference to MBRL and how often MBRL did better.
    Returns the figure."""
    import matplotlib.pyplot as plt

    groups = _blocks(trial_list if trial_list is not None else trials(since, kinds=("return",)))
    present = [c for c in CONTROLLERS if any(c in g for g in groups.values())]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for i, c in enumerate(present):
        if c in EXPECTED:
            ax.fill_between([i - 0.3, i + 0.3], *EXPECTED[c], color=COLOURS[c], alpha=0.12, lw=0)
    for g in groups.values():
        xs = [i for i, c in enumerate(present) if c in g]
        ys = [score(g[present[i]])["mean_um"] for i in xs]
        ax.plot(xs, ys, color="0.6", lw=0.8)
        for x, y in zip(xs, ys):
            ax.plot(x, y, "o", color=COLOURS[present[x]], ms=6)
    notes = []
    for c in present:
        if c == "mbrl":
            continue
        diffs = [score(g[c])["mean_um"] - score(g["mbrl"])["mean_um"] for g in groups.values()
                 if c in g and "mbrl" in g]
        if diffs:
            notes.append(f"{c} - mbrl: median {np.median(diffs):+.1f} um, mbrl better in "
                         f"{sum(d > 0 for d in diffs)} of {len(diffs)}")
    ax.set_xticks(range(len(present)), present)
    ax.set_ylabel("mean spacing error over the trial (um)")
    ax.set_title(f"{len(groups)} blocks; shaded: the deploy simulation's range for 32-proposal trials\n" +
                 "\n".join(notes), fontsize=9)
    fig.tight_layout()
    return fig


def slews(trial_list: list[dict] | None = None, since=None, axes=None):
    """The newest slew block's trials (of `trial_list`, or of the last WINDOW_HOURS, with the one running) against
    proposal number: the spacing and the policy's length as read, each goal as a stepped black line, and the net L1
    and L2 moves; one line per controller, the goal changes dotted. Returns the figure, None if there is no slew; with
    `axes` (four), draws on those (lps_page)."""
    import matplotlib.pyplot as plt

    found = [t for t in (trial_list if trial_list is not None else trials(since)) if t["kind"] == "slew"
             and t["proposals"]]
    if not found:
        return None
    done = [t for t in found if not t["running"]]
    block = [t for t in done if t.get("block") and t["block"] == done[-1].get("block")] or done[-1:]
    if found[-1]["running"]:            # no block id yet: it belongs to the newest block if that is short of its order
        block = (block if block and len(block) < len(block[0].get("order") or []) else []) + found[-1:]
    longest = max(block, key=lambda t: len(t["proposals"]))["proposals"]
    panels = (("spacing_um", "goal_spacing_um", "spacing (um)"),
              ("length_um", "goal_length_um", f"{block[-1]['length_key']} (um)"), ("L1", None, PANELS["L1"]),
              ("L2", None, PANELS["L2"]))
    alone = axes is None
    if alone:
        fig, axes = plt.subplots(len(panels), 1, figsize=(9, 2.3 * len(panels) + 0.6), sharex=True)
    else:
        fig = axes[0].figure
    for ax, (key, goal, label) in zip(axes, panels):
        for t in block:
            ax.plot([q["n"] for q in t["proposals"]], [q[key] for q in t["proposals"]], marker="o", ms=3, lw=1.6,
                    color=COLOURS.get(t["controller"], "C4"), label=t["controller"])    # "mbrl:<another policy>"
        if goal:
            ax.step([q["n"] for q in longest], [q[goal] for q in longest], where="post", color="k", lw=1.2,
                    label="goal")
        else:
            ax.axhline(0, color="0.6", lw=0.8)
        for seg in score_slew({"proposals": longest})[1:]:
            ax.axvline(seg["first"] - 0.5, color="0.6", lw=0.8, ls=":")
        ax.set_ylabel(label)
    axes[0].legend(fontsize=8 if alone else 7, ncol=len(block) + 1 if alone else 3, loc="upper right")
    for ax in axes[-1:] if alone else axes:
        ax.set_xlabel("proposal")
    names = "".join(str(seg["goal"]) for seg in score_slew({"proposals": longest}))
    policy = next((t["policy"] for t in block if t.get("policy")), None)
    axes[0].set_title(f"slew {names}, policy {policy}, {block[-1]['time']:%m-%d %H:%M}"
                      + (" (running)" if block[-1]["running"] else ""), fontsize=9)
    if alone:
        fig.tight_layout()
    return fig


def hold_series(trial: dict):
    """A hold or a watch against minutes from its start: spacing and sigma_z with their goals (holds marked),
    our net moves, the injector charge, the L2 klystron phases that moved more than 0.5 deg, and ops' PREQ moves (an
    L1-external session). Returns the figure."""
    import matplotlib.pyplot as plt

    p = trial["proposals"]
    t0 = trial["start"] or (p[0]["t"] if p else datetime.datetime.now())
    m = [(q["t"] - t0).total_seconds() / 60 for q in p]
    steps = [_step(q["reading"]) for q in p]
    charge = [NC_PER_ELECTRON * s["beam"][pvs.MONITOR["charge"]]["median"]
              if s and s.get("beam", {}).get(pvs.MONITOR["charge"], {}).get("median") is not None else np.nan
              for s in steps]
    klys = {n: [s["slow"].get(n) if s and s.get("slow") and s["slow"].get(n) is not None else np.nan for s in steps]
            for n in pvs.MONITOR["L2 klystron phases"]}
    moved = {n: v for n, v in klys.items() if np.sum(np.isfinite(v)) > 1 and np.nanmax(v) - np.nanmin(v) > 0.5}
    external = [q["external"].get("L1", np.nan) for q in p]
    panels = ["spacing", "sigma_z", "moves", "charge"] + (["klystrons"] if moved else []) + \
             (["external"] if np.isfinite(external).any() else [])
    fig, axes = plt.subplots(len(panels), 1, figsize=(9, 2.0 * len(panels) + 0.6), sharex=True, squeeze=False)
    colour = COLOURS.get(trial["controller"], "k")
    for ax, key in zip(axes[:, 0], panels):
        if key in ("spacing", "sigma_z"):
            ax.plot(m, [q[f"{key}_um"] for q in p], "o-", color=colour, ms=3, lw=1)
            ax.plot(m, [q[f"goal_{key}_um"] for q in p], color="k", lw=1, ls="--")
            ax.set_ylabel(f"{key} (um)")
        elif key == "moves":
            ax.plot(m, [q["L1"] for q in p], color=colour, lw=1.5, label="L1")
            ax.plot(m, [q["L2"] for q in p], color=colour, lw=1.5, ls="--", label="L2")
            ax.legend(fontsize=8)
            ax.set_ylabel("our net move (deg)")
        elif key == "charge":
            ax.plot(m, charge, "o-", color="0.3", ms=3, lw=1)
            ax.set_ylabel("charge, IN10 (nC)")
        elif key == "klystrons":
            for n, v in moved.items():
                ax.plot(m, v, lw=1.2, label=n)
            ax.legend(fontsize=7)
            ax.set_ylabel("L2 klystron phase (deg)")
        else:
            ax.plot(m, external, color="0.3", lw=1.2)
            ax.set_ylabel("ops' PREQ move (deg)")
        for h in trial["holds"]:
            ax.axvline((h["t"] - t0).total_seconds() / 60, color="r" if h["beam_state"] else "0.7", lw=0.6, alpha=0.6)
    axes[-1, 0].set_xlabel("minutes from the start")
    axes[0, 0].set_title(f"{trial['kind']} {trial['controller']} on goal {trial['goal']}, {t0:%m-%d %H:%M}"
                         f"{' (running)' if trial['running'] else ''}; holds marked (red: beam state)", fontsize=9)
    fig.tight_layout()
    return fig


def _step_files(since: datetime.datetime) -> list[tuple[datetime.datetime, Path]]:
    """The step records saved at or after `since`, oldest first, with their times from their names: the shifts'
    (<shift>/steps/step_<YYYYMMDD>_<HHMMSS>.json) and the day folders' before 12-06 (<day>_S5/step_<HHMMSS>.json)."""
    out = []
    for f in session.DATA.glob("*/steps/step_*.json"):
        out.append((datetime.datetime.strptime(f.stem.removeprefix("step_"), "%Y%m%d_%H%M%S"), f))
    for folder in session.DATA.glob("*_S5"):
        try:
            day = datetime.date.fromisoformat(folder.name.split("_")[0])
        except ValueError:
            continue
        for f in folder.glob("step_*.json"):
            t = datetime.datetime.strptime(f.stem.removeprefix("step_"), "%H%M%S").time()
            out.append((datetime.datetime.combine(day, t), f))
    return sorted(t for t in out if t[0] >= since)


def health(since=None, hours: float | None = None):
    """Over the session (the last WINDOW_HOURS, `since`, or the last `hours`), from each step's record: the injector
    charge, BC11 and BC14 bunch length (percent from their medians), the L1 phase readbacks and setpoints, the L2
    setpoints, and each step's validity and period; the trials shaded by controller. Returns the figure."""
    import matplotlib.pyplot as plt

    start = datetime.datetime.now() - datetime.timedelta(hours=hours) if hours else _since(since)
    files = _step_files(start)
    t = [f[0] for f in files]
    rec = [_step(str(f[1])) for f in files]

    def med(section, name):
        return np.array([r.get(section, {}).get(name, {}).get("median") if r else None for r in rec], float)

    fig, axes = plt.subplots(5, 1, figsize=(10, 11), sharex=True)
    axes[0].plot(t, NC_PER_ELECTRON * med("beam", pvs.MONITOR["charge"]), ".-", color="0.3", ms=3, lw=0.8)
    axes[0].set_ylabel("charge, IN10 (nC)")
    for key, style in (("BC11 bunch length", "C0"), ("BC14 bunch length", "C1")):
        v = med("drift", pvs.MONITOR[key])
        axes[1].plot(t, 100 * (v / np.nanmedian(v) - 1) if np.isfinite(v).any() else v, ".-", color=style, ms=3,
                     lw=0.8, label=key)
    axes[1].legend(fontsize=8)
    axes[1].set_ylabel("bunch length,\n% from median")
    for name in pvs.MONITOR["L1 phase readbacks"]:
        axes[2].plot(t, med("phases", name), ".", ms=3, label=name.split(":")[2] + " readback")
    for name in pvs.MONITOR["L1 phase setpoints"]:
        axes[2].plot(t, [r.get("phases", {}).get(name, {}).get("last") if r else None for r in rec], lw=1,
                     label=name.split(":")[2] + " PREQ")
    axes[2].legend(fontsize=7, ncol=2)
    axes[2].set_ylabel("L1 phase (deg)")
    for name in pvs.MONITOR["L2 setpoints"]:
        axes[3].plot(t, [r.get("phases", {}).get(name, {}).get("last") if r else None for r in rec], lw=1,
                     label=name.split(":")[0])
    axes[3].legend(fontsize=7, ncol=3)
    axes[3].set_ylabel("L2 setpoints (deg)")
    valid = [1 if r and r.get("valid") else 0 for r in rec]
    axes[4].plot(t, valid, "|", color="k", ms=8)
    axes[4].set_yticks([0, 1], ["invalid", "valid"])
    period = axes[4].twinx()
    period.plot(t[1:], [(b - a).total_seconds() for a, b in zip(t, t[1:])], ".", color="C2", ms=3)
    period.set_ylabel("step period (s)", color="C2")
    for tr in trials(start):
        end = tr["proposals"][-1]["t"] if tr["proposals"] else tr["time"]
        for ax in axes:
            ax.axvspan(tr["start"] or tr["time"], end, color=COLOURS.get(tr["controller"], "0.8"), alpha=0.08, lw=0)
    axes[0].set_title(f"{len(files)} steps since {start:%m-%d %H:%M}; trials shaded by controller", fontsize=9)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def _newest_step():
    """The newest step whose record and .npz are both there: (time, path, record, its medians, its updates), or None.
    A step still being saved (its record first, then the .npz of all its frames, a few seconds) is passed over for the
    one before it."""
    for t, path in reversed(_step_files(_since("all"))[-3:]):
        try:
            record = json.loads(path.read_text())
            with np.load(path.with_suffix(".npz")) as saved:
                medians = {s: saved[f"median_{s}"] for s in "+-" if f"median_{s}" in saved}
                updates = [machine.Update(str(n), int(i), float(ts), float(v)) for n, i, ts, v in
                           zip(saved["update_name"], saved["update_pulse_id"], saved["update_timestamp"],
                               saved["update_value"])]
        except Exception:               # not all there yet: empty or partly written (EOFError, BadZipFile, ...)
            continue
        return t, path, record, medians, updates
    return None


def latest_step():
    """The newest step's figure (viz.step, as r.show() draws it), from its record and .npz; None if there is none."""
    from . import viz

    newest = _newest_step()
    if newest is None:
        return None
    t, path, record, medians, updates = newest
    fig = viz.step(record, medians, updates)
    fig.suptitle(f"{path.name}, {t:%H:%M:%S}: {'valid' if record.get('valid') else 'invalid'}", fontsize=9)
    return fig


# --- the sextupole block's views (12-17) ------------------------------------------------------------------------

def _scan_files(since: datetime.datetime) -> list[tuple[datetime.datetime, Path]]:
    """The slice-scan records saved at or after `since` (<shift>/slice/scan_<YYYYMMDD>_<HHMMSS>.json), oldest first."""
    out = [(datetime.datetime.strptime(f.stem.removeprefix("scan_"), "%Y%m%d_%H%M%S"), f)
           for f in session.DATA.glob("*/slice/scan_*.json")]
    return sorted(t for t in out if t[0] >= since)


def _scan(path: Path) -> dict | None:
    """A slice scan's record without its per-shot arrays (cached), or None if it is still being written."""
    if path not in _scans:
        try:
            record = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            return None
        _scans[path] = {k: record.get(k) for k in ("features", "objective", "slow", "hold", "status")}
    return _scans[path]


def _newest_scan():
    """The newest accepted slice scan (a held one has no features): (time, path, record, shots, objective), its shots
    and objective recomputed from the record by the scan's own analysis (slicebpm), or None."""
    from . import slicebpm

    for t, path in reversed(_scan_files(_since("all"))[-5:]):
        if path not in _newest_shots:
            try:
                record = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):     # being written just now
                continue
            if not record.get("features") or "per_shot" not in record:
                continue
            columns = {c: np.asarray(record["per_shot"][c], float) for c in slicebpm.COLUMNS}
            shots = slicebpm.analyze(columns, record["jaw_log"], record["slow"][pvs.Q0D],
                                     record["settings"]["z_target"])
            _newest_shots.clear()
            _newest_shots[path] = (t, path, record, shots, slicebpm.objective(shots))
        return _newest_shots[path]
    return None


def latest_scan():
    """The newest slice scan's figure, as sextupoles.slice_measure saved it next to the record, under the scan's
    status line; None if there is none. A scan whose record or figure isn't all there yet is passed over for the one
    before it."""
    import matplotlib.pyplot as plt

    for t, path in reversed(_scan_files(_since("all"))[-3:]):
        record = _scan(path)
        try:
            image = plt.imread(path.with_suffix(".png"))
        except Exception:               # no figure (a held scan), or one partly written
            image = None
        if record is None or image is None:
            continue
        fig, ax = plt.subplots(figsize=(11, 11 * image.shape[0] / image.shape[1]))
        ax.imshow(image)
        ax.axis("off")
        fig.suptitle(record.get("status") or f"{path.name}, {t:%H:%M:%S}", fontsize=9)
        fig.tight_layout()
        return fig
    return None


def scan_history(since=None, axes=None):
    """The slice scans of the last WINDOW_HOURS against time (one point per scan): the witness's and the drive's slopes
    (mm, mrad) and the drive - witness offsets (um, urad), with the fixed tolerances dotted; J; and the settings each
    scan read before its sweep, as changes from the first scan shown: the mover setpoints (mm) and the sextupole
    strength setpoints (kG). A held scan (no features) is a grey line. Returns the figure, None if there is no scan.
    With `axes` (five: the slopes, the offsets, J, the movers), draws on those (sextupole_page), the strengths dashed on
    the movers' panel, and only if they moved."""
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    from . import sextupoles

    scans = [(t, r) for t, f in _scan_files(_since(since)) if (r := _scan(f)) is not None]
    if not scans:
        return None
    good = [(t, r) for t, r in scans if r.get("features")]
    planes = sextupoles.PLANES
    groups = (("witness slopes (mm, mrad)", [f"wit_a1_{u}" for u in planes], sextupoles.TOLERANCE["a1_x"]),
              ("drive slopes (mm, mrad)", [f"dri_a1_{u}" for u in planes], sextupoles.TOLERANCE["a1_x"]),
              ("drive - witness (um, urad)", [f"off_{u}" for u in planes], sextupoles.TOLERANCE["off_x"]))
    alone = axes is None
    if alone:
        fig, axes = plt.subplots(6, 1, figsize=(9, 13), sharex=True)
    else:
        fig = axes[0].figure
    for ax, (label, keys, tol) in zip(axes, groups):
        for k, u in zip(keys, planes):
            ax.plot([t for t, _ in good], [r["features"][k] for _, r in good], marker="o", ms=3, lw=1.2,
                    label=u.replace("p", "'"))
        for y in (-tol, 0, tol):
            ax.axhline(y, color="0.6", lw=0.8, ls=":" if y else "-")
        ax.set_ylabel(label)
    axes[0].legend(fontsize=8, ncol=4, loc="upper right")
    axes[3].semilogy([t for t, _ in good], [r["objective"]["J"] for _, r in good], "k", marker="o", ms=3, lw=1.2)
    axes[3].set_ylabel("J (um urad)")
    first = next((r["slow"] for _, r in scans if r.get("slow")), {})      # the first scan that read them: one the
    movers = {a: pv[0] for a, pv in pvs.MOVER_AXES.items()}                # precheck refused saved none (12-16)
    strengths = {m: pv[0] for m, pv in pvs.STRENGTHS.items()}
    panels = [(axes[4], "mover setpoint change (mm)", movers, "-", None, "upper left")]
    if alone:
        panels.append((axes[5], "strength change (kG)", strengths, "-", None, "upper left"))
    elif any(r["slow"].get(pv) != first.get(pv) for _, r in scans if r.get("slow") for pv in strengths.values()):
        panels.append((axes[4].twinx(), "strength change (kG), dashed", strengths, "--", ("k", "0.45", "C8", "C9"),
                       "lower right"))
    for ax, label, names, style, colours, corner in panels:
        for i, (name, pv) in enumerate(names.items()):
            points = [(t, r["slow"][pv] - first[pv]) for t, r in scans
                      if first.get(pv) is not None and (r.get("slow") or {}).get(pv) is not None]   # None: no answer
            ax.plot([t for t, _ in points], [d for _, d in points], marker="o", ms=3, lw=1.2, ls=style,
                    color=colours[i] if colours else None, label=name)
        ax.axhline(0, color="0.6", lw=0.8)
        ax.set_ylabel(label)
        ax.legend(fontsize=7 if alone else 6, ncol=4, loc=corner)
    for ax in axes:
        for t, r in scans:
            if not r.get("features"):
                ax.axvline(t, color="0.75", lw=1.0)
    for ax in axes[-1:] if alone else axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    axes[0].set_title(f"{len(scans)} slice scans, {scans[0][0]:%m-%d %H:%M} to {scans[-1][0]:%H:%M}; "
                      f"{len(scans) - len(good)} held", fontsize=9)
    if alone:
        fig.tight_layout()
    return fig


def _trial_files(since: datetime.datetime) -> list[tuple[datetime.datetime, Path]]:
    """The sextupole return trials saved at or after `since` (<shift>/slice/return_trial_<YYYYMMDD>_<HHMMSS>.json),
    oldest first."""
    out = [(datetime.datetime.strptime(f.stem.removeprefix("return_trial_"), "%Y%m%d_%H%M%S"), f)
           for f in session.DATA.glob("*/slice/return_trial_*.json")]
    return sorted(t for t in out if t[0] >= since)


def return_table(since=None, path: Path | None = None, show: bool = True, latest: bool = False) -> list[dict]:
    """One row per sextupole return trial (sextupoles.return_test; the last WINDOW_HOURS' by default; Ryan 12-16). A
    trial that stopped early saves nothing, so isn't here. Each row: its block and detune, the method, the scans its
    correction took, whether it ended within tolerance, why it stopped, its last scan's and its best point's miss (the
    weighted squared distance from the reference that the correction minimises), the last scan's J and the policy that
    ran. Printed with each method's totals (unless not `show`; with `latest`, only the newest block's rows above the
    totals, as live() shows it); written as CSV to `path` if given. Returns the rows."""
    rows = []
    for t, f in _trial_files(_since(since)):
        try:
            r = json.loads(f.read_text())
        except (OSError, json.JSONDecodeError):            # being written just now
            continue
        rows.append({"time": f"{t:%m-%d %H:%M}", "block": r["block"] + 1,
                     "detune": ", ".join(f"{a} {d:+.2f}" for a, d in r["detune"].items()), "method": r["method"],
                     "scans": r["scans"], "within": bool(r["within"]), "final_miss": r["final_miss"],
                     "best_miss": r["best_miss"], "final_J": r["final_J"], "policy": r.get("policy") or "",
                     "stop": r["stop"]})
    if path is not None:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["time"])
            w.writeheader()
            w.writerows(rows)
    if not show:
        return rows
    print(f"{'time':11} {'blk':>3} {'detune (mm)':28} {'method':10} {'scans':>5} {'within':>6} {'last miss':>9} "
          f"{'best miss':>9} {'J':>7}  stop")
    shown = [r for r in rows if (r["block"], r["detune"]) == (rows[-1]["block"], rows[-1]["detune"])] \
        if latest and rows else rows
    for i, r in enumerate(shown):
        if i and (r["block"], r["detune"]) != (shown[i - 1]["block"], shown[i - 1]["detune"]):
            print()                                         # a new block
        print(f"{r['time']:11} {r['block']:3d} {r['detune'][:28]:28} {r['method'][:10]:10} {r['scans']:5d} "
              f"{'yes' if r['within'] else 'no':>6} {r['final_miss']:9.0f} {r['best_miss']:9.0f} {r['final_J']:7.0f}  "
              f"{r['stop']}" + (f" ({r['policy']})" if r["policy"] else ""))
    for method in dict.fromkeys(r["method"] for r in rows):
        mine = [r for r in rows if r["method"] == method]
        print(f"{method}: within {sum(r['within'] for r in mine)} of {len(mine)}, median scans "
              f"{np.median([r['scans'] for r in mine]):.1f}, median last miss "
              f"{np.median([r['final_miss'] for r in mine]):.0f}")
    return rows


# --- live()'s pages: one figure per view, one screen (Ryan 12-16) ------------------------------------------------

def lps_page():
    """live()'s LPS view in one figure (PAGE): on top, the newest step's +V and -V median frames and each frame's
    x_d - x_w (viz.step's top two rows: the toggler's switching and the tags); below, the newest slew block (spacing
    and length against their goals, net L1 and L2 moves), or the return trials' convergence if the newest trial isn't
    a slew. The step's other rows, the TCAV readbacks and the goal cost: latest_step(), convergence()."""
    import matplotlib.pyplot as plt

    from . import viz

    fig = plt.figure(figsize=PAGE)
    grid = fig.add_gridspec(2, 4, height_ratios=[1.15, 1])
    top = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[0, 2:])]
    bottom = [fig.add_subplot(grid[1, i]) for i in range(4)]
    newest = _newest_step()
    if newest is None:
        top[0].set_title("no step yet", fontsize=9)
    else:
        t, path, record, medians, _ = newest
        viz.step_images(top[:2], record, medians, compact=True)
        viz.step_offsets(top[2], record)
        r = record.get("reading") or {}
        reading = (f"spacing {r['spacing_um']:.0f} um, drive sigma_z {r['drive_sigma_z_um']:.1f} um" if r else
                   "no reading")
        fig.suptitle(f"step {t:%H:%M:%S}: {'valid' if record.get('valid') else 'invalid'}, {reading}", fontsize=10)
    found = trials()
    if found and found[-1]["kind"] == "slew":
        slews(found, axes=bottom)
    else:
        convergence(show=("spacing", "sigma_z", "moves"), axes=bottom)
    fig.tight_layout()
    return fig


def sextupole_page():
    """live()'s sextupole view in one figure (PAGE): on top, the newest accepted scan's x' and y' and slice charge
    against energy (as its own figure draws them) and J over the scans; below, the witness's and the drive's slopes,
    the drive - witness offsets and the movers' changes, the strengths' dashed on the same panel if they moved
    (scan_history over the last WINDOW_HOURS). The scan's whole figure: latest_scan()."""
    import matplotlib.pyplot as plt

    from . import viz

    fig = plt.figure(figsize=PAGE)
    grid = fig.add_gridspec(2, 4)
    top = [fig.add_subplot(grid[0, i]) for i in range(4)]
    bottom = [fig.add_subplot(grid[1, i]) for i in range(4)]
    newest = _newest_scan()
    if newest is None:
        top[0].set_title("no accepted slice scan yet", fontsize=9)
    else:
        t, path, record, shots, objective = newest
        viz.scan_panels(top[:3], shots, objective, [("energy", "xp", "x' (urad)"), ("energy", "yp", "y' (urad)"),
                                                     ("energy", "charge", "slice charge (nC)")])
        fig.suptitle(record.get("status") or f"{path.name}, {t:%H:%M:%S}", fontsize=9)
    if scan_history(axes=[bottom[0], bottom[1], bottom[2], top[3], bottom[3]]) is None:
        bottom[0].set_title("no slice scan yet", fontsize=9)
    fig.tight_layout()
    return fig


# --- status and the live view -----------------------------------------------------------------------------------

def status() -> str:
    """One line: who has the write lock and since when, our net move against the budget (from its ledger), the trial
    running and how far it is, holds in a row, and how long ago the last step was saved."""
    parts = []
    lock = session.DATA / "armed.lock"
    try:
        held = json.loads(lock.read_text()) if lock.exists() else None
    except (OSError, json.JSONDecodeError):            # being written or removed just now
        held = None
    if held:
        parts.append(f"armed by {held['name']} since {held['time'][11:16]}")
        ledger = session.local(held["ledger"])
        if ledger.exists():
            lines = _jsonl(ledger)
            write = lines[0].get("write", {}) if lines else {}
            done = [e for e in lines[1:] if e.get("state") == "done"]
            net = {k: sum(e["delta"] for e in done if e.get("kind") == k) for k in write if k in ("L1", "L2")}
            for k in write:                     # sextupoles (12-17): the largest net change of any axis or magnet
                if k not in net:
                    per = {}
                    for e in done:
                        if e.get("kind") == k:
                            for axis, d in e["delta"].items():
                                per[axis] = per.get(axis, 0.0) + d
                    net[k] = max(per.values(), key=abs, default=0.0)
            parts.append("net " + ", ".join(f"{k} {net[k]:+.2f}/{write[k]['budget']:g}" for k in write))
    else:
        parts.append("not armed")
    running = trials(kinds=None)
    running = running[-1] if running and running[-1]["running"] else None
    if running:
        n = len(running["proposals"])
        trailing = 0
        for h in reversed(running["holds"]):
            if running["proposals"] and h["t"] < running["proposals"][-1]["t"]:
                break
            trailing += 1
        if running.get("planned"):
            progress = f"proposal {n} of {running['planned']}"
        else:
            elapsed = (datetime.datetime.now() - running["start"]).total_seconds() / 60 if running["start"] else 0
            progress = f"{elapsed:.0f} of {running['minutes'] or '?'} min, {n} proposals"
        parts.append(f"running: {running['kind']} {running['controller']} on {running['goal']}, {progress}, "
                     f"{trailing} holds in a row")
    else:
        parts.append("no trial running")
    files = _step_files(_since("all"))
    if files:
        ago = time.time() - files[-1][1].stat().st_mtime
        last = _step(str(files[-1][1]))
        state = "being saved" if last is None else "valid" if last.get("valid") else "invalid"
        parts.append(f"last step {ago:.0f} s ago ({state})")
    line = " | ".join(parts)
    print(line)
    return line


def save_finished(since=None) -> list[Path]:
    """Saves each finished trial's figures (its convergence; a hold's or watch's series), each finished block's
    comparison and the tables (trials.csv, slews.csv; returns.csv, the sextupole return trials) in the plots/ folder of
    the trial's shift, unless saved already. Returns the files written."""
    import matplotlib.pyplot as plt

    written = []
    trial_list = trials(since)
    for t in trial_list:
        if t["running"] or not t["proposals"]:
            continue
        folder = _plots(t["episode_log"])
        stem = f"{t['time']:%Y%m%d_%H%M%S}_{t['kind']}_{t['controller'].replace(':', '_')}"
        for name, draw in ((f"{stem}.png", lambda: slews([t]) if t["kind"] == "slew" else convergence([t])),
                           *(((f"{stem}_series.png", lambda: hold_series(t)),)
                             if t["kind"] not in ("return", "slew") else ())):
            if not (folder / name).exists():
                fig = draw()
                fig.savefig(folder / name, dpi=110)
                plt.close(fig)
                written.append(folder / name)
    for group in _blocks(trial_list).values():
        trial = next(iter(group.values()))
        if not trial.get("block") or not trial.get("order") or len(group) < len(trial["order"]):
            continue                    # a block still running, or one from before blocks had ids
        name = _plots(trial["episode_log"]) / f"block_{trial['block'].replace(':', '')}.png"
        if not name.exists():
            fig = blocks(list(group.values()))
            fig.savefig(name, dpi=110)
            plt.close(fig)
            written.append(name)
    slew_blocks = {}
    for t in trial_list:
        if t["kind"] == "slew" and t.get("block"):
            slew_blocks.setdefault(t["block"], []).append(t)
    for block, group in slew_blocks.items():
        if any(t["running"] for t in group) or len(group) < len(group[0].get("order") or []):
            continue                    # a block still running
        name = _plots(group[0]["episode_log"]) / f"slew_block_{block.replace(':', '')}.png"
        if not name.exists():
            fig = slews(group)
            fig.savefig(name, dpi=110)
            plt.close(fig)
            written.append(name)
    if trial_list:
        folder = _plots(trial_list[-1]["episode_log"])
        table(trial_list, path=folder / "trials.csv", show=False)
        if slew_blocks:
            slew_table(trial_list, path=folder / "slews.csv", show=False)
    returns = _trial_files(_since(since))
    if returns:                         # the sextupole return trials, in the newest one's shift
        folder = returns[-1][1].parent.parent / "plots"
        folder.mkdir(exist_ok=True)
        return_table(since, path=folder / "returns.csv", show=False)
    return written


def _plots(episode_log: str) -> Path:
    """The plots folder of an episode log's shift (<shift>/plots/), or of its day folder before 12-06
    (<day>_V2/plots/)."""
    log = Path(episode_log)
    folder = (log.parent.parent if log.parent.name == "logs" else log.parent) / "plots"
    folder.mkdir(exist_ok=True)
    return folder


def _views(view: str | None) -> tuple:
    """live()'s views: the LPS page, or the sextupole page and the return trials (the newest block's rows and each
    method's totals, once there is one); with no `view`, whichever of a step and a slice scan was saved last."""
    if view is None:
        steps, scans = _step_files(_since("all")), _scan_files(_since("all"))
        view = "sextupoles" if scans and (not steps or scans[-1][0] > steps[-1][0]) else "lps"
    if view == "sextupoles":
        return (("the sextupole page", sextupole_page),
                ("the return trials", lambda: _trial_files(_since(None)) and return_table(latest=True)))
    return (("the LPS page", lps_page),)


def live(every_s: float = 30, save: bool = True, iterations: int | None = None, view: str | None = None) -> None:
    """Redraws every `every_s` until the kernel is interrupted (or for `iterations`), one screen (Ryan 12-16): the
    status line and the LPS page (lps_page); during the sextupole block, the sextupole page (sextupole_page) and the
    return trials' newest block and totals instead (the choice follows whichever was saved last, a step or a slice
    scan; `view` "lps" or "sextupoles" fixes it). With `save`, the finished trials' figures and the tables
    (save_finished)."""
    import matplotlib.pyplot as plt
    from IPython.display import clear_output, display

    n = 0
    try:
        while iterations is None or n < iterations:
            n += 1
            clear_output(wait=True)
            for name, draw in (("status", status), *_views(view),
                               *((("saving", save_finished),) if save else ())):
                try:                    # a file caught mid-write, say: note it and go on; the next refresh retries
                    out = draw()
                except Exception as err:
                    print(f"{name}: {type(err).__name__}: {err} (retried at the next refresh)")
                    continue
                if hasattr(out, "savefig"):
                    display(out)
                    plt.close(out)
            if iterations is None or n < iterations:
                time.sleep(every_s)
    except KeyboardInterrupt:
        print("monitor stopped")
