"""monitor.py, the monitor notebook's views (12-02): trials, scores and figures read back from the records the console's
calls write (advise's episode logs and plan's lines, made here unarmed with stand-in readings); the write lock's status;
the newest step's figure and the session's health from a real step on the soft IOC."""
import datetime
import itertools
import json
import time

import matplotlib
import numpy as np
import pytest

from conftest import daq, needs_daq, pil_crop
from test_advise import clean, fake, feed  # noqa: F401 (clean: autouse)
from twobunch_deploy import advise, monitor, plan, screen, session

matplotlib.use("Agg")
READINGS = {"mbrl": [170.0, 160.0, 152.0], "es": [180.0, 175.0, 170.0], "none": [190.0, 190.0, 190.0]}


@pytest.fixture(autouse=True)
def short(monkeypatch):
    monkeypatch.setattr(plan, "_log_path", None)
    monkeypatch.setattr(monitor, "_steps", {})


def block(monkeypatch):
    """Goal A at 150 um, then a block of three return trials (MBRL, ES, no action; 3 proposals each at READINGS),
    run unarmed and logged by plan._trial as plan.block logs them; then a one-minute watch."""
    feed(monkeypatch, *[fake(150.0) for _ in range(3)], *[fake(s) for c in READINGS for s in READINGS[c]],
         *[fake(155.0) for _ in range(10)])
    for _ in range(3):
        advise.step(None, 1100.0)
    advise.record_goal("A")
    for c in READINGS:
        advise.use_goal("A", c)
        log = str(advise._episode["log"])
        stop = advise.run(None, 1100.0, schedule=[("A", 3)])
        plan._trial("return", "A", c, log, stop, detune={"L1": 0.3, "L2": -0.45}, order=list(READINGS),
                    block="2026-12-03T14:00:00")
        advise.end_episode()
    clock = itertools.count(time.time(), 10.0)           # 10 s a call: a few steps in the watch's minute (from now:
                                                         # date.today() reads this clock too)
    monkeypatch.setattr(advise.time, "time", lambda: next(clock))
    plan.watch(None, 1100.0, "A", "mbrl", minutes=1)


def test_slew_scores_and_figure(monkeypatch, capsys):
    """A slew trial (goal A at 150 um, B at 200 um; two proposals on each): every proposal is scored against the goal
    in force; the segments' means, fractions within 10 um and proposals until within; the figure draws; the trial's
    and the block's figures and slews.csv are saved once. The log's first line names the policy whose goals count."""
    feed(monkeypatch, *[fake(150.0) for _ in range(3)], *[fake(200.0) for _ in range(3)],
         *[fake(s) for s in (160.0, 150.0, 150.0, 195.0)])
    for name in "AB":
        for _ in range(3):
            advise.step(None, 1100.0)
        advise.record_goal(name)
    advise.use_goal("A", "none")
    log = str(advise._episode["log"])
    stop = advise.run(None, 1100.0, schedule=[("A", 2), ("B", 2)])
    plan._trial("slew", "A", "none", log, stop, order=["none"], block="2026-12-17T13:00:00")
    advise.end_episode()
    assert json.loads(session.local(log).read_text().splitlines()[0])["goals_of"] == advise.POLICY
    (t,) = monitor.trials()
    assert (t["kind"], t["policy"], t["length_key"]) == ("slew", advise.POLICY, "drive_sigma_z")
    assert [(q["goal"], q["spacing"]) for q in t["proposals"]] == [("A", pytest.approx(10.0)), ("A", pytest.approx(0.0)),
                                                                    ("B", pytest.approx(50.0)), ("B", pytest.approx(5.0))]
    a, b = monitor.score_slew(t)
    assert (a["goal"], a["first"], a["proposals"], a["settle"]) == ("A", 1, 2, 1) and a["mean_um"] == pytest.approx(5.0)
    assert (b["goal"], b["first"], b["settle"]) == ("B", 3, 2) and b["mean_um"] == pytest.approx(27.5)
    assert b["within_10um"] == pytest.approx(0.5)
    assert len(monitor.slew_table()) == 2 and "settle" in capsys.readouterr().out
    fig = monitor.slews()
    assert len(fig.axes) == 4 and "slew AB" in fig.axes[0].get_title()
    page = monitor.lps_page()                                           # Ryan 12-16: one screen
    assert len(page.axes) == 7 and "slew AB" in page.axes[3].get_title() and page.axes[0].get_title() == "no step yet"
    assert tuple(page.get_size_inches()) == monitor.PAGE
    assert "0 trials" in monitor.convergence().axes[0].get_title()      # the return trials' view leaves slews out
    written = monitor.save_finished()
    assert sorted(f.name for f in written) == sorted([f"{t['time']:%Y%m%d_%H%M%S}_slew_none.png",
                                                      "slew_block_2026-12-17T130000.png"])
    assert monitor.save_finished() == [] and (written[0].parent / "slews.csv").exists()
    feed(monkeypatch, *[fake(s) for s in (160.0, 150.0, 150.0, 195.0)])     # a trial of another policy in the block
    advise.use_goal("A", "none")
    log = str(advise._episode["log"])
    stop = advise.run(None, 1100.0, schedule=[("A", 2), ("B", 2)])
    plan._trial("slew", "A", "mbrl:lpsc_plain_s0", log, stop, order=["none", "mbrl:lpsc_plain_s0"],
                block="2026-12-17T13:00:00")
    advise.end_episode()
    assert [r["controller"] for r in monitor.slew_table()] == ["none"] * 2 + ["mbrl:lpsc_plain_s0"] * 2
    lines = {line.get_label(): line.get_color() for line in monitor.slews().axes[0].get_lines()}
    assert (lines["mbrl:lpsc_plain_s0"], lines["none"], lines["goal"]) == ("C4", "0.45", "k")
    assert [f.name.split("_", 2)[2] for f in monitor.save_finished()] == ["slew_mbrl_lpsc_plain_s0.png"]


def test_scan_views(monkeypatch):
    """The sextupole block's views from slice-scan records: the newest scan's saved figure under its status line (a
    held scan, with no figure, passed over), the history of features and settings, and live() showing them when a
    slice scan is the newest record."""
    import matplotlib.pyplot as plt
    from twobunch_deploy import pvs, sextupoles
    monkeypatch.setattr(monitor, "_scans", {})
    folder = session.folder("slice")
    start = datetime.datetime.now().replace(microsecond=0) - datetime.timedelta(minutes=5)
    for i, held in enumerate((False, False, True)):
        slow = {pv[0]: 0.1 * i for pv in pvs.MOVER_AXES.values()} | {pv[0]: 1000.0 + 150 * i
                                                                      for pv in pvs.STRENGTHS.values()}
        record = {"slow": slow, "status": f"scan {i}", "hold": "beam loss" if held else None,
                  "features": None if held else {f: float(i) for f in sextupoles.FEATURES},
                  "objective": None if held else {"J": 1e4 / (i + 1)}}
        path = folder / f"scan_{start + datetime.timedelta(minutes=i):%Y%m%d_%H%M%S}.json"
        path.write_text(json.dumps(record))
        if not held:
            plt.imsave(path.with_suffix(".png"), np.zeros((20, 30, 3)))
    assert monitor.latest_scan()._suptitle.get_text() == "scan 1"
    fig = monitor.scan_history()
    assert len(fig.axes) == 6 and "3 slice scans" in fig.axes[0].get_title() and "1 held" in fig.axes[0].get_title()
    assert fig.axes[4].lines[0].get_ydata()[-1] == pytest.approx(0.2)           # the movers' change from the first scan
    assert fig.axes[5].lines[0].get_ydata()[-1] == pytest.approx(300.0)
    page = monitor.sextupole_page()                 # no scan here keeps its shots: the history alone; strengths moved
    assert len(page.axes) == 9 and "3 slice scans" in page.axes[4].get_title()
    assert page.axes[0].get_title() == "no accepted slice scan yet" and page.axes[8].get_ylabel().startswith("strength")
    assert [name for name, _ in monitor._views(None)] == ["the sextupole page", "the return trials"]
    assert [name for name, _ in monitor._views("lps")] == ["the LPS page"]
    monitor.live(every_s=0, iterations=1, save=False)


def test_scan_history_after_a_refused_scan(monkeypatch):
    """The block's first scan refused by the precheck (12-16, the flight sim at 10 Hz) saves no slow PVs: the movers'
    and strengths' changes count from the first scan that read them, and a PV that didn't answer leaves a gap."""
    from twobunch_deploy import pvs, sextupoles
    monkeypatch.setattr(monitor, "_scans", {})
    folder = session.folder("slice")
    start = datetime.datetime.now().replace(microsecond=0) - datetime.timedelta(minutes=5)
    records = [{"status": "refused", "hold": "not scanned: beam rate: 10.0 Hz", "precheck": {}}]
    for i in (0, 1, 2):
        slow = {pv[0]: 0.1 * i for pv in pvs.MOVER_AXES.values()} | {pv[0]: 1000.0 for pv in pvs.STRENGTHS.values()}
        if i == 1:
            slow[pvs.MOVER_AXES["S1EL_x"][0]] = None                         # didn't answer in that scan
        records.append({"slow": slow, "status": f"scan {i}", "hold": None,
                        "features": {f: float(i) for f in sextupoles.FEATURES}, "objective": {"J": 1e4}})
    for i, record in enumerate(records):
        (folder / f"scan_{start + datetime.timedelta(minutes=i):%Y%m%d_%H%M%S}.json").write_text(json.dumps(record))
    lines = {line.get_label(): line for line in monitor.scan_history().axes[4].lines}
    assert list(lines["S1EL_y"].get_ydata()) == pytest.approx([0.0, 0.1, 0.2])
    assert list(lines["S1EL_x"].get_ydata()) == pytest.approx([0.0, 0.2])


def test_trials_scores_and_figures(monkeypatch, capsys):
    """The block's trials come back in order with their proposals; each is scored as the deploy simulation scored
    them (mean spacing error over its readings, fraction within 10 um); the figures draw; finished trials' figures,
    the block's comparison and the table are saved once."""
    block(monkeypatch)
    tr = monitor.trials()
    assert [(t["kind"], t["controller"]) for t in tr] == [("return", "mbrl"), ("return", "es"), ("return", "none"),
                                                         ("watch", "mbrl")]
    assert [p["spacing"] for p in tr[0]["proposals"]] == pytest.approx([20.0, 10.0, 2.0])
    scores = [monitor.score(t) for t in tr[:3]]
    assert [s["mean_um"] for s in scores] == pytest.approx([32 / 3, 25.0, 40.0])
    assert [s["within_10um"] for s in scores] == pytest.approx([2 / 3, 0.0, 0.0])
    assert len(monitor.table(tr)) == 4 and "watch" in capsys.readouterr().out
    assert len(monitor.convergence().axes) == 5 and len(monitor.convergence(show=["spacing"]).axes) == 1
    assert len(monitor.convergence(controller="es").axes[0].lines) >= 1
    page = monitor.lps_page()                                           # not a slew: the convergence below
    assert len(page.axes) == 7 and "trials in the last" in page.axes[3].get_title() and page.axes[6].lines
    assert "es - mbrl: median +14.3 um, mbrl better in 1 of 1" in monitor.blocks().axes[0].get_title()
    assert monitor.hold_series(tr[3]).axes
    written = monitor.save_finished()
    assert sorted(p.name for p in written) == sorted(
        [f"{t['time']:%Y%m%d_%H%M%S}_{t['kind']}_{t['controller']}.png" for t in tr] +
        [f"{tr[3]['time']:%Y%m%d_%H%M%S}_watch_mbrl_series.png", "block_2026-12-03T140000.png"])
    assert monitor.save_finished() == [] and (written[0].parent / "trials.csv").exists()
    assert written[0].parent == session.DATA / session.SHIFT / "plots"


def test_trials_from_day_folders(monkeypatch):
    """Records from before 12-06: a plan log in a day folder (<day>_V2/plan_<HHMMSS>.jsonl, in the day before's when
    a kernel ran past midnight) naming its episode logs by absolute path. Its trials are found as the shifts' are. By
    default only the last WINDOW_HOURS' trials are listed, and a logged trial older than that is not taken for a
    running one."""
    block(monkeypatch)
    plan_log = next(session.DATA.glob("*/logs/plan_*.jsonl"))
    yesterday = session.DATA / f"{datetime.date.today() - datetime.timedelta(days=1)}_V2"
    yesterday.mkdir()
    lines = [json.loads(line) for line in plan_log.read_text().splitlines()]
    lines[0]["time"] = (datetime.datetime.now() - datetime.timedelta(hours=monitor.WINDOW_HOURS + 1)).isoformat()
    for line in lines:                          # each episode log moved there too, under its name then
        log = session.local(line["episode_log"])
        old = yesterday / ("episode_" + log.stem.split("_", 2)[2] + ".jsonl")       # episode_<HHMMSS>_<ms>.jsonl
        log.rename(old)
        line["episode_log"] = str(old.resolve())
    (yesterday / "plan_235900.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    plan_log.unlink()
    assert [(t["kind"], t["controller"]) for t in monitor.trials()] == [("return", "es"), ("return", "none"),
                                                                       ("watch", "mbrl")]
    assert len(monitor.trials(since="all")) == 4


def test_step_files_from_shift_and_day_folders(tmp_path, monkeypatch):
    """Step records in time order from their names, across midnight: a day folder's (before 12-06) and a shift's."""
    monkeypatch.setattr(session, "DATA", tmp_path)
    for path in ("2026-12-03_S5/step_235950.json", "2027-01-10_mbrl/steps/step_20270110_235950.json",
                 "2027-01-10_mbrl/steps/step_20270111_000010.json", "2027-01-10_mbrl/steps/step_20270111_000010.npz"):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text("{}")
    assert [(f"{t:%Y-%m-%d %H:%M:%S}", f.name) for t, f in monitor._step_files(datetime.datetime(2026, 12, 3))] == [
        ("2026-12-03 23:59:50", "step_235950.json"), ("2027-01-10 23:59:50", "step_20270110_235950.json"),
        ("2027-01-11 00:00:10", "step_20270111_000010.json")]
    assert len(monitor._step_files(datetime.datetime(2027, 1, 11))) == 1


def test_running_trial_and_status(monkeypatch, tmp_path):
    """The trial running now (a run started, not in a plan log) is the last of trials(), with its planned proposals;
    status() names it and the write lock's holder and net move."""
    feed(monkeypatch, *[fake(150.0) for _ in range(4)])
    for _ in range(3):
        advise.step(None, 1100.0)
    advise.record_goal("A")
    advise.use_goal("A", "es")
    advise._log({"run": "started", "schedule": [["A", 32]], "armed": True, "minutes": None, "retries": 20})
    advise.step(None, 1100.0)
    advise.propose()
    running = monitor.trials()[-1]
    assert running["running"] and running["kind"] == "return" and running["planned"] == 32
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text("\n".join(json.dumps(e) for e in [
        {"write": {"L1": {"step": 0.25, "budget": 1.0}, "L2": {"step": 0.3, "budget": 1.5}}},
        {"write": 1, "kind": "L1", "delta": 0.25, "state": "pending"},
        {"write": 1, "kind": "L1", "delta": 0.25, "state": "done"},
        {"write": 2, "kind": "L2", "delta": -0.3, "state": "done"}]) + "\n")
    (tmp_path / "armed.lock").write_text(json.dumps({"name": "Crew", "time": "2026-12-03T14:02:00",
                                                    "ledger": str(ledger)}))
    line = monitor.status()
    assert "armed by Crew since 14:02" in line and "net L1 +0.25/1, L2 -0.30/1.5" in line
    assert "running: return es on A, proposal 1 of 32, 0 holds in a row" in line
    advise.end_episode()                    # a slew's trial of another policy: named as the plan names it
    feed(monkeypatch, fake(150.0))
    advise.step(None, 1100.0)
    advise.use_goal("A", "none", label="mbrl:lpsc_plain_s0")
    advise._log({"run": "started", "schedule": [["A", 2], ["B", 2]], "armed": True, "minutes": None, "retries": 20})
    assert monitor.trials()[-1]["controller"] == "mbrl:lpsc_plain_s0"
    assert "running: slew mbrl:lpsc_plain_s0 on A" in monitor.status()


def test_return_table(monkeypatch, capsys):
    """Ryan 12-16: the sextupole return trials from their records, one row each, a blank line between blocks, each
    method's totals; live()'s view prints only the newest block above the totals, and nothing without any trial;
    returns.csv in the shift's plots/ by save_finished."""
    view = dict(monitor._views("sextupoles"))["the return trials"]
    assert not view() and capsys.readouterr().out == ""
    folder = session.folder("slice")
    start = datetime.datetime.now().replace(microsecond=0) - datetime.timedelta(minutes=10)
    for i, (block, method, scans, within) in enumerate(((0, "measured", 3, True), (0, "mbrl", 5, False),
                                                        (1, "mbrl", 2, True), (1, "measured", 4, True))):
        trial = {"block": block, "method": method, "policy": "sx_movers_sign_v1" if method == "mbrl" else None,
                 "detune": {"S1EL_y": 0.27, "S2EL_y": -0.28} if block == 0 else {"S1ER_x": 0.39, "S1EL_y": 0.3},
                 "scans": scans, "within": within, "stop": "within tolerance" if within else "10 scans",
                 "final_miss": 100.0 * (i + 1), "best_miss": 90.0 * (i + 1), "final_J": 1000.0 + i}
        path = folder / f"return_trial_{start + datetime.timedelta(minutes=i):%Y%m%d_%H%M%S}.json"
        path.write_text(json.dumps(trial))
    (folder / f"return_trial_{start + datetime.timedelta(minutes=5):%Y%m%d_%H%M%S}.json").write_text("{")  # mid-write
    rows = monitor.return_table()
    out = capsys.readouterr().out
    assert [(r["block"], r["method"], r["scans"], r["within"]) for r in rows] == [
        (1, "measured", 3, True), (1, "mbrl", 5, False), (2, "mbrl", 2, True), (2, "measured", 4, True)]
    assert rows[0]["detune"] == "S1EL_y +0.27, S2EL_y -0.28" and rows[1]["policy"] == "sx_movers_sign_v1"
    assert "\n\n" in out and "(sx_movers_sign_v1)" in out
    assert "measured: within 2 of 2, median scans 3.5, median last miss 250" in out
    assert "mbrl: within 1 of 2, median scans 3.5, median last miss 250" in out
    assert view() == rows                                               # live(): the newest block and the totals
    out = capsys.readouterr().out
    assert "S1ER_x +0.39" in out and "S1EL_y +0.27" not in out and "measured: within 2 of 2" in out
    monitor.save_finished()
    saved = (session.DATA / session.SHIFT / "plots" / "returns.csv").read_text().splitlines()
    assert len(saved) == 5 and saved[0].startswith("time,block,detune,method,scans,within")


def test_live_goes_on_past_a_failed_view(monkeypatch, capsys):
    """A view that fails in live() (a file caught mid-write, say) is noted and the others still draw; the next refresh
    tries it again."""
    def caught_mid_write():
        raise EOFError("No data left in file")
    monkeypatch.setattr(monitor, "_newest_step", caught_mid_write)
    shown = []
    monkeypatch.setattr("IPython.display.display", lambda fig: shown.append(fig))
    monitor.live(every_s=0, iterations=2, save=False)
    out = capsys.readouterr().out
    assert out.count("the LPS page: EOFError: No data left in file (retried at the next refresh)") == 2
    assert not shown and "no trial running" in out


@needs_daq
def test_latest_step_and_health(replay, monkeypatch):
    """A real step on the soft IOC: the newest step's figure is viz.step's, from its record and .npz; health() draws
    the session's panels from the step records."""
    data, _ = daq(0, None)
    background = session.Background(screen.pedestal(np.stack([pil_crop(f) for f in data])), "pedestal", {})
    replay("step")
    session.step(background, 1100.0, seconds=19, drop_s=2.0)
    session._npz_saving.result()                                  # its .npz, written in the background
    fig = monitor.latest_step()
    assert fig is not None and "step_" in fig._suptitle.get_text()
    page = monitor.lps_page()                                           # its median frames and offsets on the page
    assert page._suptitle.get_text().startswith("step ") and page.axes[0].images and page.axes[2].lines
    newest = sorted(session.DATA.glob("*/steps/step_*.json"))[-1]
    saving = newest.with_name(f"step_{datetime.date.today():%Y%m%d}_235959.json")   # a later step being saved: its
                                                                                      # .npz still empty
    saving.write_text(newest.read_text())
    saving.with_suffix(".npz").write_bytes(b"")
    assert newest.name in monitor.latest_step()._suptitle.get_text()
    assert "being saved" not in monitor.status()
    assert len(monitor.health().axes) >= 5
