"""slicescan.py against a soft IOC (slice_ioc.py) that replays a recorded 12-04 scan ten times faster: a scan end to end,
each fault's retries and hold, Ctrl-C, and the HDF5 file read back by Yiheng Ye's load_scan. They need the 12-04 scans
next to this repo (conftest.py), and his code for the HDF5 test.

Each scan runs in a child process on the soft IOC's port: pyepics reads the Channel Access addresses once per process,
and in a full test run this process's are those of conftest.replay's soft IOC.
"""
import json
import os
import signal
import socket
import subprocess
import sys

import h5py
import numpy as np
import pytest

from conftest import REPO, SLICE_SCANS, needs_scans, needs_slice_code
from test_slicebpm import his
from twobunch_deploy import monitor, pvs, session, slicebpm, slicescan

RECORDED = SLICE_SCANS / "pySliceBPM_00024_cont_2026-12-04-204009.h5"     # gap 0.30, passes every check
SPEEDUP = 10
# A scan in a child process, with records under TWOBUNCH_DATA; it draws the scan, then prints what it gave, whether the
# jaws then reach park within 10 s, and the event definitions' names.
CHILD = """
import json, time
from twobunch_deploy import machine, pvs, slicescan
out = {}
try:
    scan = slicescan.scan()
    scan.show()
    out["path"] = scan.path
except slicescan.ScanHold as e:
    out["hold"] = str(e)
except KeyboardInterrupt:
    out["interrupted"] = True
end = time.time() + 10
while not slicescan.parked() and time.time() < end:
    time.sleep(0.2)
out["parked"] = slicescan.parked()
out["names"] = [machine.get(pvs.EDEF[n]["NAME"], as_string=True) for n in pvs.EDEF_SLOTS]
print(json.dumps(out))
"""


class IOC:
    """The soft IOC's process and the Channel Access settings that reach it."""
    def __init__(self, process, env):
        self.process, self.env = process, env

    def wait_for(self, text):
        while not (line := self.process.stdout.readline()).startswith(text):
            assert line, "the soft IOC stopped"

    def mode(self, name):
        self.process.stdin.write(name + "\n")
        self.process.stdin.flush()
        self.wait_for("ready")

    def child(self, data, code=CHILD):
        """Start `code` in a child process on the soft IOC, with records under `data`, shift "test"."""
        return subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, env={**os.environ, **self.env, "PYTHONPATH": str(REPO), "MPLBACKEND": "Agg",
                                                "TWOBUNCH_DATA": str(data), "TWOBUNCH_SHIFT": "test"})

    def scan(self, data) -> dict:
        out, err = self.child(data).communicate(timeout=180)
        assert out, err
        return {**json.loads(out.splitlines()[-1]), "printed": out}


@pytest.fixture(scope="module")
def ioc():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        port = str(s.getsockname()[1])
    env = {"EPICS_CA_ADDR_LIST": "127.0.0.1", "EPICS_CA_AUTO_ADDR_LIST": "NO", "EPICS_CA_SERVER_PORT": port,
           "EPICS_CAS_INTF_ADDR_LIST": "127.0.0.1", "EPICS_CAS_SERVER_PORT": port,
           "EPICS_CAS_BEACON_ADDR_LIST": "127.0.0.1", "EPICS_CAS_AUTO_BEACON_ADDR_LIST": "NO"}
    process = subprocess.Popen([sys.executable, REPO / "tests/slice_ioc.py", RECORDED, str(SPEEDUP)],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                               env={**os.environ, **env, "PYTHONPATH": str(REPO)})
    try:
        ioc = IOC(process, env)
        ioc.mode("ok")
        yield ioc
    finally:
        process.kill()
        process.wait()


def recorded():
    """The recorded scan's shots, as our analysis reads them."""
    with h5py.File(RECORDED) as f:
        columns = {name: f["raw/bpm"][name][()] for name in f["raw/bpm"]}
        q0d = float(f["machine_state"].attrs["Q0D_BACT_kG"])
        return slicebpm.analyze(columns, f["raw/jaw_log"][()].tolist(), q0d, "IPWS1")


def record(data, path) -> dict:
    return json.loads((data / path).read_text())


def free_but_other(names):
    """Every event definition free but the other user's (1): ours released, theirs left alone."""
    return names == ["BSA_other"] + [""] * (len(pvs.EDEF_SLOTS) - 1)


@needs_scans
def test_scan(ioc, tmp_path, monkeypatch):
    """A scan on the replay: accepted at once, its record complete, its features and J those of the recorded scan, the
    jaws sent to park and the event definition released, and one a dead kernel left named ours (5) released too."""
    ioc.mode("ok")
    leftover = 'from twobunch_deploy import pvs, slicescan; slicescan.put_edef(pvs.EDEF[5]["NAME"], slicescan.EDEF_NAME)'
    assert ioc.child(tmp_path, leftover).wait(timeout=30) == 0
    out = ioc.scan(tmp_path)
    assert "path" in out, out["printed"]
    r = record(tmp_path, out["path"])
    assert out["parked"] and free_but_other(out["names"])
    assert r["hold"] is None and r["retries"] == 0 and r["edef"] == 2 and len(r["attempts"]) == 1
    assert all(ok for ok, _ in r["attempts"][0]["checks"].values())
    assert set(r) >= {"start", "end", "settings", "precheck", "slow", "features", "objective", "transmission",
                      "status", "h5", "per_shot", "jaw_log", "sweep", "end_readbacks", "code_sha256"}
    assert r["settings"] == slicescan.SETTINGS and r["code_sha256"] == session.code_sha256()
    assert r["slow"]["BPMS:LI20:2147:TMIT57"] is None and r["slow"][next(iter(pvs.MOVERS))] == 0.0
    snapshot = [*pvs.SLOW, *pvs.L1, *pvs.L2, *pvs.BLEN, *pvs.DRIFT, *pvs.BEAM, *pvs.MOVER_ROLL.values(),
                *pvs.MOVER_OK.values()]                     # Ryan 12-16: the machine's state, read once before the scan
    assert all(r["slow"][name] is not None for name in snapshot)
    assert r["slow"][pvs.BEAM_RATE] == 5.0 and r["slow"][pvs.BC20_FEEDBACK] == 0.0
    expected = recorded()
    per_shot = r["per_shot"]
    assert set(per_shot) == {*slicebpm.COLUMNS, *pvs.SLICE_SHOTS, "jaw_left", "jaw_right", "kept"}
    assert len(per_shot["X_2445"]) == expected["n_total"] and sum(per_shot["kept"]) == expected["kept"].sum()
    assert np.all(np.diff(per_shot["PATT:SYS1:1:PULSEID"]) % 131040 == 72)
    assert [int(p) & 0x1ffff for p in per_shot["PATT:SYS1:1:NSEC"]] == per_shot["PATT:SYS1:1:PULSEID"]
    features = slicebpm.features(expected)
    for name, value in features.items():
        assert r["features"][name] == pytest.approx(value, rel=1e-9, abs=1e-12), name
    assert r["objective"]["J"] == pytest.approx(slicebpm.objective(expected)["J"], rel=1e-9)
    line = r["status"]
    assert line in out["printed"] and f"{sum(per_shot['kept'])}/{expected['n_total']} shots" in line
    assert f"J {r['objective']['J']:.0f} um urad" in line and "retries 0" in line and "transmission" in line
    assert (tmp_path / r["h5"]).exists() and (tmp_path / out["path"]).with_suffix(".png").exists()
    monkeypatch.setattr(session, "DATA", tmp_path)          # the monitor's sextupole page, from this scan's record
    monkeypatch.setattr(monitor, "_newest_shots", {})
    page = monitor.sextupole_page()
    assert page._suptitle.get_text() == r["status"] and len(page.axes[2].collections) >= 3


@needs_scans
@pytest.mark.parametrize("fault, why, sweeps", [
    ("stuck", "jaws: left -2.00 -> -2.00", 3),
    ("nobeam", "shots: 0 kept", 3),
    ("stale", "not scanned: beam rate: 0.0 Hz", 1),
    ("rate", "not scanned: beam rate: 1.0 Hz", 0),
    ("tcav", "not scanned: TCAV off: 20.00 MV", 0)])
def test_fault_holds(ioc, tmp_path, fault, why, sweeps):
    """Each fault: a sweep that fails its checks is taken again up to twice, then held; a precheck that fails holds at
    once, before or between sweeps. Every hold saves its record, with the jaws sent to park and the event definition
    released."""
    if fault == "stale":
        ioc.mode("ok")
        ioc.scan(tmp_path)                                  # a sweep's shots in the buffers
    ioc.mode(fault)
    out = ioc.scan(tmp_path)
    ioc.mode("ok")
    assert why in out["hold"], out["hold"]
    assert out["parked"] and free_but_other(out["names"])
    saved = sorted((tmp_path / "test/slice").glob("scan_*.json"))[-1]
    r = json.loads(saved.read_text())
    assert r["hold"] == out["hold"] and len(r["attempts"]) == sweeps and r["status"] in out["printed"]
    assert r["parked"]                                      # a hold waits for the jaws
    if fault == "stale":
        assert r["attempts"][0]["why"] == "beam: 0.0 Hz after the sweep"


@needs_scans
def test_interrupt_parks(ioc, tmp_path):
    """Ctrl-C during the sweep: the event definition is released and the jaws sent to park. About 1 Ctrl-C in 10 here
    lands while pyepics disconnects a PV object being deleted (PV.__del__, which drops every exception): the scan then
    runs to its end and raises it there (actuate.sure_interrupt)."""
    ioc.mode("ok")
    child = ioc.child(tmp_path)
    ioc.wait_for("start")
    child.send_signal(signal.SIGINT)
    out, err = child.communicate(timeout=180)
    got = json.loads(out.splitlines()[-1])
    assert got.get("interrupted") and got["parked"] and free_but_other(got["names"]), (got, err)


RESTORE = """
import json
from twobunch_deploy import slicescan
slicescan.set_jaw_speeds(0.25)                  # as ops leave them
slicescan.move_jaws(-3.0, 3.0)
slicescan.wait_for_jaws(-3.0, 3.0)
at, speeds = slicescan.jaw_readbacks(), slicescan.jaw_speeds()
slicescan.park()
parked = slicescan.jaw_speeds()
slicescan.restore_jaws(at, speeds)
slicescan.wait_for_jaws(*at)
print(json.dumps({"at": at, "speeds": speeds, "parked": parked, "after": slicescan.jaw_readbacks(),
                  "speeds_after": slicescan.jaw_speeds()}))
"""


@needs_scans
def test_restore_jaws(ioc, tmp_path):
    """The end of the block: the jaws back where ops had them and at ops' speeds, which park() had changed."""
    out, err = ioc.child(tmp_path, RESTORE).communicate(timeout=180)
    got = json.loads(out.splitlines()[-1])
    assert got["speeds"] == [0.25, 0.25] and got["parked"] == [slicescan.PARK_SPEED] * 2, err
    assert got["speeds_after"] == got["speeds"] and got["after"] == pytest.approx(got["at"], abs=0.1)


@needs_scans
@needs_slice_code
def test_h5_read_by_his_load_scan(ioc, tmp_path):
    """The HDF5 file a scan saves loads with his load_scan, as a continuous scan of his schema 2, and his analysis of it
    gives the shots ours kept."""
    ioc.mode("ok")
    r = record(tmp_path, ioc.scan(tmp_path)["path"])
    y = his([tmp_path / r["h5"]])[str(tmp_path / r["h5"])]
    assert y["metadata"]["scan_type"] == "continuous" and y["metadata"]["schema_version"] == "2"
    assert y["metadata"]["Q0D_source"] == "captured" and y["raw_bpm"] == sorted(pvs.SLICE_BPMS)
    assert y["jaw_log"] == len(r["jaw_log"]) and y["sweep_direction"] == r["sweep"]
    assert set(y["machine_state"]) >= {"Q0D_BACT_kG", "left_jaw_set", "right_jaw_rbv", "bc20_efb", "captured_at"}
    assert sum(k.startswith("sext_mover:") for k in y["machine_state"]) == 8
    kept = np.array(r["per_shot"]["kept"])
    assert len(y["df"]["energy"]) == kept.sum() and y["valid"] == [True, "ok"]
    energy = slicebpm.E0 + slicebpm.E_SLOPE * np.array(r["per_shot"]["X_2445"])[kept]
    assert np.array_equal(y["df"]["energy"], energy)
    assert y["saved_analyzed"]["energy"] == y["df"]["energy"] and y["objective"]["J"] == r["objective"]["J"]


MEASURE = """
import json
from twobunch_deploy import sextupoles, slicescan
m = sextupoles.slice_measure()
print(json.dumps({"keys": sorted(m), "n": len(m["features"]), "J": m["J"], "path": m["path"],
                  "scanned": slicescan.SCANNED, "sdelta": m["sdelta"]}))
"""


@needs_scans
def test_slice_measure(ioc, tmp_path):
    """sextupoles.slice_measure(): one scan, as the tuning functions take it, its figure saved and not drawn."""
    out, err = ioc.child(tmp_path, MEASURE).communicate(timeout=180)
    m = json.loads(out.splitlines()[-1])
    r = record(tmp_path, m["path"])
    assert m["keys"] == ["J", "features", "path", "sdelta"] and m["scanned"]
    assert m["J"] == r["objective"]["J"] and m["n"] == len(r["features"])
    assert m["sdelta"] == {"wit": r["features"]["wit_sdelta"], "dri": r["features"]["dri_sdelta"]}
    assert (tmp_path / m["path"]).with_suffix(".png").exists()
