"""check_env() reports the session's environment without touching Channel Access; records save as JSON."""
import json
import re
import subprocess
import sys

import pytest

from twobunch_deploy import session


def test_check_env():
    env = session.check_env()
    assert env["import_errors"] == {}
    assert set(env["packages"]) == {"numpy", "scipy", "matplotlib", "pyepics"}
    assert set(env["epics_env"]) == set(session.EPICS_VARS)
    assert re.fullmatch(r"[0-9a-f]{64}", env["code_sha256"])
    assert re.fullmatch(r"[0-9a-f]{40}|unknown", env["git_commit"])
    json.dumps(env)                                 # the record must be JSON-serialisable


def test_check_env_loads_no_channel_access():
    """In a fresh interpreter, so a test that uses Channel Access can't hide a CA call here."""
    code = "import epics; from twobunch_deploy import session; session.check_env(); print(epics.ca.libca is None)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         cwd=session.REPO)
    assert out.stdout.strip() == "True"


def test_records_directory(tmp_path):
    """DATA is TWOBUNCH_DATA when set (srv01's shared area), else the repo's data/; check_env records it. In fresh
    interpreters, since DATA is read once at import."""
    code = "from twobunch_deploy import session; print(session.DATA); print(session.check_env()['data'])"
    env = {k: v for k, v in __import__("os").environ.items() if k != "TWOBUNCH_DATA"}
    unset = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                           cwd=session.REPO, env=env)
    assert unset.stdout.split() == [str(session.REPO / "data")] * 2
    set_ = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                          cwd=session.REPO, env={**env, "TWOBUNCH_DATA": str(tmp_path)})
    assert set_.stdout.split() == [str(tmp_path)] * 2


def test_shift_folder(tmp_path):
    """TWOBUNCH_SHIFT names the shift's folder, read once at import like TWOBUNCH_DATA; unset, the folder is the date
    the kernel started."""
    code = "from twobunch_deploy import session; print(session.SHIFT); print(session.check_env()['shift'])"
    env = {k: v for k, v in __import__("os").environ.items() if k != "TWOBUNCH_SHIFT"}
    unset = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                           cwd=session.REPO, env=env)
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", unset.stdout.split()[0]) and len(set(unset.stdout.split())) == 1
    set_ = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                          cwd=session.REPO, env={**env, "TWOBUNCH_SHIFT": "2027-01-10_mbrl"})
    assert set_.stdout.split() == ["2027-01-10_mbrl"] * 2


def test_save_record(tmp_path, monkeypatch):
    """A record goes to <shift>/<kind>/<name>_<YYYYMMDD>_<HHMMSS>.json; set_shift() moves the next ones."""
    monkeypatch.setattr(session, "DATA", tmp_path)
    monkeypatch.setattr(session, "SHIFT", "2027-01-10_mbrl")
    path = session.save_record("tests", "check_env", {"a": 1})
    assert path.parent == tmp_path / "2027-01-10_mbrl" / "tests"
    assert re.fullmatch(r"check_env_\d{8}_\d{6}\.json", path.name)
    assert json.loads(path.read_text()) == {"a": 1}
    session.set_shift("2027-01-11_mbrl")
    assert session.save_record("steps", "step", {}).parent == tmp_path / "2027-01-11_mbrl" / "steps"
    for bad in ("", ".", "..", "2027/01", "/abs"):                 # not one folder in DATA: refused
        with pytest.raises(ValueError, match="one folder name"):
            session.set_shift(bad)
    assert session.SHIFT == "2027-01-11_mbrl"


def test_relative_and_local_paths(tmp_path, monkeypatch):
    """Records name files relative to DATA; local() finds them, and finds an absolute path recorded on the host before
    12-06 under the same day folder here when it isn't there."""
    monkeypatch.setattr(session, "DATA", tmp_path)
    path = tmp_path / "2027-01-10_mbrl" / "steps" / "step_20270110_101500.json"
    assert session.relative(path) == "2027-01-10_mbrl/steps/step_20270110_101500.json"
    assert session.local(session.relative(path)) == path
    assert session.relative("/elsewhere/background.npz") == "/elsewhere/background.npz"     # outside DATA: absolute
    host = "/u1/facet/physics/data/twobunch_rl/2026-12-03_S5/step_101500.json"
    assert session.local(host) == tmp_path / "2026-12-03_S5" / "step_101500.json"
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    assert session.local(str(path)) == path                                      # an absolute path that exists
