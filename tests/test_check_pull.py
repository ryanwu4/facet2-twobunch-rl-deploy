"""tools/check_pull.py on a copied-back shift folder: lists the files its records name that aren't here."""
import importlib.util
import json

from conftest import REPO

spec = importlib.util.spec_from_file_location("check_pull", REPO / "tools" / "check_pull.py")
check_pull = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_pull)


def test_missing_files(tmp_path, monkeypatch, capsys):
    """A step whose background wasn't pulled, a step record without its .npz, and an episode log naming one step that
    is here and one that isn't (in another shift); a line cut off mid-write is skipped. Exit 1, each listed once
    (5 names: the shared background, the two readings, the two .npz)."""
    shift = tmp_path / "2027-01-10_mbrl"
    for kind in ("steps", "logs", "backgrounds"):
        (shift / kind).mkdir(parents=True)
    step = {"valid": True, "background": "2027-01-10_mbrl/backgrounds/background_20270110_180000.npz"}
    for name in ("step_20270110_181500", "step_20270110_181530"):
        (shift / "steps" / f"{name}.json").write_text(json.dumps(step))
    (shift / "steps" / "step_20270110_181500.npz").write_bytes(b"")
    (shift / "logs" / "episode_20270110_181400_000.jsonl").write_text(
        json.dumps({"reading": "2027-01-10_mbrl/steps/step_20270110_181500.json"}) + "\n"
        + json.dumps({"reading": "2027-01-09_mbrl/steps/step_20270109_230000.json"}) + "\n" + '{"reading": "2027-')
    n, gone = check_pull.missing(shift)
    assert n == 5 and [line.split()[0] for line in gone] == [
        "2027-01-09_mbrl/steps/step_20270109_230000.json", "2027-01-10_mbrl/backgrounds/background_20270110_180000.npz",
        "2027-01-10_mbrl/steps/step_20270110_181530.npz"]
    monkeypatch.setattr("sys.argv", ["check_pull.py", str(shift)])
    assert check_pull.main() == 1 and "5 files named, 3 missing here" in capsys.readouterr().out
    (shift / "steps" / "step_20270110_181530.npz").write_bytes(b"")
    (shift / "backgrounds" / "background_20270110_180000.npz").write_bytes(b"")
    (tmp_path / "2027-01-09_mbrl" / "steps").mkdir(parents=True)
    (tmp_path / "2027-01-09_mbrl" / "steps" / "step_20270109_230000.json").write_text("{}")
    assert check_pull.missing(shift)[1] == [] and check_pull.main() == 0
