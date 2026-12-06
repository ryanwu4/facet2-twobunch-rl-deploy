"""Camera frames and pulse IDs. The soft IOC and the DAQ frames are in conftest.py."""
import json

import numpy as np

from conftest import daq, needs_daq
from twobunch_deploy import machine, session


def test_pulse_id_steps():
    # the wrap from TEST_15668 step 8, a frame stamped with the next frame's ID, a frame one pulse early
    assert session.pulse_id_steps([130978, 131014, 10, 46, 118, 118, 154, 189, 226]) == \
        {0: 1, 35: 1, 36: 4, 37: 1, 72: 1}


def test_frames_unsubscribe_on_interrupt(monkeypatch):
    """An interrupt (Ctrl-C) during a capture still drops the camera subscription (12-03: an interrupted capture kept
    it, and every frame after it piled up in its list until the kernel died)."""
    import pytest

    made = []

    class PV:
        def __init__(self, name, auto_monitor=None, callback=None):
            self.disconnected = False
            made.append(self)

        def disconnect(self):
            self.disconnected = True

    def interrupted(seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(machine.epics, "PV", PV)
    monkeypatch.setattr(machine.time, "sleep", interrupted)
    with pytest.raises(KeyboardInterrupt):
        machine.frames(15)
    assert len(made) == 1 and made[0].disconnected


@needs_daq
def test_frames(replay):
    data, frame_ids = daq()
    data = data.reshape(len(data), -1)
    replay()
    got = machine.frames(6)
    # every frame published, in order, each with its own pulse ID (the camera's frame ID)
    assert [f.pulse_id for f in got] == frame_ids
    for f, expected in zip(got, data):
        assert np.array_equal(f.data, expected)
    assert all(f.received >= f.timestamp for f in got)


@needs_daq
def test_capture_test(replay, tmp_path, monkeypatch):
    monkeypatch.setattr(session, "DATA", tmp_path)
    data, frame_ids = daq()
    data = data.reshape(len(data), -1)
    replay()
    summary = session.capture_test(seconds=6, n_saved=10)
    assert summary["frames"] == 30 and summary["capture_fraction"] == 1.0
    assert summary["pulse_id_steps"] == {36: 29}
    assert summary["lengths"] == [894 * 184] and summary["dtype"] == "int16"
    assert (summary["min"], summary["max"]) == (data.min(), data.max())

    [record] = tmp_path.glob("*/tests/capture_test_*.json")
    assert json.loads(record.read_text())["frames"] == 30
    saved = np.load(record.with_suffix(".npz"))
    assert saved["pulse_id"].tolist() == frame_ids
    for pulse_id, frame in zip(saved["saved_pulse_id"], saved["saved_data"]):
        assert np.array_equal(frame, data[frame_ids.index(pulse_id)])
    assert len(saved["saved_data"]) == 10


def test_capture_fraction_at_any_beam_rate(tmp_path, monkeypatch):
    """The capture fraction counts frames against the beam rate's pulse-ID step (the commonest), not 10 Hz's: 5 Hz with
    one frame missed reads 9 of 10 (on 11-05 it read 0.505 at 5 Hz with none lost)."""
    monkeypatch.setattr(session, "DATA", tmp_path)
    ids = [72 * i for i in range(10) if i != 4]
    frames = [machine.Frame(p, 0.2 * i, 0.2 * i, np.zeros(4, "int16")) for i, p in enumerate(ids)]
    monkeypatch.setattr(machine, "frames", lambda seconds: frames)
    summary = session.capture_test(seconds=2, n_saved=2)
    assert summary["pulse_ids_per_frame"] == 72 and summary["capture_fraction"] == 0.9
