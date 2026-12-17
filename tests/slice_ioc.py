"""Channel Access server for the slice-scan tests (test_slicescan.py), a stand-in for what a scan sees of the machine:
the BC20 jaws as motor records, the BSA event definitions with history buffers that a recorded 12-04 scan fills, the
beam rate, BC20 energy feedback and TCAV amplitude, and stand-ins for the PVs a scan reads once (each a constant).

    python tests/slice_ioc.py <recorded scan .h5> <speedup>

The jaws move at their speed (VELO) times `speedup`, so a sweep takes 1/speedup of the machine's time. While an event
definition is on (CTRL 1), each recorded shot is added to its history buffers when the left jaw passes the position
the shot was taken at (his analysis's interpolation of the jaw log), so a sweep gives the recorded shots, each once;
CNT counts them, and the event definition turns off at MEASCNT. Turning one on starts its buffers afresh with the next
shot. Event definition 1 is taken by another user. BPM 2147's TMIT57 isn't served (a slow PV that doesn't answer).

Each line on stdin sets a mode, and the IOC prints "ready":
  ok      as on 12-04
  stuck   a write to the left jaw's setpoint is lost while an event definition is on: the sweep command never arrives
          and the jaw stays at the start (12-04 scans 26, 27, 32, ...)
  nobeam  the beam stopped upstream, timing at 5 Hz: shots are counted, BPMs and toroids read no charge
  stale   the beam lost after the precheck: once an event definition turns on, the beam rate reads 0 and nothing is
          counted (CNT 0), its buffers keeping the last sweep's shots
  rate    the beam rate reads 1 Hz
  tcav    the TCAV amplitude reads 20 MV
It prints "start <n>" when event definition n turns on. Addresses and ports come from the environment (127.0.0.1).
"""
import asyncio
import os
import sys
import time
import traceback

import h5py
import numpy as np
from caproto import ChannelDouble, ChannelInteger, ChannelString
from caproto.server import run

from twobunch_deploy import pvs, slicebpm, slicescan

path, speedup = sys.argv[1], float(sys.argv[2])
with h5py.File(path) as f:
    columns = {name: f["raw/bpm"][name][()] for name in f["raw/bpm"]}
    q0d = float(f["machine_state"].attrs["Q0D_BACT_kG"])
    recorded_shots = slicebpm.analyze(columns, f["raw/jaw_log"][()].tolist(), q0d, "IPWS1")
n_recorded = recorded_shots["n_total"]
position = recorded_shots["jaw_left"]                       # where the left jaw was at each recorded shot
recorded = {name: np.asarray(columns[slicescan.column(name)][:n_recorded], float) for name in pvs.SLICE_BPMS}
TOROIDS = dict(zip(list(pvs.SLICE_SHOTS)[:3], (1.02e10, 0.97e10, 0.95e10)))     # electrons, every shot
mode = "ok"


class Setpoint(ChannelDouble):
    async def verify_value(self, value):
        if mode == "stuck" and self is jaws["left"]["VAL"] and any(e["CTRL"].value == 1 for e in edef.values()):
            return self.value
        return value


jaws = {side: {"VAL": Setpoint(value=slicescan.PARK[side]), "RBV": ChannelDouble(value=slicescan.PARK[side]),
               "MOVN": ChannelInteger(value=0), "DMOV": ChannelInteger(value=1), "VELO": ChannelDouble(value=0.25)}
        for side in pvs.JAWS}
edef = {n: {"NAME": ChannelString(value="BSA_other" if n == 1 else ""),
            **{field: ChannelInteger(value=0) for field in ("AVGCNT", "MEASCNT", "CTRL", "CNT")}}
        for n in pvs.EDEF_SLOTS}
history = {n: {name: ChannelDouble(value=[0.0], max_length=4000) for name in pvs.HISTORY[n]} for n in pvs.EDEF_SLOTS}
rate, feedback, tcav = ChannelDouble(value=5.0), ChannelDouble(value=0.0), ChannelDouble(value=0.05)
served = (pvs.BEAM_RATE, pvs.BC20_FEEDBACK, pvs.TCAV_AMPLITUDE)        # above, as the modes set them
slow = {name: ChannelDouble(value=round(0.1 * i, 3)) for i, name in
        enumerate(dict.fromkeys([*pvs.MOVERS, *pvs.MAGNETS, *pvs.SLICE_SLOW, *pvs.SLICE_SETPOINTS, *pvs.SLOW, *pvs.L1,
                                 *pvs.L2, *pvs.BLEN, *pvs.DRIFT, *pvs.BEAM, *pvs.MOVER_ROLL.values(),
                                 *pvs.MOVER_OK.values()]))
        if "TMIT57" not in name and name not in served}
slow[pvs.Q0D] = ChannelDouble(value=q0d)

pvdb = {**{pvs.JAWS[side][field]: jaws[side][field] for side in pvs.JAWS for field in pvs.JAWS[side]},
        **{pvs.JAWS[side]["MOVN"].replace("MOVN", "DMOV"): jaws[side]["DMOV"] for side in pvs.JAWS},
        **{pvs.EDEF[n][field]: edef[n][field] for n in pvs.EDEF_SLOTS for field in pvs.EDEF[n]},
        **{pvs.HISTORY[n][name]: history[n][name] for n in pvs.EDEF_SLOTS for name in pvs.HISTORY[n]},
        pvs.BEAM_RATE: rate, pvs.BC20_FEEDBACK: feedback, pvs.TCAV_AMPLITUDE: tcav, **slow}


async def move_jaws(dt):
    """Each jaw a step towards its setpoint at its speed times the speedup."""
    for jaw in jaws.values():
        target, now = jaw["VAL"].value, jaw["RBV"].value
        step = jaw["VELO"].value * speedup * dt
        new = target if abs(target - now) <= step else now + np.sign(target - now) * step
        if new != now:
            await jaw["RBV"].write(new)
        moving = int(new != target)
        if moving != jaw["MOVN"].value:
            await jaw["MOVN"].write(moving)
            await jaw["DMOV"].write(1 - moving)


async def record_shots(n, given, buffers, pulse_id):
    """Add the recorded shots `given` to event definition n's buffers, as the beam would; returns the last pulse ID."""
    for i in given:
        pulse_id = (pulse_id + 72) % 131040                             # 5 Hz of the 360 Hz pulses
        now = time.time()
        shot = {name: 0.0 if mode == "nobeam" else recorded[name][i] for name in pvs.SLICE_BPMS}
        shot.update({name: 0.0 if mode == "nobeam" else q for name, q in TOROIDS.items()})
        shot.update(dict(zip(list(pvs.SLICE_SHOTS)[3:], (pulse_id, int(now),
                                                         (int(now % 1 * 1e9) & ~0x1ffff) | pulse_id))))
        for name, value in shot.items():
            buffers[name].append(value)
    for name, values in buffers.items():
        await history[n][name].write(np.array(values))
    await edef[n]["CNT"].write(len(next(iter(buffers.values()))))
    if edef[n]["CNT"].value >= edef[n]["MEASCNT"].value:
        await edef[n]["CTRL"].write(0)
    return pulse_id


async def machine(async_lib):
    """The jaws' motion and the beam, every 20 ms."""
    was_on = {n: False for n in pvs.EDEF_SLOTS}
    given, where, buffers, pulse_id = {}, {}, {}, 0
    last = time.monotonic()
    while True:
        await asyncio.sleep(0.02)
        now = time.monotonic()
        await move_jaws(now - last)
        last = now
        left = jaws["left"]["RBV"].value
        for n, e in edef.items():
            on = e["CTRL"].value == 1
            if on and not was_on[n]:
                print(f"start {n}", flush=True)
                given[n], where[n] = np.zeros(n_recorded, bool), left
                buffers[n] = {name: [] for name in pvs.HISTORY[n]}
                await e["CNT"].write(0)
                if mode == "stale":
                    await rate.write(0.0)
            was_on[n] = on
            if not on or mode == "stale":
                continue
            low, high = sorted((where[n], left))
            passed = np.flatnonzero(~given[n] & (position >= low) & (position <= high))
            passed = passed[np.argsort(position[passed])]
            if left < where[n]:
                passed = passed[::-1]
            where[n] = left
            passed = passed[:max(e["MEASCNT"].value - e["CNT"].value, 0)]
            if len(passed):
                given[n][passed] = True
                pulse_id = await record_shots(n, passed, buffers[n], pulse_id)


async def modes():
    global mode
    while line := (await asyncio.get_running_loop().run_in_executor(None, sys.stdin.readline)).strip():
        mode = line
        await rate.write(1.0 if mode == "rate" else 5.0)
        await tcav.write(20.0 if mode == "tcav" else 0.05)
        print("ready", flush=True)


async def fatal(task):
    """Run `task`; if it fails, end the IOC, so a test sees it stop instead of waiting on jaws that don't move."""
    try:
        await task
    except Exception:
        traceback.print_exc()
        os._exit(1)


async def startup(async_lib):
    asyncio.get_running_loop().create_task(fatal(machine(async_lib)))
    asyncio.get_running_loop().create_task(fatal(modes()))


run(pvdb, interfaces=["127.0.0.1"], startup_hook=startup)
