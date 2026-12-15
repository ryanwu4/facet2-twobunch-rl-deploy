"""Channel Access server for the offline tests: serves DAQ frames as the DTOTR2 camera PV, the camera readbacks,
the DAQ's TCAV amplitude and phase readbacks of each frame's shot, the L1 readbacks and phase setpoints and the
bunch-length signals of each frame's shot (conftest.PER_SHOT), the other L1 and L2 PVs (conftest.constant_values),
stand-ins for the drift, beam, slow and slice-scan PVs (conftest.DRIFT_STAND_IN, BEAM_STAND_IN, SLOW_STAND_IN,
SLICE_STAND_IN) and the magnets (conftest.magnet_values).

    python tests/soft_ioc.py <DAQ h5 file> <first> <last>

Each line on stdin is a mode of conftest.MODES ("roi", "full", "srv01" or "step"). The IOC sets the camera
readbacks to the mode's, publishes frame `first` with its own EPICS timestamp, prints "ready", waits 2 s for the
test to subscribe, then publishes frames first+1 .. last-1 at 10 Hz and keeps the last one. In "step" mode it
publishes every frame of the file instead, at the trained ROI.
Each DAQ frame (TEST_15668's, at the trained ROI) sits at its ROI in a sensor of dark pixels, and the IOC
serves the mode's ROI of that sensor: in "roi" mode, exactly the DAQ's raw arrays. Frames are served as the
flat array the camera publishes, as 16-bit integers (the live type). Just before each frame, the IOC
publishes the TCAV readbacks and the PER_SHOT PVs of its shot (conftest.tcav_readbacks, per_shot_values) with the
frame's timestamp; a frame without a shot gets none. The other L1 and L2 PVs keep their value. The TCAV enable and
phase setpoint follow the toggler's writes during the step (TOGGLER), each with its frame's timestamp; a mode begins
with the writes before its first frame. The test sets the addresses and ports through the environment, all on
127.0.0.1.
"""
import asyncio
import sys

import h5py
import numpy as np
from caproto import ChannelDouble, ChannelEnum, ChannelInteger, ChannelString, ChannelType
from caproto.server import PVGroup, pvproperty, run

from conftest import (BEAM_STAND_IN, DRIFT_STAND_IN, MODES, PER_SHOT, SLICE_STAND_IN, SLOW_STAND_IN, constant_values,
                      magnet_values, per_shot_values, tcav_readbacks)
from twobunch_deploy import actuate, pvs, screen

path, first, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
with h5py.File(path) as f:
    step_frames = f["entry/data/data"][:].astype("int16")              # (frames, SizeY, SizeX)
    attrs = f["entry/instrument/NDAttributes"]
    step_stamps = list(zip(attrs["NDArrayEpicsTSSec"][:].tolist(), attrs["NDArrayEpicsTSnSec"][:].tolist()))
daq_frames, stamps = step_frames[first:last], step_stamps[first:last]
tcav, per_shot = tcav_readbacks(), per_shot_values()
magnets = magnet_values()
phases = {**{name: ChannelDouble(value=0.0) for name in PER_SHOT},
          **{name: ChannelDouble(value=value) for name, value in
             {**constant_values(), **DRIFT_STAND_IN, **BEAM_STAND_IN, **SLOW_STAND_IN, **magnets}.items()},
          **{bdes: ChannelDouble(value=magnets[bact] + (4.5 if magnet == "S2ER" else 0.0))     # S2ER: BACT reads
             for magnet, (bdes, bact, _) in pvs.STRENGTHS.items()},                            # 4.5 kG off (12-14)
          **{roll: ChannelDouble(value=0.0) for roll in pvs.MOVER_ROLL.values()},
          **{ok: ChannelDouble(value=1.0) for ok in pvs.MOVER_OK.values()}}

T = screen.TRAINED
sensor = np.full((last - first, 964, 1292), 31, "int16")                  # 31: the live dark level
sensor[:, T["MinY_RBV"]:T["MinY_RBV"] + T["SizeY_RBV"], T["MinX_RBV"]:T["MinX_RBV"] + T["SizeX_RBV"]] = daq_frames


def frames(c):
    """The camera ROI `c` of each sensor frame, flat as the camera publishes it."""
    roi = sensor[:, c["MinY_RBV"]:c["MinY_RBV"] + c["SizeY_RBV"], c["MinX_RBV"]:c["MinX_RBV"] + c["SizeX_RBV"]]
    return roi.reshape(len(roi), -1)


def readback(key):
    value = MODES["roi"][key]
    if key.endswith("_ORIENT"):
        return ChannelEnum(value=value, enum_strings=["Positive", "Negative"])
    if key.startswith("Reverse"):
        return ChannelEnum(value=value, enum_strings=["No", "Yes"])
    if isinstance(value, str):
        return ChannelString(value=value)
    if isinstance(value, int):
        return ChannelInteger(value=value)
    return ChannelDouble(value=value)


settings = {name: readback(name.rsplit(":", 1)[1]) for name in pvs.CAMERA_SETTINGS}
# the slice scans' PVs no other stand-in serves, a constant each (their own tests use slice_ioc.py)
phases.update({name: ChannelDouble(value=value) for name, value in SLICE_STAND_IN.items() if name not in phases})
# the XTCAV's PAD trigger delays and its klystron's on-beam PV, at rest (the toggler's own tests use tcav_ioc.py)
phases.update({**{name: ChannelDouble(value=float(v)) for name, v in zip(pvs.TCAV_PAD_DELAYS, pvs.TCAV_DELAYS_ON)},
               pvs.TCAV_ON_BEAM: ChannelDouble(value=0.0)})
# The toggler's writes of the TCAV enable and phase setpoint during the DAQ step, which TEST_15668 doesn't record:
# {frame: (enable, setpoint)} at the frames of step 8 where the phase readback leaves +-90, an off switch where it then
# settles at the other sign. In the off windows it sits at +-88, so the setpoint there is taken to be 2 deg short, as
# jinseop's toggler on srv01 sets it. The step begins in an off window, taken to have begun 2 s before its first frame.
TOGGLER = {7: (1, -90.0), 42: (0, 88.0), 70: (1, 90.0), 102: (0, -88.0), 127: (1, -90.0)}
toggler = {(step_stamps[0][0] - 2, step_stamps[0][1]): (0, -88.0), **{step_stamps[i]: w for i, w in TOGGLER.items()}}


class Camera(PVGroup):
    image = pvproperty(name=pvs.CAMERA, dtype=ChannelType.INT, value=frames(MODES["roi"])[0],
                       max_length=1292 * 964, read_only=True)
    amplitude = pvproperty(name=pvs.TCAV_AMPLITUDE, dtype=float, value=0.0, read_only=True)
    phase = pvproperty(name=pvs.TCAV_PHASE, dtype=float, value=0.0, read_only=True)
    enable = pvproperty(name=pvs.TCAV_ENABLE, dtype=ChannelType.ENUM, enum_strings=["Disabled", "Enabled"],
                        value="Disabled", read_only=True)
    setpoint = pvproperty(name=pvs.TCAV_PHASE_SETPOINT, dtype=float, value=-88.0, read_only=True)

    async def switch(self, stamp):
        """The toggler's writes at `stamp` (toggler), with that timestamp."""
        await self.enable.write(toggler[stamp][0], timestamp=stamp)
        await self.setpoint.write(toggler[stamp][1], timestamp=stamp)

    async def publish(self, frame, stamp):
        """The TCAV and L1 readbacks of the frame's shot, if it has one, and the toggler's writes at the frame, then the
        frame, all with the frame's timestamp ((EPICS seconds, nanoseconds): exact)."""
        if (pulse_id := stamp[1] & 0x1ffff) in tcav:
            await self.amplitude.write(tcav[pulse_id][0], timestamp=stamp)
            await self.phase.write(tcav[pulse_id][1], timestamp=stamp)
            for name, value in per_shot[pulse_id].items():
                await phases[name].write(value, timestamp=stamp)
        if stamp in toggler:
            await self.switch(stamp)
        await self.image.write(frame, timestamp=stamp)

    @image.startup
    async def image(self, instance, async_lib):
        while mode := (await asyncio.get_running_loop().run_in_executor(None, sys.stdin.readline)).strip():
            camera = MODES[mode]
            for name, channel in settings.items():
                await channel.write(camera[name.rsplit(":", 1)[1]])
            data, times = ((step_frames.reshape(len(step_frames), -1), step_stamps) if mode == "step"
                           else (frames(camera), stamps))
            for stamp in [s for s in toggler if s < times[0]]:
                await self.switch(stamp)
            await self.publish(data[0], times[0])
            print("ready", flush=True)
            await async_lib.library.sleep(2)
            for frame, stamp in zip(data[1:], times[1:]):
                await self.publish(frame, stamp)
                await async_lib.library.sleep(0.1)


START = {name: phases[name].value for pair in pvs.MOVER_AXES.values() for name in pair}


class Movers(PVGroup):
    """The sextupole movers' pots follow their setpoints' changes at 1 mm/s, keeping their stand-in offsets (+0.1 mm),
    as the GUI in SERVER mode moves the movers; a nonzero SIM:MOVERS:FROZEN stops them, as a GUI that isn't in SERVER
    mode. As the GUI, a mover whose (x, y, roll) setpoint its cams can't reach (actuate.cam_margin) stays where it is,
    its setpoint OK flag 0 until a reachable setpoint comes."""
    frozen = pvproperty(name="SIM:MOVERS:FROZEN", value=0)

    @frozen.scan(period=0.1)
    async def frozen(self, instance, async_lib):
        if instance.value:
            return
        for axis, (setpoint, pot) in pvs.MOVER_AXES.items():
            magnet = axis.split("_")[0]
            x, y = (phases[pvs.MOVER_AXES[f"{magnet}_{u}"][0]].value for u in "xy")
            ok = actuate.cam_margin(x, y, phases[pvs.MOVER_ROLL[magnet]].value) <= 1e-9
            if phases[pvs.MOVER_OK[magnet]].value != ok:
                await phases[pvs.MOVER_OK[magnet]].write(float(ok))
            if not ok:
                continue
            target = START[pot] + (phases[setpoint].value - START[setpoint])     # exactly the start value when back
            gap = target - phases[pot].value
            if gap:
                await phases[pot].write(target if abs(gap) <= 0.1 else phases[pot].value + 0.1 * (1 if gap > 0 else -1))


run({**Camera(prefix="").pvdb, **Movers(prefix="").pvdb, **settings, **phases}, interfaces=["127.0.0.1"])
