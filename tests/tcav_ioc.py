"""Stand-in for the XTCAV as actuate's toggler sees it (test_toggler.py): the enable, the two PAD trigger delays and the
phase setpoint over Channel Access, writable; the amplitude readback and the klystron's on-beam PV; and the klystron's
AIDA-PVA call over PVAccess.

    python tests/tcav_ioc.py <log file>

It starts at rest (enable 0, the delays at accelerate, the setpoint +90, the klystron off the beam). The amplitude reads
20 MV while the TCAV is enabled with its klystron on the beam and 0.02 MV otherwise. Every write and every klystron
call is appended to the log file as a JSON line: the time, "klystron" or the PV's name, and the value (the enable's as 0 / 1).

Each line on stdin sets a mode, and the IOC prints "ready":
  ok      at rest again
  busy    as while another toggler is in an off window: the delays at standby
  fail    the klystron call is refused from now on
Addresses and ports come from the environment (127.0.0.1).
"""
import asyncio
import json
import os
import sys
import time
import traceback

from caproto import ChannelDouble, ChannelEnum
from caproto.server import run
from p4p.nt import NTScalar
from p4p.server import Server
from p4p.server.thread import SharedPV

from twobunch_deploy import pvs

log_path = sys.argv[1]
mode = "ok"
on_beam = False         # the klystron, as the last call left it


def log(what, value):
    with open(log_path, "a") as f:
        print(json.dumps({"time": time.time(), "what": what, "value": value}), file=f)


class Logged:
    """A channel whose every client write goes in the log."""
    async def verify_value(self, value):
        value = await super().verify_value(value)
        log(next(name for name, channel in pvdb.items() if channel is self),
            self.enum_strings.index(value) if isinstance(value, str) else value)
        return value


class Setpoint(Logged, ChannelDouble):
    pass


class Enable(Logged, ChannelEnum):
    pass


enable = Enable(value="Disabled", enum_strings=["Disabled", "Enabled"])
delays = [Setpoint(value=float(v)) for v in pvs.TCAV_DELAYS_ON]
setpoint = Setpoint(value=90.0)
amplitude, beam = ChannelDouble(value=0.02), ChannelDouble(value=0.0)
pvdb = {pvs.TCAV_ENABLE: enable, **dict(zip(pvs.TCAV_PAD_DELAYS, delays)), pvs.TCAV_PHASE_SETPOINT: setpoint,
        pvs.TCAV_AMPLITUDE: amplitude, pvs.TCAV_ON_BEAM: beam}
klystron = SharedPV(nt=NTScalar("d"), initial=0.0)


@klystron.rpc
def switch(pv, op):
    """The klystron call: VALUE 1 / 0 on BEAM 10, as slc_klys.react / deact send it."""
    global on_beam
    query = op.value().query
    if mode == "fail" or query.BEAM != "10" or query.VALUE not in ("0", "1"):
        log("klystron refused", query.VALUE)
        op.done(error=f"refused: VALUE {query.VALUE} BEAM {query.BEAM}")
        return
    on_beam = query.VALUE == "1"
    log("klystron", int(query.VALUE))
    op.done(NTScalar("d").wrap(float(query.VALUE)))


async def machine():
    """The amplitude readback and the on-beam PV, every 20 ms."""
    while True:
        await asyncio.sleep(0.02)
        reads = 20.0 if on_beam and enable.value == "Enabled" else 0.02
        if amplitude.value != reads:
            await amplitude.write(reads)
        if beam.value != float(on_beam):
            await beam.write(float(on_beam))


async def modes():
    global mode, on_beam
    while line := (await asyncio.get_running_loop().run_in_executor(None, sys.stdin.readline)).strip():
        mode, on_beam = line, False
        await enable.write("Disabled", verify_value=False)
        for channel, value in zip(delays, pvs.TCAV_DELAYS_OFF if mode == "busy" else pvs.TCAV_DELAYS_ON):
            await channel.write(float(value), verify_value=False)
        await setpoint.write(90.0, verify_value=False)
        await asyncio.sleep(0.1)                        # the readbacks follow
        print("ready", flush=True)


async def fatal(task):
    try:
        await task
    except Exception:
        traceback.print_exc()
        os._exit(1)


async def startup(async_lib):
    asyncio.get_running_loop().create_task(fatal(machine()))
    asyncio.get_running_loop().create_task(fatal(modes()))


with Server(providers=[{pvs.TCAV_KLYSTRON_SERVICE: klystron}]):
    run(pvdb, interfaces=["127.0.0.1"], startup_hook=startup)
