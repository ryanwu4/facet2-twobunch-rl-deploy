"""Stand-ins for the AIDA-PVA multiknob and magnet services, for the offline tests: serves the RPCs actuate.turn_knob()
and actuate.trim_strengths() call (pvs.MULTIKNOB_SERVICE, pvs.MAGNET_SERVICE) over PVAccess. A multiknob call must
name pvs.MULTIKNOB, as the real service needs the knob's name. It turns the soft IOC's LI12-14 subbooster setpoints by
the delta over Channel Access, as the real knob moves them 1:1, and replies with the delta. A magnet call sets the
named sextupole supplies' BDES and BACT on the soft IOC. Prints "ready", then serves until killed.

    python tests/mkb_server.py

The test sets the PVAccess and Channel Access addresses and ports through the environment, all on 127.0.0.1.
"""
import time

import epics
from p4p.nt import NTScalar
from p4p.server import Server
from p4p.server.thread import SharedPV

from twobunch_deploy import pvs

service = SharedPV(nt=NTScalar("d"), initial=0.0)
magnets = SharedPV(nt=NTScalar("d"), initial=0.0)
SUPPLIES = {service_name: (bdes, bact) for bdes, bact, service_name in pvs.STRENGTHS.values()}
BACT_LAG = 0.3          # kG: the stand-in BACT keeps its offset from BDES (S2ER read -2995.5 at -3000 on 12-14) and
                        # lands this much short of the change


@service.rpc
def turn(pv, op):
    query = op.value().query
    if query.MKB != pvs.MULTIKNOB:
        op.done(error=f"unknown multiknob {query.MKB}")
        return
    delta = float(query.VALUE)
    for name in pvs.MULTIKNOB_MOVES:
        epics.caput(name, epics.caget(name) + delta, wait=True)
    op.done(NTScalar("d").wrap(delta))


@magnets.rpc
def trim(pv, op):
    """The magnet service: TRIM sets each named supply's BDES and its BACT; unknown names or LIMITCHECK other than ALL
    are refused (actuate always asks ALL). A value past 5000 kG in size is refused as a limit failure, nothing set."""
    query = op.value().query
    names, values = list(query.VALUE.names), [float(v) for v in query.VALUE.values]
    if query.MAGFUNC != "TRIM" or query.LIMITCHECK != "ALL" or set(names) - set(SUPPLIES):
        op.done(error=f"refused: {query.MAGFUNC} {query.LIMITCHECK} {names}")
        return
    if any(abs(v) > 5000 for v in values):
        op.done(error="limit check failed")
        return
    for name, value in zip(names, values):
        bdes, bact = SUPPLIES[name]
        change = value - epics.caget(bdes)
        epics.caput(bdes, value, wait=True)
        epics.caput(bact, epics.caget(bact) + change - BACT_LAG * (1 if change > 0 else -1), wait=True)
    op.done(NTScalar("d").wrap(len(names)))


with Server(providers=[{pvs.MULTIKNOB_SERVICE: service, pvs.MAGNET_SERVICE: magnets}]):
    print("ready", flush=True)
    while True:
        time.sleep(1)
