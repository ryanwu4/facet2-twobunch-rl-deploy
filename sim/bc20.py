"""The flight sim's BC20, for the sextupole block (12-17): part of the machine (server.py), on its clock, one tick a shot.

- The sextupole movers: each axis's setpoint (pvs.MOVER_AXES), which clients write as the sextupole GUI in SERVER mode
  takes it, and its pot, which follows the setpoint's change at POT_SPEED keeping its offset (tests/soft_ioc.py's
  Movers). Ops "sext_gui" "local" stops them all (the GUI not in SERVER mode); fault "mover_stuck" stops one axis.
  Each magnet's roll setpoint (pvs.MOVER_ROLL, 0 mrad) and "setpoint OK" flag (pvs.MOVER_OK): as the GUI, a magnet
  whose (x, y, roll) setpoint its cams can't reach (actuate.cam_margin > 0) doesn't move, its pots stay and its flag
  reads 0 until a reachable setpoint comes (tests/soft_ioc.py's Movers). Ops "movers" "2026-12-03" puts the movers at
  the 12-03/04 setpoints (AT_1203, tests/test_actuate_sextupoles.py's), each pot keeping its offset.
- The strengths: the six BC20 sextupole supplies' BDES (read-only over Channel Access) and BACT (pv_values.json),
  trimmed through the magnet service (pvs.MAGNET_SERVICE, server.serve_pva) as tests/mkb_server.py does: BDES as asked,
  BACT by the change less BACT_LAG, its offset from BDES kept (S2ER's BACT reads 4.5 kG off its BDES, 12-14).
- The collimator jaws as motor records (VAL, RBV, MOVN, DMOV, VELO), at ops' +-3 mm to start (12-14), moving at VELO.
- The BSA event definitions and their history buffers: while one is on, each shot of a recorded 12-04 scan is added
  when the left jaw passes where it was taken, so a sweep gives that scan's shots, each once (tests/slice_ioc.py's
  logic, on the machine's clock); CNT counts them and the event definition turns off at MEASCNT. The slots other than
  5, 7, 8 and 9 are taken by other users (12-14 check). Without a recorded scan (the data are not in the repo) the
  buffers stay empty and every scan fails its checks.
- The beam rate (ops "rate"), the BC20 energy feedback (ops "bc20_feedback"; on at hand-over, as on 12-14) and the
  laser's pulse-stacker delay (pv_values.json; ops "laser_delay" steps it).
- Both S2 x movers moved together change BC20's R56: the LPS spacing moves by SPACING_PER_MM per mm of their mean
  (spacing_offset()), so the coupling pairs measure something.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from caproto import AccessRights, ChannelDouble, ChannelInteger, ChannelString

from twobunch_deploy import actuate, pvs

POT_SPEED = 1.0             # mm/s of machine time, as soft_ioc's movers
BACT_LAG = 0.3              # kG: BACT lands this much short of a trim's change (mkb_server.py)
BACT_OFFSET = {"S2ER": 4.5}     # kG, BACT - BDES (12-14: S2ER read -2995.5 at BDES -3000)
JAWS_START = {"left": -3.0, "right": 3.0}   # mm: where ops leave the jaws (12-14 PV check)
JAW_VELO = 0.25             # mm/s: the motor records' default speed
FREE_EDEFS = (5, 7, 8, 9)   # the event definitions free on 12-14; the others carry other users' names
SPACING_PER_MM = 67e-6      # m of LPS spacing per mm of both S2 x movers moved together
TOROIDS = (1.02e10, 0.97e10, 0.95e10)   # electrons per shot at the injector and sector-20 toroids (slice_ioc.py)
SUPPLIES = {service: magnet for magnet, (_, _, service) in pvs.STRENGTHS.items()}
SCAN = "pySliceBPM_00024_cont_2026-12-04-204009.h5"     # tests/test_slicescan.py's: gap 0.30, passes every check
# The movers' setpoints on 12-03/04 (mm; tests/test_actuate_sextupoles.py's AT_1203), near where Thursday's machine will be
AT_1203 = {"S1EL_x": 0.6, "S1EL_y": -1.0, "S2EL_x": 0.98, "S2EL_y": 0.2, "S2ER_x": 0.64, "S2ER_y": -0.77,
           "S1ER_x": -0.5, "S1ER_y": -0.5}


class _ReadOnly:
    def check_access(self, hostname, username):
        return AccessRights.READ


class Double(_ReadOnly, ChannelDouble):
    pass


class Integer(_ReadOnly, ChannelInteger):
    pass


def recorded_scan(path: str | Path | None):
    """The recorded scan's shots for the replay: ({BPM PV: values}, the left jaw's position at each shot), or None."""
    if path is None or not Path(path).exists():
        return None
    import h5py

    from twobunch_deploy import slicebpm, slicescan

    with h5py.File(path) as f:
        columns = {name: f["raw/bpm"][name][()] for name in f["raw/bpm"]}
        q0d = float(f["machine_state"].attrs["Q0D_BACT_kG"])
        shots = slicebpm.analyze(columns, f["raw/jaw_log"][()].tolist(), q0d, "IPWS1")
    n = shots["n_total"]
    return {name: np.asarray(columns[slicescan.column(name)][:n], float) for name in pvs.SLICE_BPMS}, shots["jaw_left"]


class BC20:
    def __init__(self, values: dict, scan_path: str | Path | None = None):
        v = {name: d["value"] for name, d in values.items()}
        self.setpoint0 = {a: float(v[sp]) for a, (sp, _) in pvs.MOVER_AXES.items()}    # the follow's reference
        self.pot0 = {a: float(v[pot]) for a, (_, pot) in pvs.MOVER_AXES.items()}
        self.pot = dict(self.pot0)
        self.start_pot = dict(self.pot0)        # at the sim's start: the beam's reference
        self.gui, self.stuck = "server", set()
        self.feedback = "on"
        self.bact = {m: float(v[bact]) for m, (_, bact, _) in pvs.STRENGTHS.items()}
        self.bdes = {m: self.bact[m] - BACT_OFFSET.get(m, 0.0) for m in pvs.STRENGTHS}
        self.start_bact = dict(self.bact)
        self.delay = float(v["PSDL:LT10:250:TDES"])
        self.replay = recorded_scan(scan_path)
        self.scan_path = str(scan_path) if self.replay is not None else None
        self.was_on = {n: False for n in pvs.EDEF_SLOTS}
        self.given, self.where, self.buffers = {}, {}, {}
        self.db = self._channels(v)

    # ----- channels ---------------------------------------------------------------------------------------------
    def _channels(self, v: dict) -> dict:
        db = {}
        for a, (sp, pot) in pvs.MOVER_AXES.items():     # the setpoints clients write; the pots follow
            db[sp] = ChannelDouble(value=self.setpoint0[a], precision=4, units="mm")
            db[pot] = Double(value=self.pot0[a], precision=4, units="mm")
        for magnet in pvs.MOVER_ROLL:                   # the GUI's roll setpoints (read 0 on 12-15) and OK flags
            db[pvs.MOVER_ROLL[magnet]] = Double(value=0.0, precision=3, units="mrad")
            db[pvs.MOVER_OK[magnet]] = Double(value=1.0)
        for name, supply in pvs.SEXTUPOLES.items():     # BDES of every BC20 sextupole; the four trimmed follow
            bdes = self.bdes.get(name, v.get(f"{supply}:BACT", 0.0))
            db[pvs.SEXTUPOLE_BDES[name]] = Double(value=float(bdes), precision=3, units="kG")
        for side, fields in pvs.JAWS.items():
            db[fields["VAL"]] = ChannelDouble(value=JAWS_START[side], precision=4, units="mm")
            db[fields["VELO"]] = ChannelDouble(value=JAW_VELO, precision=3, units="mm/s")
            db[fields["RBV"]] = Double(value=JAWS_START[side], precision=4, units="mm")
            db[fields["MOVN"]] = Integer(value=0)
            db[fields["MOVN"].replace("MOVN", "DMOV")] = Integer(value=1)
        for n in pvs.EDEF_SLOTS:
            e = pvs.EDEF[n]
            db[e["NAME"]] = ChannelString(value="" if n in FREE_EDEFS else f"BSA_user{n}")
            for field in ("AVGCNT", "MEASCNT", "CTRL"):
                db[e[field]] = ChannelInteger(value=0)
            db[e["CNT"]] = Integer(value=0)
            for name in pvs.HISTORY[n].values():
                db[name] = Double(value=[0.0], max_length=4000)
        db[pvs.BEAM_RATE] = Double(value=10.0, precision=1, units="Hz")
        db[pvs.BC20_FEEDBACK] = Double(value=1.0)
        return db

    # ----- each shot --------------------------------------------------------------------------------------------
    async def tick(self, write, dt: float, t: float, pulse_id: int, rate: int, beam_on: bool) -> None:
        """One shot of `dt` machine seconds: the pots, the jaws, the event definitions; `write(name, value, t, pid)`
        publishes a value."""
        refused = set()
        for magnet in pvs.MOVER_ROLL:                   # the GUI won't move a magnet its cams can't take there
            x, y = (self.db[pvs.MOVER_AXES[f"{magnet}_{u}"][0]].value for u in "xy")
            ok = actuate.cam_margin(x, y, self.db[pvs.MOVER_ROLL[magnet]].value) <= 1e-9
            if self.db[pvs.MOVER_OK[magnet]].value != ok:
                await write(pvs.MOVER_OK[magnet], float(ok), t)
            if not ok:
                refused.add(magnet)
        for a, (sp, pot) in pvs.MOVER_AXES.items():
            if self.gui != "server" or a in self.stuck or a.split("_")[0] in refused:
                continue
            target = self.pot0[a] + (self.db[sp].value - self.setpoint0[a])
            gap = target - self.pot[a]
            if gap:
                self.pot[a] = target if abs(gap) <= POT_SPEED * dt else self.pot[a] + np.sign(gap) * POT_SPEED * dt
                await write(pot, self.pot[a], t)
        for fields in pvs.JAWS.values():
            target, now = self.db[fields["VAL"]].value, self.db[fields["RBV"]].value
            step = self.db[fields["VELO"]].value * dt
            new = target if abs(target - now) <= step else now + np.sign(target - now) * step
            if new != now:
                await write(fields["RBV"], new, t)
            moving = int(new != target)
            if moving != self.db[fields["MOVN"]].value:
                await write(fields["MOVN"], moving, t)
                await write(fields["MOVN"].replace("MOVN", "DMOV"), 1 - moving, t)
        if self.db[pvs.BEAM_RATE].value != rate:
            await write(pvs.BEAM_RATE, float(rate), t)
        if self.db[pvs.BC20_FEEDBACK].value != (self.feedback == "on"):
            await write(pvs.BC20_FEEDBACK, float(self.feedback == "on"), t)
        await self._edefs(write, t, pulse_id, rate, beam_on)

    async def _edefs(self, write, t, pulse_id, rate, beam_on) -> None:
        left = self.db[pvs.JAWS["left"]["RBV"]].value
        n_shots = 0 if self.replay is None else len(self.replay[1])
        for n in pvs.EDEF_SLOTS:
            e = pvs.EDEF[n]
            on = self.db[e["CTRL"]].value == 1
            if on and not self.was_on[n]:           # a fresh start: its buffers anew with the next shot
                self.given[n], self.where[n] = np.zeros(n_shots, bool), left
                self.buffers[n] = {name: [] for name in pvs.HISTORY[n]}
                await write(e["CNT"], 0, t)
            self.was_on[n] = on
            if not on or self.replay is None:
                continue
            position = self.replay[1]
            low, high = sorted((self.where[n], left))
            passed = np.flatnonzero(~self.given[n] & (position >= low) & (position <= high))
            passed = passed[np.argsort(position[passed])]
            if left < self.where[n]:
                passed = passed[::-1]
            self.where[n] = left
            passed = passed[:max(self.db[e["MEASCNT"]].value - self.db[e["CNT"]].value, 0)]
            if not len(passed):
                continue
            self.given[n][passed] = True
            buffers, now = self.buffers[n], time.time()
            for k, i in enumerate(passed):
                pid = (pulse_id + k * 360 // rate) % 131040
                shot = {name: values[i] if beam_on else 0.0 for name, values in self.replay[0].items()}
                shot.update(zip(list(pvs.SLICE_SHOTS)[:3], (q if beam_on else 0.0 for q in TOROIDS)))
                shot.update(zip(list(pvs.SLICE_SHOTS)[3:], (pid, int(now), (int(now % 1 * 1e9) & ~0x1ffff) | pid)))
                for name, value in shot.items():
                    buffers[name].append(value)
            for name, values in buffers.items():
                await write(pvs.HISTORY[n][name], np.array(values, float), t)
            count = len(next(iter(buffers.values())))
            await write(e["CNT"], count, t)
            if count >= self.db[e["MEASCNT"]].value:
                await write(e["CTRL"], 0, t)

    # ----- commands (from the machine loop) -----------------------------------------------------------------------
    def trim(self, names: list, values: list, magfunc: str, limitcheck: str) -> list[tuple]:
        """The magnet service's TRIM (tests/mkb_server.py): each named supply's BDES to its value and its BACT by the
        change less BACT_LAG. Refuses unknown names, a function other than TRIM or a limit check other than ALL, and
        (as a limit failure, nothing set) any value past 5000 kG. Returns the writes to make."""
        if magfunc != "TRIM" or limitcheck != "ALL" or set(names) - set(SUPPLIES):
            raise ValueError(f"refused: {magfunc} {limitcheck} {names}")
        if any(abs(float(v)) > 5000 for v in values):
            raise ValueError("limit check failed")
        out = []
        for service, value in zip(names, values):
            m = SUPPLIES[service]
            change = float(value) - self.bdes[m]
            self.bdes[m] = float(value)
            if change:
                self.bact[m] += change - BACT_LAG * np.sign(change)
            out += [("write", pvs.STRENGTHS[m][0], self.bdes[m]), ("write", pvs.STRENGTHS[m][1], self.bact[m])]
        return out

    def place(self, values: dict) -> list[tuple]:
        """Movers put somewhere by hand ({setpoint or pot PV: mm}, ops "movers"): the follow starts anew from there.
        Returns the writes to make."""
        out = []
        for a, (sp, pot) in pvs.MOVER_AXES.items():
            if sp in values:
                self.setpoint0[a] = float(values[sp])
                out.append(("write", sp, self.setpoint0[a]))
            if pot in values:
                self.pot0[a] = self.pot[a] = self.start_pot[a] = float(values[pot])     # the beam's reference too
                out.append(("write", pot, self.pot[a]))
            elif sp in values:
                self.pot0[a] = self.start_pot[a] = self.pot[a]
        return out

    def at_1203(self) -> dict:
        """The 12-03/04 setpoints and pots (each pot keeping its present offset from its setpoint), for place()."""
        values = {}
        for a, (sp, pot) in pvs.MOVER_AXES.items():
            values[sp] = AT_1203[a]
            values[pot] = AT_1203[a] + self.pot[a] - float(self.db[sp].value)
        return values

    def step_delay(self, ps: float) -> list[tuple]:
        self.delay += float(ps)
        return [("write", "PSDL:LT10:250:TDES", self.delay), ("write", "PSDL:LT10:250:TACT", self.delay)]

    # ----- what the beam sees -------------------------------------------------------------------------------------
    def moved(self) -> dict:
        """Each axis's mover position from the sim's start, mm (its pot's change: a stuck mover hasn't moved)."""
        return {a: self.pot[a] - self.start_pot[a] for a in pvs.MOVER_AXES}

    def spacing_offset(self) -> float:
        """The LPS spacing's change from both S2 x movers' common move, m."""
        d = self.moved()
        return SPACING_PER_MM * np.mean([d[a] for a in pvs.S2_COMMON])

    def truth(self) -> dict:
        jaws = {side: round(self.db[f["RBV"]].value, 4) for side, f in pvs.JAWS.items()}
        edefs = {n: self.db[pvs.EDEF[n]["NAME"]].value for n in pvs.EDEF_SLOTS}
        return {"movers_mm": {a: round(d, 4) for a, d in self.moved().items()},
                "setpoints_mm": {a: round(float(self.db[sp].value), 4) for a, (sp, _) in pvs.MOVER_AXES.items()},
                "pots_mm": {a: round(p, 4) for a, p in self.pot.items()},
                "strengths_bdes": dict(self.bdes), "strengths_bact": dict(self.bact),
                "strengths_moved_kG": {m: round(self.bact[m] - self.start_bact[m], 3) for m in self.bact},
                "spacing_offset_um": round(1e6 * self.spacing_offset(), 3), "jaws_mm": jaws, "edef_names": edefs,
                "setpoint_ok": {m: int(self.db[ok].value) for m, ok in pvs.MOVER_OK.items()},
                "sext_gui": self.gui, "stuck": sorted(self.stuck), "bc20_feedback": self.feedback,
                "laser_delay_ps": self.delay, "recorded_scan": self.scan_path}
