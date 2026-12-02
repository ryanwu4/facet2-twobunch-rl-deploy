# Shift crew: running the two-bunch trials

This is how to keep the two-bunch controller trials running on a shift without Ryan, for instance overnight. You run whole trials from the bottom of `console.ipynb` (*Beamtime trials*). The trials only call the console's own functions, so everything they do is recorded as it is when Ryan runs them. Ask Ryan whenever something here doesn't match what you see.

## What runs

- **Return trials** (`plan.block`): the controller brings the beam back to where it was after a deliberate detune. Each block records a goal where the beam is, detunes L1 and L2 by a random amount, and gives each of three controllers (MBRL, extremum seeking and no action), in random order, 32 steps to recover. After each trial it undoes every write, back to the starting setpoints. A block takes about 45 minutes. Simplex is a backup to extremum seeking that only Ryan runs, if extremum seeking misbehaves.
- **Holds** (`plan.hold`): one controller keeps the beam on goal `A` for 30 minutes while the machine drifts. The usual cycle is MBRL, no action, ES, no action. Nothing is undone between holds, so each starts where the last one left the beam.
- **Watch** (`plan.hold` while disarmed): the same 30 minutes with ops' bunch-length feedbacks on. Our side only records here, which is why you disarm.

Every trial adds one line to `plan_<HHMMSS>.jsonl` in the day's `_V2` folder of the records directory. Every step, write and proposal is saved as usual.

## Before you start

Normally Ryan hands over a running session. Check that:
- Jupyter is running on srv01 inside tmux, with `TWOBUNCH_DATA` set. `session.check_env()["data"]` should show `/u1/facet/physics/data/twobunch_rl`.
- `console.ipynb` has a background, `STREAK_UM_PER_DEG`, `SECONDS` and `CUT_POLARITY` set. The last step looks right (`r.show()`).
- Ops have the beam as the pre-shift checklist says: two bunches with the witness trailing, the PREQ (BC11) and LI12–14 bunch-length feedbacks off, the energy feedbacks on, and the TCAV toggling.

## Running

1. **Arm** with your name, in the *Writes* section. For return-trial blocks use the default budget: `actuate.arm("Name")`. For holds use `actuate.arm("Name", budget={"L1": 3.0, "L2": 4.0})`. Only one session can be armed at a time; a lock left by a dead kernel is taken over automatically.
2. **Run the cell** for the trial type. It prints one line per proposal and one per trial. Each step takes 20–30 s.
3. **Switching** between blocks and holds: let the cell finish, or press Ctrl-C (see below). Then run `actuate.undo_all()` (or keep the setpoints, and say which in the e-log), run `actuate.disarm()`, and re-arm with the other budget.
4. **Watch**: disarm, ask ops to turn the bunch-length feedbacks on, run the watch cell, and then ask ops to turn them off again. Note the times in the e-log.

## When it stops

The plan stops by itself when something needs a person. Read the last message:
- **`plan stopped: the R3 alert`, `... holds in a row`, or an error**: the beam was unreadable or something failed. The plan has already undone the session's writes and disarmed. Look at the beam (`session.peek(background)`) and the last step's figure. If it looks like the usual two bunches, re-arm and run the cell again. If not, ask ops and call Ryan.
- **`a failed write`**: a write didn't land as expected, so the session disarmed itself and nothing more was written. The ledger's last lines (`actuate.state()["ledger"]`) show what moved. Call Ryan before arming again.
- **Ctrl-C**: everything stops where it is; a write in progress finishes first. Then decide whether to undo (`actuate.undo_all()` returns to the arm point) or keep the setpoints, and disarm.

Holds while ops detune a klystron, or turn the laser waveplate to change the charge, need ops on hand. They're for day shift, run by Ryan.

## End of shift

Undo or keep the setpoints, then disarm. Write in the e-log what ran: blocks, holds, watches, and any stops with their messages. Copying the records back is Ryan's job.
