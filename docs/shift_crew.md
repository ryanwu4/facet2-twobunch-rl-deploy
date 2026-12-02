# Shift crew: running the two-bunch trials

This is how to keep the two-bunch controller trials running on a shift without Ryan, for instance overnight. You run whole trials from the bottom of `console.ipynb` (*Beamtime trials*). The trials only call the console's own functions, so everything they do is recorded as it is when Ryan runs them. Ask Ryan whenever something here doesn't match what you see. The [cheat sheet](#cheat-sheet) at the end has the shift's steps and the calls on one screen.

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

## Cheat sheet

### The shift

The block, holds and watch cells are at the bottom of `console.ipynb` (*Beamtime trials*).

| To | Run, in order |
|---|---|
| Take over from Ryan | `session.check_env()["data"]` (the shared area), `session.status()` (today's steps so far), `session.peek(background)` (the usual two bunches?) |
| Run return-trial blocks | `actuate.arm("Name")`, then the block cell. A block ends where it started and still armed, so the next block is the same cell again |
| Run holds | `actuate.arm("Name", budget={"L1": 3.0, "L2": 4.0})`, then the holds cell: MBRL, no action, ES, no action, 30 min each (2 h) |
| Switch between blocks and holds | let the cell finish, or Ctrl-C; `actuate.undo_all()` (or keep the setpoints, and say so in the e-log); `actuate.disarm()`; arm with the other budget |
| Watch with ops' feedbacks on | `actuate.disarm()`; ops turn the bunch-length feedbacks on; the watch cell (30 min); ops turn them off; the times in the e-log |
| After `plan stopped: ...` | It has undone and disarmed already. `session.peek(background)` and the last step's figure: the usual two bunches, arm and run the cell again; otherwise ask ops and call Ryan |
| After `a failed write` | Disarmed, nothing undone. Call Ryan before arming again; `actuate.state()["ledger"]` is the file whose last lines show what moved |
| If the kernel died or was restarted | Call Ryan before arming again: the setpoints are wherever that session left them. `session.status()` still shows today's steps |
| End the shift | `actuate.undo_all()` or keep; `actuate.disarm()`; the e-log |

A step takes 20–30 s, a block about 45 min (three trials of 32 proposals), a hold 30 min.

### The calls

| Call | What it does |
|---|---|
| `session.check_env()` | Which code is running (its hash) and where the records go (`["data"]`). Reads no PV |
| `session.status()` | Today's records, read from disk: how many steps, how many valid, the latest reading. Works after a kernel restart |
| `session.peek(background)` | The newest camera frame through the processing, with its energy cut: are both bunches there and apart? Moves nothing |
| `advise._readings[-1]["reading"].show()` | The last step's figure (also saved next to its record) |
| `actuate.arm("Name")` | Lets this kernel write, at the default budget: the net move from here stays within ±1.0° on L1 and ±1.5° on L2. Records the setpoints now (the arm point). Refuses if another kernel is armed, or if the PREQ feedback is moving PREQ. Moves nothing |
| `actuate.arm("Name", budget={"L1": 3.0, "L2": 4.0})` | The same, for holds: the largest budget the policy trained with |
| `actuate.state()` | Armed or not and by whom, the net move per control since arming, the ledger file, and any write that started but didn't finish |
| `actuate.undo_all()` | Reverses this session's writes, newest first, back to the arm point; still armed afterwards (it stops and disarms only if a setpoint no longer reads what we wrote). Writes already undone are skipped, so running it again is safe |
| `actuate.disarm()` | Stops this kernel writing and frees the lock for another. Moves nothing: the setpoints stay where they are |
| `plan.block(...)` (the block cell) | One block of return trials: records goal `return` where the beam is, draws one detune, then MBRL, ES and no action in random order, each detuned, given 32 proposals and undone. Needs an armed session with nothing written since arming or the last `undo_all()` |
| `plan.hold(..., "A", controller)` (the holds cell) | One controller keeping the beam on goal `A` for 30 min. Nothing is undone at the end |
| `plan.hold(...)` disarmed (the watch cell) | The same 30 min, proposing and logging without writing |
| `advise.state()` | The running trial: its goal, how many proposals so far, the last one's decision |
| Ctrl-C | Stops the running cell where it is; a write in progress finishes first. Nothing is undone or disarmed |
