# Shift crew: running the two-bunch trials

This is how to keep the two-bunch controller trials running on a shift without Ryan, for instance overnight. You run whole trials from section 8 of `console.ipynb` (*Trials for the shift crew*); section 11 of the console lists every call. The trials only call the console's own functions, so everything they do is recorded as it is when Ryan runs them. Ask Ryan whenever something here doesn't match what you see. The [cheat sheet](#cheat-sheet) at the end has the shift's steps and the calls on one screen.

## What runs

- **Return trials** (`plan.block`): the controller brings the beam back to where it was after a deliberate detune. Each block records a goal where the beam is, detunes L1 and L2 by a random amount, and gives each of three controllers (MBRL, extremum seeking and no action), in random order, 32 proposals to recover. A trial in which the controller uses up its budget on both controls ends there, as a result. After each trial it undoes every write, back to the starting setpoints. A block takes about 45 minutes; the block cell runs two. Simplex is a backup to extremum seeking that only Ryan runs, if extremum seeking misbehaves.
- **Holds** (`plan.hold`): one controller keeps the beam on goal `A` for 30 minutes while the machine drifts. The usual cycle is MBRL, no action, ES, no action. Nothing is undone between holds, so each starts where the last one left the beam.
- **Watch** (`plan.watch`, disarmed): the same 30 minutes with ops' bunch-length feedbacks on. Our side only records here, which is why you disarm. `plan.hold` refuses to run disarmed, and `plan.watch` armed.

A beam trip, the camera stopping or a PV that doesn't answer is waited out: the trial takes another step, up to 20 in a row in a block (about 10 minutes) and until its 30 minutes are up in a hold or a watch. A watch also goes on through the beam alert, as it writes nothing. A step whose drive charge fraction is more than 0.1 below the median of the last 5 is waited out the same way (`hold, acquisition (drive fraction ...)`): its energy cut landed in the drive's tail. The fraction is set by the laser's split, so after 10 such steps in a row the median follows them, for when ops change the split on purpose. PVs that are only recorded may be missing from a step; the step then lists them under `missing_pvs`.

Every trial adds one line to `logs/plan_<time>.jsonl` in the shift's folder of the records directory, one file per kernel (a trial that stops before its controller starts adds none). Every step, write and proposal is saved as usual.

## Before you start

Normally Ryan hands over a running session. Check that:
- Jupyter is running on srv01 inside tmux, with `TWOBUNCH_DATA` and `TWOBUNCH_SHIFT` set. `session.check_env()["data"]` should show `/u1/facet/physics/data/twobunch_rl`, and `["shift"]` this shift's folder name.
- `console.ipynb` has a background, and its settings cell (section 1) has `STREAK_UM_PER_DEG`, `SECONDS` and `CUT_POLARITY` set. Enter your own name there as `NAME` and run the cell: it only sets values. The last step looks right (`r.show()`, or `advise._readings[-1]["reading"].show()` after a trial cell).
- `actuate.state()` says whether the session is armed, by whom, and how far it has moved.
- Ops have the beam as the pre-shift checklist says: two bunches with the witness trailing, the PREQ (BC11) and LI12–14 bunch-length feedbacks off, the energy feedbacks on, and the TCAV toggling.

## Running

1. **Arm** with the arm cell just above the trial's cell in section 8: return-trial and slew blocks at `BUDGET`, holds at `HOLD_BUDGET`: both ±3° L1, ±4° L2, the largest the policy trained with (since 12-14). The commented `external=["L1"]` line in section 7 is for day-shift holds while ops detune L1; don't use it. Only one session can be armed at a time. After a dead kernel, see *When it stops* before arming.
2. **Run the cell** for the trial type. It prints one line per proposal and one per trial. Each step takes 20–30 s at 10 Hz, about twice that at 5 Hz. Each hold prints when goal `A` was recorded: it should be the goal Ryan handed over.
3. **Switching** between blocks and holds: let the cell finish, or interrupt it (see Ctrl-C below). Then run the `actuate.undo_all()` cell below it (or keep the setpoints, and say which in the e-log), the `actuate.disarm()` cell, and the other arm cell.
4. **Watch**: before ops turn their feedbacks on, run `actuate.undo_all()` (or keep), then `actuate.disarm()`. Once the feedbacks are on they move the setpoints, and our writes can no longer be undone. Ask ops to turn the bunch-length feedbacks on, run the watch cell, and ask ops to turn them off again. Note the times in the e-log.

## When it stops

The plan stops by itself when something needs a person. Read the last message; after `plan stopped: <reason>.`, its next sentence says what the plan did:
- **`plan stopped: ... N writes undone, back to the arm point; disarmed`** (the beam alert, 21 holds in a row in a block, or an error): the beam was unreadable or something failed, and the plan has undone the session's writes. Look at the beam (`session.peek(background)`) and the last step's figure (`advise._readings[-1]["reading"].show()`). If it looks like the usual two bunches, arm and run the cell again. If not, ask ops and call Ryan.
- **`plan stopped: ... nothing (not armed: ...)`**: during a watch, this means an error stopped it (the beam alert doesn't): read the message, look at the beam, and run the watch cell again. In a block or a hold, the session had disarmed itself before the plan could undo: a write didn't land as expected, or something else moved a setpoint. Its moves are still on the machine. Call Ryan before arming again; the newest `ledger_*.jsonl` in the shift's `logs/` folder (each named for when its session armed) shows what moved.
- **`can't be undone`**: an undo found a setpoint not where our last write left it (ops or a feedback moved it, or a write landed only in part). It has disarmed. Call Ryan.
- **Anything else** (for instance `no goal return: ...` before a block's first detune, or `block() needs an armed session at its arm point`): check `actuate.state()`. Armed with a `net` that isn't 0 means moves are still on the machine: `actuate.undo_all()`, or call Ryan. Not armed, or armed with `net` 0, means nothing is left on the machine: look at the beam and run the cell again, or call Ryan if the message doesn't make sense.
- **Ctrl-C**: to stop a running cell yourself, interrupt the kernel (the ■ button, or Kernel → Interrupt). Never press Ctrl-C in the tmux window: that stops Jupyter and every kernel with it. Everything stops where it is; a write in progress finishes first. Then decide whether to undo (`actuate.undo_all()` returns to the arm point) or keep the setpoints, and disarm.
- **The kernel died** (Jupyter says so, and restarts it): if only the browser or the SSH tunnel dropped, the kernel still runs in tmux and the trial carries on, so reconnect; a new kernel couldn't arm meanwhile anyway (`armed by ...`). If it died, its writes stay on the machine. Don't run the console from the top: its background cell would take a new background with the beam on. Run the settings cell (section 1, your name as `NAME`), then the two cells in section 9 (*After a dead kernel*) instead:
  1. The first prints where the records go, which must be the shared area (else Jupyter restarted without `TWOBUNCH_DATA`: call Ryan), and the shift's folder, which must be the dead kernel's (else enter it as `SHIFT` in the settings cell, run that cell, and run this one again). It takes the background, the streak calibration, the capture length and the cut polarity from the newest step, and reads the dead session's lock (`dead`, `None` if it wasn't armed: nothing to undo). If it prints `a write was in flight`, stop there and call Ryan.
  2. The second, if there is something to undo, arms with the dead session's settings at twice its budget (taking over its lock), undoes its writes back to where it armed, and disarms. Twice the budget, because reversing another session's writes counts against this session's budget, and on the way back can reach up to twice the dead session's.

  Then arm as usual and run the trial's cell again; after a watch, don't arm: run the watch cell again. If the undo stops with `can't be undone`, a setpoint isn't where the dead session's last write left it: it has disarmed, so call Ryan. Call Ryan too if the kernel dies again during these two cells, or if anything about them looks off. Note in the e-log when it died, which trial was running and what was undone.

  (Ryan, for `a write was in flight`: the dead ledger's last line is that write, `pending`. If the setpoints read its before values plus its delta, it landed: arm as the second cell does, reverse it by hand with `actuate.move_l2(-delta)` or `actuate.move_l1(-delta)`, then `actuate.undo_all(dead["ledger"])` and disarm. If they read its before values, it didn't land and the undo can go ahead. An L1 write that landed on one PREQ only, ops set back to the line's before values.)

Holds while ops detune a klystron, or turn the laser waveplate to change the charge, need ops on hand. They're for day shift, run by Ryan.

## End of shift

Undo or keep the setpoints, then disarm. If keeping, ops reset each feedback's setpoint to the current reading before turning it back on. If the PV log was started, `session.stop_pv_log()`. Write in the e-log what ran: blocks, holds, watches, and any stops with their messages. Copying the records back is Ryan's job.

## Cheat sheet

### The shift

In `console.ipynb`: your name and the settings in section 1; the block, holds and watch cells, each with its arm, undo and disarm cells, in section 8; the two cells for a dead kernel in section 9; every call in section 11.

| To | Run, in order |
|---|---|
| See how the trials are going | Open `monitor.ipynb` in a second tab and run its live cell (it only reads the records; interrupt it to stop): the status line, the newest step, and each trial's error against proposal number. Each finished trial's figures are saved in the shift's `plots/` folder |
| Take over from Ryan | `session.check_env()["data"]` (the shared area), `actuate.state()` (armed? by whom? how far moved?), `session.status()` (the shift's steps so far), `session.peek(background)` (the usual two bunches?) |
| Run return-trial blocks | The return-trial arm cell (`BUDGET`), then the block cell (two blocks, about 90 min). A block ends where it started and still armed, so the cell can be run again |
| Run holds | The holds arm cell (`HOLD_BUDGET`; not the `external=["L1"]` line in section 7), then the holds cell: MBRL, no action, ES, no action, 30 min each (2 h) |
| Switch between blocks and holds | let the cell finish, or interrupt the kernel (■); the `actuate.undo_all()` cell below it (or keep the setpoints, and say so in the e-log); the `actuate.disarm()` cell; the other arm cell |
| Watch with ops' feedbacks on | `actuate.undo_all()` (or keep) and `actuate.disarm()` before ops turn the bunch-length feedbacks on; the watch cell (30 min); ops turn them off; the times in the e-log |
| After `plan stopped: ... writes undone ...` | Undone and disarmed already. `session.peek(background)` and the last step's figure: the usual two bunches, arm and run the cell again; otherwise ask ops and call Ryan |
| After `plan stopped: ... nothing (not armed ...`, or `can't be undone` | In a watch: run the watch cell again. Otherwise the moves are still on the machine: call Ryan before arming again |
| If the kernel died | Only the browser or tunnel dropped? Reconnect: it still runs. Otherwise not the console from the top: the settings cell, then the two cells in section 9, then arm as usual and run the trial's cell again (after a watch: no arming, the watch cell again). `a write was in flight`, `can't be undone`, or a second death: call Ryan |
| End the shift | `actuate.undo_all()` or keep; `actuate.disarm()`; if keeping, ops reset the feedbacks' setpoints before turning them on; `session.stop_pv_log()` if started; the e-log |

A step takes 20–30 s at 10 Hz (about twice at 5 Hz), a block about 45 min (three trials of 32 proposals), a hold 30 min.

### The calls

| Call | What it does |
|---|---|
| `session.check_env()` | Which code is running (its hash) and where the records go (`["data"]`). Reads no PV |
| `session.status()` | Today's records (since midnight), read from disk: how many steps, how many valid, the latest reading. Works after a kernel restart |
| `session.peek(background)` | The newest camera frame through the processing, with its energy cut: are both bunches there and apart? Moves nothing |
| `advise._readings[-1]["reading"].show()` | The last step's figure (also saved next to its record) |
| `actuate.arm(NAME, budget=BUDGET, ...)` | Lets this kernel write, at the console's `BUDGET`: the net move from here stays within ±3° on L1 and ±4° on L2 (the trained maximum, Ryan 12-14). Records the setpoints now (the arm point). Refuses if this or another kernel is armed, or if the PREQ feedback is moving PREQ. Moves nothing |
| `actuate.arm(NAME, budget=HOLD_BUDGET, ...)` | The same, for holds: ±3° and ±4°, the largest budget the policy trained with |
| `actuate.state()` | Armed or not and by whom, the net move per control since arming, the ledger file, and any write that started but didn't finish. Disarmed, only whether a lock is held |
| `actuate.undo_all()` | Reverses this session's writes, newest first, back to the arm point; still armed afterwards. Writes already undone are skipped, so running it again is safe. It disarms instead, undoing nothing more, if a setpoint no longer reads what we wrote (`can't be undone`). `actuate.undo_all(dead["ledger"])` reverses a dead kernel's session, from its ledger file |
| `actuate.disarm()` | Stops this kernel writing and frees the lock for another. Moves nothing: the setpoints stay where they are |
| `plan.block(...)` (the block cell runs two) | One block of return trials: records goal `return` where the beam is, draws one detune, then MBRL, ES and no action in random order, each detuned, given 32 proposals and undone. Needs an armed session with nothing written since arming or the last `undo_all()` |
| `plan.hold(..., "A", controller)` (the holds cell) | One controller keeping the beam on goal `A` for 30 min. Nothing is undone at the end. Refuses unarmed |
| `plan.watch(...)` (the watch cell) | The same 30 min disarmed, proposing and logging without writing. Refuses armed |
| Interrupt the kernel (■, or Kernel → Interrupt) | Stops the running cell where it is; a write in progress finishes first. Nothing is undone or disarmed. Never Ctrl-C in the tmux window |

The full list, with the calls of Ryan's day and where each record goes, is section 11 of the console.
