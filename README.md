# facet2-twobunch-rl-deploy

Runs the FACET-II two-bunch spacing controller on the machine. The controller itself is trained in [twobunch-s2e-rl](https://github.com/ryanwu4/twobunch-s2e-rl).

**v1 is read-only.** It reads the DTOTR2 XTCAV camera and a few phase, bunch-length and magnet PVs and turns the frames into the readings the controller uses.

**v2 adds writes, in one module.** `twobunch_deploy/actuate.py` is the only code that writes: the two L1 phase setpoints and the L2 phase multiknob, each write at most one policy action, within a budget per session, only after `arm()`, each logged before and after in a ledger that `undo_all()` reverses. `tests/test_read_only.py` fails on a write call anywhere else, and pins `actuate.py`'s to its two write functions.

**Slice-BPM scans (12-17) write the BC20 jaws and a BSA event definition.** `twobunch_deploy/slicescan.py` writes only the jaws' setpoints and speeds and the event definitions' control PVs, from its two write functions, which `tests/test_read_only.py` pins as it does `actuate.py`'s. The jaws are parked and the event definition released on every exit from a scan. The policy (`controller.py`) proposes moves from each valid reading (`advise.py`); unarmed it only logs them (shadow mode), armed a person approves each one, and `advise.py` applies it through `actuate.py`'s moves, with the same checks, budget and ledger.

## Stages

Built one stage per PR. Each PR is tested offline, run on the machine from its branch, and merged only after its check passes.

| Stage | Adds |
|---|---|
| S0 | Skeleton, environment check (no PV read) |
| S1 | Camera frames and pulse IDs |
| S2 | Frame geometry: size, orientation, ROI |
| S3 | Background, processing, `peek()` |
| S4 | TCAV readbacks and off / + / − tagging |
| S5 | Row correction and step readings |
| S6 | L1 klystron phase and amplitude readbacks, phase setpoints |
| S7 | L2 subbooster phases |
| S8 | Bunch length, drift monitors and magnets |
| S9 | The v1 console (`console.ipynb`) |
| W1 (v2) | The write path (`actuate.py`): `arm`, `move_l1`, `move_l2`, `undo_all`, the ledger; the write session with the beam stopped at TD11 (`hold_test`, `staircase`) |
| P1a (v2) | The policy: its numpy runner and the inputs it is given, checked against the training env; no machine access |
| P1b (v2) | Goals, episodes and proposals (`advise.py`): shadow mode, and the cycle that applies each proposal a person approves |
| R1–R15 (v2) | The next controller (`docs/next_controller_handshake.md`): the new policy, the budget and step setting per session, goals kept across days; holds sorted and alerted, reversed bunches held, the cut polarity |
| R8, R16 (v2) | The closed loop (`advise.run()`, goal schedules, Ctrl-C held during writes); the pre-shift record, the beam PVs in every step record (charge, energy and sector-20 BPMs, injector RF, laser) and the slow PVs read once each step (sextupole movers, L2 klystrons, laser settings), an optional PV log, the session table |
| R17 (v2) | The extremum-seeking baseline (`es.py`, Xopt 2.7's update) in the policy's place: `advise.use_goal(name, controller="es")`; `controller="none"` for the no-action trial |
| SX1 (12-17) | Slice-BPM scans (`slicescan.py`, `slicebpm.py`), ported from Yiheng Ye's control-room code: the jaw sweep with its BSA event definition, checks, retries and holds, his HDF5 layout plus a JSON record, his analysis, J and features |
| B1 (v2, 12-01) | For the December beamtime (ops meeting 12-01): records in `$TWOBUNCH_DATA` (srv01's shared area); simplex, the backup baseline (`simplex.py`, Xopt's Nelder–Mead): `controller="simplex"`; `arm(..., external=["L1"])` for holds while ops detune L1; `run()` unarmed as a watch, with a time limit and retried holds; the crew's trials (`plan.py`, `docs/shift_crew.md`) |

## Layout

| File | Contents |
|---|---|
| `twobunch_deploy/pvs.py` | Every PV the package may read |
| `twobunch_deploy/machine.py` | Channel Access reads (pyepics) |
| `twobunch_deploy/acquire.py` | Frames for one measurement step, TCAV tagging, the PVs monitored over it |
| `twobunch_deploy/screen.py` | Image processing and step readings |
| `twobunch_deploy/session.py` | The calls the notebooks make |
| `twobunch_deploy/actuate.py` | The only writes (v2): arming, the moves, the ledger, undo |
| `twobunch_deploy/viz.py` | Plots |
| `twobunch_deploy/controller.py` | The policy in numpy and its inputs, built as training built them |
| `twobunch_deploy/advise.py` | Goals, episodes, proposals, the approved cycle and the closed loop; writes only through `actuate.py` |
| `twobunch_deploy/simplex.py` | Nelder–Mead in the policy's place, the backup to extremum seeking (`es.py`) |
| `twobunch_deploy/monitor.py` | The monitor notebook's views, read-only from the records: trial convergence, scores and block comparisons, holds against time, the session's health, the newest step |
| `twobunch_deploy/slicescan.py` | Slice-BPM scans: prechecks, the jaw sweep and its BSA buffers, checks, retries, holds, the records; `park()` and `parked()`. Writes only the jaws and the event definition |
| `twobunch_deploy/slicebpm.py` | The slice-BPM analysis, numpy only: each shot at z_target, the shot filter, J, the per-bunch features, a sweep's checks |
| `twobunch_deploy/plan.py` | The beamtime's trials as one call each (return-trial blocks, holds, the watch), for the shift crew |
| `policies/<name>/` | An exported policy (twobunch-s2e-rl `deploy_export`): manifest, weights, and the reference data its tests check |
| `monitor.ipynb` | Live views of the trials, in a second tab with its own kernel while the console runs them |
| `console.ipynb` | The calls for a session at the machine, with its checklists |
| `commissioning.ipynb` | One section per stage |
| `tests/` | Offline tests; never imported by the package |
| `sim/` | The flight sim: offline practice for the console against a simulated machine, with off-nominal scenarios; set-up and use in `sim/README.md` |
| `tools/session_table.py` | One table per shift from the copied-back records (run here, not on the host) |
| `tools/check_pull.py` | After a pull, lists any file a shift's records name that isn't here (standard library only; `from_srv01.sh` runs it) |
| `docs/next_controller_handshake.md` | What the next controller assumes, its handshake with this runner, and the runner's work list |
| `docs/shift_crew.md` | How a shift crew runs the trials without Ryan |

## Offline

```
pixi run test        # all tests
pixi run code-hash   # sha256 of the package source
```

The camera tests run the package's Channel Access calls against a soft IOC (`tests/soft_ioc.py`, caproto) that serves real DAQ frames under the camera's PV name, the DAQ's TCAV and L1 readbacks and bunch-length signals of each frame, its L2 and magnet values, and stand-ins for the drift PVs, on 127.0.0.1 only. The write-path tests add a stand-in for the AIDA-PVA multiknob service (`tests/mkb_server.py`, p4p), which moves the soft IOC's subbooster setpoints as the real knob does. The DAQ files are not in this repo, so these tests run only where they are (`DTOTR2_DAQ`, the TEST_15668 `images/DTOTR2` directory, with the run's `.mat` two levels up) and are skipped in CI. So are the tests that compare the image processing, TCAV tags and step readings with Yiheng Ye's DAQ analysis classes, twobunch-s2e-rl's `online/features.py` and its v7 replay of the DAQ runs: they need those, and the DAQ runs, next to this repo. The first Channel Access call starts EPICS's standard `caRepeater` helper process, which keeps running afterwards.

The slice-scan tests run `slicescan.scan()` in child processes against a second soft IOC (`tests/slice_ioc.py`) that replays a 12-04 scan ten times faster, with fault modes, and compare `slicebpm.py` with Yiheng Ye's code run on the 12-04 scans (`tests/yiheng_slicebpm.py`, under a Python with pandas). They need the scans and his code next to this repo (`SLICE_SCANS`, `SLICE_CODE`, `PANDAS_PYTHON`; `tests/conftest.py`).

The controller tests need nothing but the policy's own files: its reference inputs and actions from the torch policy, and episodes of its training env (with the changes deployment makes) whose inputs `controller.py` must rebuild step by step.

## On the machine

Uses the ACR production Python environment as it is; nothing is installed. Get the stage's branch onto the host, then from the repo root start Jupyter inside tmux so it survives the SSH tunnel dropping:

```
tmux new -s twobunch
# activate the ACR production Python environment
export TWOBUNCH_DATA=/u1/facet/physics/data/twobunch_rl
export TWOBUNCH_SHIFT=2027-01-10_mbrl   # this shift's folder in it: the date it starts and a word
PORT=8890                     # a fixed port: the one the SSH tunnel forwards
jupyter notebook --no-browser --port=$PORT
```

Open `commissioning.ipynb` through the tunnel and run the stage's section; once v1 is assembled, `console.ipynb` for a session. Records, the armed-session lock, the ledgers and the goals go to `$TWOBUNCH_DATA` (`check_env()` shows it), or to the repo's `data/` (git-ignored) when it is unset. On srv01 it is the shared area: the host's own disk has 4–8 GB free, and two days of steps take 15–40 GB. Set it before Jupyter starts, so every kernel uses the same lock. Within it, each shift's records go in one folder, `TWOBUNCH_SHIFT` (or `session.set_shift()` in the console's settings cell, for that kernel only; unset, the date the kernel started), with subfolders `steps/`, `backgrounds/`, `logs/`, `tests/`, `notebooks/` and `plots/`; records name each other by paths relative to `$TWOBUNCH_DATA`, so a copy keeps them valid (12-06). Records from before 12-06 are in day folders, `<date>_S1` to `_S9` and `_V2`, which the monitor and `tools/session_table.py` still read.

## License

Apache-2.0
