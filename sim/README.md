# Flight sim

Practice for the runner offline: a simulated machine that `twobunch_deploy` and `console.ipynb` talk to unmodified, over Channel Access and PVAccess on 127.0.0.1, with off-nominal scenarios to rehearse. Nothing here is imported by the package, and nothing here can reach a real IOC: the sim and every kernel that uses it set their EPICS addresses to 127.0.0.1 and the sim's own ports, and `attach()` refuses to run on facet-srv01.

## Use

Guided, scenario by scenario (fast mode: a 4 s capture holds a 15 s step's frames):

```
pixi run jupyter notebook sim/flight_sim.ipynb
```

The real console, cell by cell, in real time: open `console.ipynb` with the **Two-bunch flight sim** kernel, which attaches to the sim (starting it if none runs) before the first cell:

```
JUPYTER_PATH=$PWD/sim/jupyter pixi run jupyter notebook console.ipynb
```

Then pick the kernel *Two-bunch flight sim* (Kernel → Change kernel). In the console's settings cell (section 1), enter `sim.calibration()` (800 µm/deg) as `STREAK_UM_PER_DEG`; for a background, `sim.ops("beam", "off")` first. In either notebook, `import sim.flight as sim` gives the sim's controls:

| Call | What it does |
|---|---|
| `sim.start(state, speed, drift, mismatch)` | start the machine (or use the running one); `state` E331, E300 or golden; `speed` "fast" or "real"; `drift` quiet, nominal, stressed, none |
| `sim.ops(what, value)` | what ops would do: feedbacks on/off, TCAV toggling/off/parked, beam off for a background, someone moving L1 or L2, a slow detune (`l1_ramp` through the PREQs, `l2_klystron_ramp` one L2 klystron), the drift, jumps |
| `sim.fault(name, **args)`, `sim.clear()` | something going wrong, until cleared |
| `sim.later(seconds, kind, name, ...)` | an ops action or fault after some machine time (mid-capture, mid-run) |
| `sim.ready(recentre=False)` | back to how ops hand it over; `recentre=True` also retunes the beam to where the sim started (the drift so far undone) |
| `sim.truth()`, `sim.history()` | what the operator can't see; truth against the session's readings |
| `sim.help()` | every fault and ops action |
| `sim.stop()` | stop the machine |

The machine runs in its own process and outlives a kernel restart, until `sim.stop()`. Its records, goals, ledgers and armed lock go to `data/sim/` (git-ignored, apart from the machine's under `data/`), its truth log to `data/sim/<date>_SIM/`.

## What is simulated, and from what

| Part | Model | Source |
|---|---|---|
| PVs | every name in `pvs.READ`, starting values, units, update rates (beam-rate PVs per shot with its pulse ID; TCAV readbacks 30 Hz; subbooster setpoints posted every ~4 s and 0.3–1.2 s after a knob turn; LI14 4/5 swinging with the energy feedback) | srv01 checks 11-05 (`check_pvs`) and 11-27 (`to_srv01/v2_pv_check*.py`); `pv_values.json` |
| Writes | the two PREQs over CA (put with completion); the L2 multiknob as an AIDA-PVA RPC moving LI12–14 | `actuate.py`, `tests/mkb_server.py` |
| Beam | the spacing, drive σz and charge fraction the machine model reads at the beam's L1/L2 phases, at a named machine state; phases = start + gain × written + drift + wander + jumps | the new-frame surrogate (`nf_screen_full.yaml`, the policy's training model) sampled by `build_beam_map.py` into `beam_map.npz`; drift per the handshake (`model.py`) |
| Frames | two energy bands, streaked ±S·z by the TCAV polarity, tilted by a chirp, with the row distortion, dark level, read noise and hot pixels; rendered so the package's analysis reads the model's values back (within ~3 µm) | TEST_15668's frames (`camera.py`, `server.py` calibration) |
| TCAV | the toggler (off 2 s, −90° 4 s, off 2 s, +90° 4 s), the readback dip and phase slew in the off windows | `ryan_loney_xtcav_toggler.py`, TEST_15668 (`tcav.py`) |
| Feedbacks | PREQ (BC11) and the LI12–14 trim, when ops turn them on: they write the setpoints to cancel the drift | `sim.ops` |

The guided notebook's *Beamtime changes (12-01)* part rehearses what the 12-01 ops meeting added: simplex, the watch with the feedbacks on, holds under an L1 PREQ or one-klystron L2 detune (`arm(..., external=["L1"])`), and the crew's `plan.block()` and `plan.hold()`, including a stop.

Not simulated: the policy's hidden machine states beyond the three in the map, losses, the injector, real camera artefacts beyond noise and hot pixels, and anything the package doesn't read.

Limits worth knowing:

- The sim's streak calibration is 800 µm/deg at 20 MV, not the 1136 placeholder in the step tests: at 1136 the synthetic drive bands spread so thin that the deployed noise threshold cut their tails and the analysis couldn't read the model's longer bunches (σz saturated near 90 µm). Readings match the model within about 3 µm in spacing and 4 µm or 8 % in drive σz.
- In fast mode a step takes about 9–10 s of wall time (4 s capture, then the reads, processing and saving), so about 38 s of machine time: inside training's 20–45 s, but the drift moves more per step than at a 20 s cadence.
- Over an hour of machine time the drift can carry the beam into the model's unreadable band (spacing under 60 µm, or the split flipping): holds and refused goals then are the sim working, not failing. `sim.ready(recentre=True)` or `sim.ops("drift", "quiet")` for calmer practice.
- The PREQ and L2 feedbacks are simple: on, they cancel the beam-side drift and overwrite any write. The beam-side drift itself is invisible in the klystron readbacks, as assumed for training.

## Rebuilding the beam map

`build_beam_map.py` runs in the slac-rl environment with twobunch-s2e-rl next to this repo (its trained surrogate and a GPU), and writes `beam_map.npz`; see its docstring.

## Tests

```
pixi run pytest sim/tests
```

The frame test needs no server; the machine test starts one (about a minute).
