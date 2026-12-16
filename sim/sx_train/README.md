# Training a sextupole policy on the night's calibration

`console.ipynb` section 8b can run its return trials with a policy trained on the calibration it just measured (`sx_rl.trained_on()`). This folder is that training: about 10 minutes on one GPU, off the machine, from the calibration file alone.

```
python dayof_train.py --cal calibration_20261217_203000.json --name sx_movers_cal_20261217_203000 --minutes 10
```

It needs `torch` with a GPU and `numpy`, which the repo's pixi environment doesn't have: run it from here with an environment that does. Nothing here reads or writes a PV.

What it does, in order:

1. Reads the calibration (`sextupoles.calibrate()`'s saved file: the response on all 7 axes, its errors, the scan noise).
2. Draws 30,000 simulated machines around it: each entry of the response spread by 1.5 times its error, each column's size changed by a factor of about 1.05 and its direction by about 3 degrees, the true scan noise 1.0 to 1.4 times below the file's.
3. Trains a network from scratch on corrections of those machines until `--minutes` have passed, keeping the best step on a validation set.
4. Exports `export/<name>/`: `policy.json`, `weights.npz`, `grid_prior.npz` (the calibration's response, which `trained_on()` compares with the calibration in the console) and `reference_gridprior.json` (simulated corrections the deploy's `sx_rl.py` must replay).
5. Checks it and prints `PASS` or `FAIL` as its last line:
   - the training's loop (`trials.loop`) gives the same trials as this checkout's `sextupoles.correct()` (`gate.replica_check()`);
   - the exported numpy network matches the torch one, and the reference corrections replay, to 1e-9;
   - on 1,000 fresh simulated machines, the network needs no more scans than least squares on the same response (the 95 % upper bound of the difference below +0.3 scans).

Copy `export/<name>/` into the deploy's `policies/` on the machine side only after a `PASS`.

## What is in the simulation

- `plant.py`: the simulated beam (a response matrix, scan noise from the 12-04 scans, drift, mover errors).
- `fake_deploy.py`: loads `twobunch_deploy/sextupoles.py` from this checkout unchanged, with stand-ins for `actuate` and `session`, so the least-squares arm and the calibration are the deploy's own code. The simulated movers have no cams; on the machine `correct()` keeps any proposer's move inside the cams' room.
- `trials.py`: one trial; `loop()` is `correct()`'s loop written to take a proposer, and must match it (`gate.replica_check()`).
- `policy.py`, `policy_scratch.py`, `train.py`: that loop written again in torch, batched, for training. Each scan is costed where it was taken, so the move back to the best point at the end (no scan) isn't in it, and the loop check doesn't cover this copy: the gate, which runs `trials.loop`, is what judges a trained network. `dayof_lib.py`: the machines drawn around a calibration.
- `export_scratch.py`, `export_policy.py`, `make_reference.py`, `export/sx_rl_policy.py`: the export and its reference corrections.
- `gate.py`, `library.py`, `policy_joint.py`: the gate on a grid of model responses (`gate.py` has the loop check; `train.py` and `common.py` import the other two).
- `inputs/`: the 12-04 scans' noise table and feature columns, and the grid of model responses.

`runs/`, `logs/` and `export/*/` are outputs and are not tracked.
