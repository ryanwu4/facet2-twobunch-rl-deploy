"""Every PV the package may read, and the few it may write (v2), as literal strings.

PV names appear nowhere else in the package or the notebook (tests/test_read_only.py checks), so each
stage's PR shows exactly which PVs it adds. Only actuate.py writes, and only what WRITE lists.
"""

# The RAW plugin's array: the camera driver's output (port PS107) with no plugin in between, the same arrays
# the DAQ's HDF5 plugin saves (the first camera test read Image:ArrayData, which goes through the ROI plugin)
CAMERA = "CAMR:LI20:107:RAW:ArrayData"

# DTOTR2 camera readbacks, read before each capture. The part after the last colon is the key
# machine.camera_settings() returns; for the first ten it is also the DAQ metadata's (metadata.DTOTR2) and
# screen.TRAINED's.
CAMERA_SETTINGS = {
    "CAMR:LI20:107:MinX_RBV": "camera ROI: first sensor column",
    "CAMR:LI20:107:MinY_RBV": "camera ROI: first sensor row",
    "CAMR:LI20:107:SizeX_RBV": "camera ROI: number of columns",
    "CAMR:LI20:107:SizeY_RBV": "camera ROI: number of rows",
    "CAMR:LI20:107:X_ORIENT": "display orientation: Negative flips the columns",
    "CAMR:LI20:107:Y_ORIENT": "display orientation: Negative flips the rows",
    "CAMR:LI20:107:IS_ROTATED": "display orientation: 1 transposes",
    "CAMR:LI20:107:AcquireTime_RBV": "exposure (s)",
    "CAMR:LI20:107:Gain_RBV": "gain",
    "CAMR:LI20:107:RESOLUTION": "pixel size (um)",
    "CAMR:LI20:107:ReverseX_RBV": "driver: Yes flips the columns",
    "CAMR:LI20:107:ReverseY_RBV": "driver: Yes flips the rows",
    "CAMR:LI20:107:ArraySizeX_RBV": "driver output: number of columns, after binning",
    "CAMR:LI20:107:ArraySizeY_RBV": "driver output: number of rows, after binning",
    "CAMR:LI20:107:RAW:NDArrayPort_RBV": "port the camera array comes from (PS107: the driver)",
    "CAMR:LI20:107:RAW:ArraySize0_RBV": "camera array: number of columns (the fast axis)",
    "CAMR:LI20:107:RAW:ArraySize1_RBV": "camera array: number of rows",
}

# The XTCAV's amplitude (MV) and phase (deg at 11.424 GHz) readbacks, read with every frame and matched to it by
# pulse ID. The DAQ's names (BSA_List_S20). On srv01 (11-02, by hand) they update every 12 pulse IDs (30 Hz),
# timestamped with the pulse: every camera frame (10 Hz) has its own.
TCAV_AMPLITUDE = "TCAV:LI20:2400:A"
TCAV_PHASE = "TCAV:LI20:2400:P"

# L1: the LI11 klystrons 11 and 21. Monitored during each step's capture. FAST_PACTBR and FAST_AACTBR are the
# phase and amplitude readbacks the DAQ records as FB:FAST_PACT and FB:FAST_AACT: BSA PVs, read at beam rate with the
# event definition's name (BR) appended (Zack, 11-05). On srv01 (11-05, by hand) they updated once per shot, with the
# shot's pulse ID. PREQ is the absolute phase setpoint ops move L1 with; a feedback writes the same value to both
# (Zack, 10-16), at 5 Hz on srv01 whatever the beam rate (11-05). It is in no DAQ. SSSB_PDES is the DAQ's subbooster
# phase setpoint (nonBSA_List_LINAC_SBST; -18.03 deg).
L1 = {
    "KLYS:LI11:11:FB:FAST_PACTBR": "L1 klystron 11 phase readback, deg",
    "KLYS:LI11:21:FB:FAST_PACTBR": "L1 klystron 21 phase readback, deg",
    "KLYS:LI11:11:FB:FAST_AACTBR": "L1 klystron 11 amplitude readback, norm",
    "KLYS:LI11:21:FB:FAST_AACTBR": "L1 klystron 21 amplitude readback, norm",
    "KLYS:LI11:11:PREQ": "L1 klystron 11 phase setpoint, deg",
    "KLYS:LI11:21:PREQ": "L1 klystron 21 phase setpoint, deg",
    "KLYS:LI11:11:SSSB_PDES": "L1 klystron 11 subbooster phase setpoint, deg",
    "KLYS:LI11:21:SSSB_PDES": "L1 klystron 21 subbooster phase setpoint, deg",
}

# L2: the subbooster phase setpoints of sectors 11-14, and their phase readbacks. The L2 multiknob moves LI12-14's
# 1:1 (DAQ, 10-16). LI11's phases L2's klystrons 4-8 (F2_live_model) and the multiknob doesn't move it (0 throughout
# TEST_15668). Monitored during each step's capture. The DAQ's nonBSA names (nonBSA_List_LINAC_SBST).
L2 = {
    "LI11:SBST:1:PDES": "LI11 subbooster phase setpoint, deg",
    "LI12:SBST:1:PDES": "LI12 subbooster phase setpoint, deg",
    "LI13:SBST:1:PDES": "LI13 subbooster phase setpoint, deg",
    "LI14:SBST:1:PDES": "LI14 subbooster phase setpoint, deg",
    "LI11:SBST:1:PHAS": "LI11 subbooster phase readback, deg",
    "LI12:SBST:1:PHAS": "LI12 subbooster phase readback, deg",
    "LI13:SBST:1:PHAS": "LI13 subbooster phase readback, deg",
    "LI14:SBST:1:PHAS": "LI14 subbooster phase readback, deg",
}

# Bunch length: the raw signals of the four bunch-length monitors, which the DAQ records as BSA PVs (BSA_List_S10,
# S11, S14 and S20, as BLEN:...:BRAW), read at beam rate like the L1 readbacks. Monitored during each step's capture.
# Their absolute counts aren't comparable across sessions, only their changes within one.
BLEN = {
    "BLEN:IN10:596:BRAWBR": "injector bunch length monitor, raw",
    "BLEN:LI11:359:BRAWBR": "BC11 bunch length monitor, raw",
    "BLEN:LI14:888:BRAWBR": "BC14 bunch length monitor, raw",
    "BLEN:LI20:3014:BRAWBR": "sector 20 bunch length monitor, raw",
}

# Drift monitors, monitored during each step's capture. F2_live_model's estimates for L2 and L3 of the energy gain
# and chirp (MeV) and the fudge (design gain over the klystrons' sum), and its heartbeat: on srv01 (11-04, by hand)
# L2's changed about once a second and L3's not in a minute. The LI14 klystron pair whose phase setpoints moved by
# about 1 deg at 0.7 Hz (11-04), with the readbacks the E331 DAQ records for it (nonBSA_List_LINAC_L2KLYS).
DRIFT = {
    "SIOC:SYS1:ML02:AO922": "F2_live_model L2 energy gain, MeV",
    "SIOC:SYS1:ML02:AO926": "F2_live_model L2 chirp, MeV",
    "SIOC:SYS1:ML02:AO930": "F2_live_model L2 fudge",
    "SIOC:SYS1:ML02:AO923": "F2_live_model L3 energy gain, MeV",
    "SIOC:SYS1:ML02:AO927": "F2_live_model L3 chirp, MeV",
    "SIOC:SYS1:ML02:AO931": "F2_live_model L3 fudge",
    "PHYS:SYS1:1:MODEL_SERVER": "F2_live_model heartbeat",
    "LI14:KLYS:41:PDES": "LI14 klystron 4 phase setpoint, deg",
    "LI14:KLYS:41:PHAS": "LI14 klystron 4 phase readback, deg",
    "LI14:KLYS:41:ADES": "LI14 klystron 4 amplitude setpoint",
    "LI14:KLYS:41:AMPL": "LI14 klystron 4 amplitude readback",
    "LI14:KLYS:51:PDES": "LI14 klystron 5 phase setpoint, deg",
    "LI14:KLYS:51:PHAS": "LI14 klystron 5 phase readback, deg",
    "LI14:KLYS:51:ADES": "LI14 klystron 5 amplitude setpoint",
    "LI14:KLYS:51:AMPL": "LI14 klystron 5 amplitude readback",
}

# Beam PVs (Ryan 11-27), monitored during each step's capture beside the drift monitors: the charge (the
# BC11 loss grows with the L1 chirp), the energy at the three dispersive points (whether the energy feedbacks held),
# the injector RF (taken as fixed by the policy) and the laser. Names checked on srv01 at 10 Hz beam on 11-27
# (to_srv01/v2_pv_check.py, data/srv01/pv_check_v2): the BR names update every shot with its pulse ID; the toroids'
# TMIT and TMIT_PC names only at 2 Hz without one, and TORO:LI20:3255 read 0. The injector RF by station: 10-4 is L0B;
# 10-3 is the gun by the phase signal Zack named (ACCL:LI10:31:PHASE_W0CH6), L0A in the 2024 ardml notebook. The
# cavity probes are the RF the beam sees: in the E300 and E331 runs they held to 0.02 deg while the klystron readbacks
# above them moved by degrees (the feedbacks; xtcav-gpsr-tuning stageG_log.md). Each station's other probe channel
# (10-3 W0C0, 10-8 W0C6) read an amplitude near 0 on 11-27 and is left out. Added after a second check (Ryan 11-27,
# to_srv01/v2_pv_check_2.py): the probes, 10-8's klystron, the amplitudes per shot (in place of AMPL, about 1 Hz), the
# sector-20 orbit near the XTCAV and the screen, and the toroids after BC20 and at the IP (on 11-27 the IP's read
# 0.64 nC against 1.65 at 2040). Only EPICS PVs: SLC PVs (through mcc-dmz) can stall a beam-synchronous capture (Ryan).
BEAM = {
    "TORO:IN10:591:TMITBR": "injector toroid, electrons",
    "TORO:LI11:360:TMITBR": "toroid after BC11, electrons",
    "TORO:LI20:2040:TMITBR": "sector 20 toroid, electrons",
    "TORO:LI20:2452:TMITBR": "toroid after BC20, electrons",
    "TORO:LI20:3163:TMITBR": "toroid at the IP, electrons",
    "BPMS:LI11:333:XBR": "BC11 energy BPM x, mm",
    "BPMS:LI14:801:XBR": "BC14 energy BPM x, mm",
    "BPMS:LI20:2445:XBR": "BC20 energy BPM (M11E, design dispersion 120 mm) x, mm",
    **{f"BPMS:LI20:{bpm}:{axis}BR": f"sector 20 BPM {bpm} {axis.lower()}, mm" for bpm in (3156, 3218, 3265, 3315)
       for axis in ("X", "Y")},
    "ACCL:LI10:31:W0C6:FAST_PACTBR": "injector station 10-3 cavity probe phase, deg",
    "ACCL:LI10:31:W0C6:FAST_AACTBR": "injector station 10-3 cavity probe amplitude",
    "ACCL:LI10:41:W0C0:FAST_PACTBR": "L0B (10-4) cavity probe phase, deg",
    "ACCL:LI10:41:W0C0:FAST_AACTBR": "L0B (10-4) cavity probe amplitude",
    "ACCL:LI10:81:W0C0:FAST_PACTBR": "injector station 10-8 cavity probe phase, deg",
    "ACCL:LI10:81:W0C0:FAST_AACTBR": "injector station 10-8 cavity probe amplitude",
    "KLYS:LI10:31:FB:FAST_PACTBR": "injector klystron 10-3 phase readback, deg",
    "KLYS:LI10:31:FB:FAST_AACTBR": "injector klystron 10-3 amplitude readback",
    "KLYS:LI10:31:PDES": "injector klystron 10-3 phase setpoint, deg",
    "KLYS:LI10:41:FB:FAST_PACTBR": "L0B klystron (10-4) phase readback, deg",
    "KLYS:LI10:41:FB:FAST_AACTBR": "L0B klystron (10-4) amplitude readback",
    "KLYS:LI10:41:PDES": "L0B klystron (10-4) phase setpoint, deg",
    "KLYS:LI10:81:FB:FAST_PACTBR": "injector klystron 10-8 phase readback, deg",
    "KLYS:LI10:81:FB:FAST_AACTBR": "injector klystron 10-8 amplitude readback",
    "LASR:LT10:930:PWR": "UV laser power, uJ",
    "PMTR:HT10:950:PWR": "laser heater power meter, mJ",
}

# The BC20 sextupole movers (Ryan 11-27): each mover's x and y setpoint, which Zack's F2_sextupoles GUI
# writes, and its potentiometer readback, which tracked the setpoint to 0.04 mm on 11-27 (the LVDT readbacks, AO5x2
# and AO5x7, sat up to 0.6 mm from it). Soft PVs on facet-daemon1, mm; their records' DESC name each magnet by its
# supply.
MOVERS = {
    "SIOC:SYS1:ML00:AO551": "S1EL (2145) mover x setpoint, mm",
    "SIOC:SYS1:ML00:AO553": "S1EL (2145) mover x pot readback, mm",
    "SIOC:SYS1:ML00:AO556": "S1EL (2145) mover y setpoint, mm",
    "SIOC:SYS1:ML00:AO558": "S1EL (2145) mover y pot readback, mm",
    "SIOC:SYS1:ML00:AO501": "S2EL (2165) mover x setpoint, mm",
    "SIOC:SYS1:ML00:AO503": "S2EL (2165) mover x pot readback, mm",
    "SIOC:SYS1:ML00:AO506": "S2EL (2165) mover y setpoint, mm",
    "SIOC:SYS1:ML00:AO508": "S2EL (2165) mover y pot readback, mm",
    "SIOC:SYS1:ML00:AO516": "S2ER (2335) mover x setpoint, mm",
    "SIOC:SYS1:ML00:AO518": "S2ER (2335) mover x pot readback, mm",
    "SIOC:SYS1:ML00:AO521": "S2ER (2335) mover y setpoint, mm",
    "SIOC:SYS1:ML00:AO523": "S2ER (2335) mover y pot readback, mm",
    "SIOC:SYS1:ML00:AO566": "S1ER (2365) mover x setpoint, mm",
    "SIOC:SYS1:ML00:AO568": "S1ER (2365) mover x pot readback, mm",
    "SIOC:SYS1:ML00:AO571": "S1ER (2365) mover y setpoint, mm",
    "SIOC:SYS1:ML00:AO573": "S1ER (2365) mover y pot readback, mm",
}

# Slow PVs (Ryan 11-27), read once before each step's capture with the magnets, not monitored during it: the
# movers; the L2 klystrons' amplitude and phase readbacks (SLC, the stations of E331's nonBSA_List_LINAC_L2KLYS but
# LI14 4 and 5, which are drift PVs; a tripped or swapped klystron changes L2's gain and chirp, and on 11-27 12-7 read
# -800 / -10000; LI12:KLYS:61:AMPL didn't answer); the laser's settings; the RF gun's cooling water; BC20's jaw
# collimator. A PV that doesn't answer is recorded as None.
L2_STATIONS = ([("LI11", s) for s in range(4, 9)] + [("LI12", s) for s in range(1, 9)]
               + [("LI13", s) for s in range(1, 9)] + [("LI14", s) for s in (1, 2, 3, 6)])
SLOW = {
    **MOVERS,
    **{f"{sector}:KLYS:{s}1:{q}": f"{sector} klystron {s} {what}" for sector, s in L2_STATIONS
       for q, what in (("AMPL", "amplitude readback"), ("PHAS", "phase readback, deg"))
       if f"{sector}:KLYS:{s}1:{q}" != "LI12:KLYS:61:AMPL"},
    "WPLT:LT10:150:WP_ANGLE": "UV laser waveplate, deg",
    "IRIS:LT10:330:MOTR_ANGLE": "UV laser iris, deg",
    "WPLT:HT10:150:WPA_ANGLE": "laser heater waveplate A, deg",
    "WPLT:HT10:100:WPB_ANGLE": "laser heater waveplate B, deg",
    "WPLT:HT10:950:VHC_ANGLE": "laser heater VHC waveplate, deg",
    "LHDL:HT10:310:LHDL_MOTR": "laser heater delay line, mm",
    "WATR:IN10:1:RFG_CHW_TMP": "RF gun chilled water out, deg F",
    "WATR:IN10:1:RFG_HX_TMP": "RF gun heat exchanger out, deg F",
    "WATR:IN10:1:RFG_SUP_TMP": "RF gun water supply, deg F",
    "COLL:LI20:2085:GETGAP": "BC20 jaw collimator gap, mm",
    "COLL:LI20:2085:GETCENTER": "BC20 jaw collimator centre, mm",
}

# The monitor notebook's plots (monitor.py, 12-02): which of the PVs each step records it draws over the session and
# during holds. The charge at the injector toroid, as the policy's training charge is at the cathode (the S20 toroids read
# 5-12 % lower after BC11's collimation on 05-01).
MONITOR = {"charge": "TORO:IN10:591:TMITBR",
           "BC11 bunch length": "BLEN:LI11:359:BRAWBR",
           "BC14 bunch length": "BLEN:LI14:888:BRAWBR",
           "L1 phase readbacks": ["KLYS:LI11:11:FB:FAST_PACTBR", "KLYS:LI11:21:FB:FAST_PACTBR"],
           "L1 phase setpoints": ["KLYS:LI11:11:PREQ", "KLYS:LI11:21:PREQ"],
           "L2 setpoints": ["LI12:SBST:1:PDES", "LI13:SBST:1:PDES", "LI14:SBST:1:PDES"],
           "L2 klystron phases": [n for n in SLOW if n.split(":")[0] in ("LI12", "LI13", "LI14") and n.endswith("PHAS")]}

# Magnets, read once at the start of each step and by optics_test(): supply readbacks (BACT), under the DAQ's
# names (nonBSA_List_S20Magnets, nonBSA_List_S19).
# - The final-focus and spectrometer quads (kG), named as in F2_live_model's unaliased-elements.csv. The DAQ values
#   bear that map out: each supply is within 0.6% of its magnet's golden strength (twobunch-s2e-rl,
#   xtcav_tier1_configs.py), Q0D and Q2D trimmed 5.6% together.
# - The spectrometer dipole B5D36 (GeV/c), which sets the energy axis on DTOTR2 (xtcav_tier1_configs.py's supply).
# - The final-focus steering correctors and the BC20 chicane sextupoles (S3EL and S3ER are two magnets each), knobs of
#   the two-bunch campaign (sweep_params.py); the sextupoles named as in unaliased-elements.csv.
# - The two LI19 quads that launch into BC20.
MAGNETS = {
    "LI20:LGPS:3011:BACT": "Q5FF supply, kG",
    "LI20:LGPS:3311:BACT": "Q4FF supply, kG",
    "LI20:LGPS:3151:BACT": "Q3FF supply, kG",
    "LI20:LGPS:1910:BACT": "Q2FF supply, kG",
    "LI20:LGPS:3204:BACT": "Q1FF supply, kG",
    "LI20:LGPS:3031:BACT": "Q0FF supply, kG",
    "LI20:LGPS:3141:BACT": "Q0D supply, kG",
    "LI20:LGPS:3261:BACT": "Q1D supply, kG",
    "LI20:LGPS:3091:BACT": "Q2D supply, kG",
    "LI20:LGPS:3330:BACT": "B5D36 supply (about 10.0; its IOC's unit is Kgauss, twobunch-s2e-rl reads it as GeV/c)",
    "LI20:XCOR:3026:BACT": "XC1FF corrector",
    "LI20:XCOR:3086:BACT": "XC3FF corrector",
    "LI20:YCOR:3017:BACT": "YC1FF corrector",
    "LI20:YCOR:3057:BACT": "YC2FF corrector",
    "QUAD:LI19:851:BACT": "LI19 quad 851, BC20 launch",
    "QUAD:LI19:871:BACT": "LI19 quad 871, BC20 launch",
    "LI20:LGPS:2145:BACT": "sextupole S1EL supply",
    "LI20:LGPS:2165:BACT": "sextupole S2EL supply",
    "LI20:LGPS:2195:BACT": "sextupoles S3EL supply",
    "LI20:LGPS:2275:BACT": "sextupoles S3ER supply",
    "LI20:LGPS:2335:BACT": "sextupole S2ER supply",
    "LI20:LGPS:2365:BACT": "sextupole S1ER supply",
}
# Each supply's median in TEST_15668. E300_15671 and E300_15673 agree within 0.01%, the correctors within 2e-5
# (tests/test_drift.py).
MAGNETS_IN_DAQ = {
    "LI20:LGPS:3011:BACT": -72.1891,
    "LI20:LGPS:3311:BACT": -81.2477,
    "LI20:LGPS:3151:BACT": 99.2317,
    "LI20:LGPS:1910:BACT": 125.909,
    "LI20:LGPS:3204:BACT": -234.5114,
    "LI20:LGPS:3031:BACT": 125.983,
    "LI20:LGPS:3141:BACT": -115.825,
    "LI20:LGPS:3261:BACT": 180.6918,
    "LI20:LGPS:3091:BACT": -115.8243,
    "LI20:LGPS:3330:BACT": 10.000571,
    "LI20:XCOR:3026:BACT": 0.072774,
    "LI20:XCOR:3086:BACT": 0.021586,
    "LI20:YCOR:3017:BACT": 0.0849,
    "LI20:YCOR:3057:BACT": -0.039703,
    "QUAD:LI19:851:BACT": -63.763686,
    "QUAD:LI19:871:BACT": 42.499735,
    "LI20:LGPS:2145:BACT": 1400.0248,
    "LI20:LGPS:2165:BACT": -3199.927,
    "LI20:LGPS:2195:BACT": -1150.0273,
    "LI20:LGPS:2275:BACT": -1149.9828,
    "LI20:LGPS:2335:BACT": -3196.3857,
    "LI20:LGPS:2365:BACT": 1399.9952,
}

# v2 writes, the only ones actuate.py makes. L1: both phase setpoints, absolute, the same delta to each, as ops
# move L1. L2: the phase multiknob, a delta, through the AIDA-PVA service ops' multiknob wrapper calls. It moves
# the LI12-14 subbooster phase setpoints 1:1 (DAQ, 10-16), which is what the readback check reads.
L1_SETPOINTS = ["KLYS:LI11:11:PREQ", "KLYS:LI11:21:PREQ"]
MULTIKNOB_SERVICE = "MKB:VAL"
MULTIKNOB = "l2_phase"                  # its name as ops pass it to the wrapper, which sends it as is (Zack, 11-06)
MULTIKNOB_MOVES = ["LI12:SBST:1:PDES", "LI13:SBST:1:PDES", "LI14:SBST:1:PDES"]
# Per kind: the largest single write at a step setting of 1 (one policy action, deg) and the default net move allowed
# per armed session (deg): the trained maximum, 3 / 4 deg, the holds' budget on 12-03/04, "safe and comfortable"
# (Ryan 12-14; 1 / 1.5 before). arm() takes the session's budget and step setting: the largest write is then the step
# here times the setting, which stays within STEP_SCALE (the trained range; 11-26).
WRITE = {"L1": {"step": 0.25, "budget": 3.0}, "L2": {"step": 0.3, "budget": 4.0}}
STEP_SCALE = (0.3, 1.5)

# Sextupole writes (12-17 design), made by actuate.py only. The movers: each axis's setpoint, which Zack's sextupole
# GUI acts on in SERVER mode, and its pot readback (MOVERS above), which a write waits for. The strengths: four of
# the BC20 sextupole supplies, trimmed to a BDES through the AIDA-PVA magnet service as ops' slc_mags.set_magnets
# does (the service takes the names in its own order, LGPS:LI20:NNNN), each checked by its BACT.
MOVER_AXES = {      # axis: (setpoint, pot readback), mm
    "S1EL_x": ("SIOC:SYS1:ML00:AO551", "SIOC:SYS1:ML00:AO553"),
    "S1EL_y": ("SIOC:SYS1:ML00:AO556", "SIOC:SYS1:ML00:AO558"),
    "S2EL_x": ("SIOC:SYS1:ML00:AO501", "SIOC:SYS1:ML00:AO503"),
    "S2EL_y": ("SIOC:SYS1:ML00:AO506", "SIOC:SYS1:ML00:AO508"),
    "S2ER_x": ("SIOC:SYS1:ML00:AO516", "SIOC:SYS1:ML00:AO518"),
    "S2ER_y": ("SIOC:SYS1:ML00:AO521", "SIOC:SYS1:ML00:AO523"),
    "S1ER_x": ("SIOC:SYS1:ML00:AO566", "SIOC:SYS1:ML00:AO568"),
    "S1ER_y": ("SIOC:SYS1:ML00:AO571", "SIOC:SYS1:ML00:AO573"),
}
S2_COMMON = ("S2EL_x", "S2ER_x")    # moved together they change BC20's R56: held fixed unless asked (Ryan 12-14)
STRENGTHS = {       # magnet: (BDES, BACT, the magnet service's name), kG
    "S1EL": ("LI20:LGPS:2145:BDES", "LI20:LGPS:2145:BACT", "LGPS:LI20:2145"),
    "S2EL": ("LI20:LGPS:2165:BDES", "LI20:LGPS:2165:BACT", "LGPS:LI20:2165"),
    "S2ER": ("LI20:LGPS:2335:BDES", "LI20:LGPS:2335:BACT", "LGPS:LI20:2335"),
    "S1ER": ("LI20:LGPS:2365:BDES", "LI20:LGPS:2365:BACT", "LGPS:LI20:2365"),
}
MAGNET_SERVICE = "MAGNETSET:BDES"
# Per kind (Ryan 12-14): the largest change of one axis or magnet in one write, the net change of each from where
# the session armed, and (movers) the absolute setpoint limit, until Zack gives each mover's (the movers reach about
# +-3 mm).
SEXT_WRITE = {"mover": {"step": 0.3, "budget": 1.0, "absolute": 2.0},
              "strength": {"step": 150.0, "budget": 300.0}}

# PV name -> what it is and the stage that added it
READ: dict[str, str] = {
    CAMERA: "DTOTR2 XTCAV camera image, raw flat array",
    **{name: f"DTOTR2 {what}" for name, what in CAMERA_SETTINGS.items()},
    TCAV_AMPLITUDE: "XTCAV amplitude readback, MV",
    TCAV_PHASE: "XTCAV phase readback, deg",
    **{name: f"{what}" for name, what in L1.items()},
    **{name: f"{what}" for name, what in L2.items()},
    **{name: f"{what}" for name, what in {**BLEN, **DRIFT, **MAGNETS}.items()},
    **{name: f"{what}" for name, what in {**BEAM, **SLOW}.items()},
    **{bdes: f"sextupole {magnet} strength setpoint, kG" for magnet, (bdes, _, _) in STRENGTHS.items()},
}
