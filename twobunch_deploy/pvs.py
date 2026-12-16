"""Every PV the package may read, and the few it may write (v2), as literal strings.

PV names appear nowhere else in the package or the notebook (tests/test_read_only.py checks), so each
stage's PR shows exactly which PVs it adds. Only actuate.py writes (what WRITE, MOVER_AXES and STRENGTHS list) and
slicescan.py (the jaws and event definitions in SLICE_WRITE).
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
# The XTCAV's enable (an enum: 0 Disabled, 1 Enabled) and phase setpoint (deg), which Ryan Loney's toggler writes at
# each switch: enable 0 turns the TCAV off for the beam and 1 back on, and the setpoint gives the polarity. Monitored
# during each capture, where their updates time the switches (acquire.switch_tags). Both answered on srv01 on 11-02
# (data/srv01/2026-11-02_S4/tcav_pv_check.txt) and 12-15, on ioc-li20-rf01 like the readbacks.
TCAV_ENABLE = "TCAV:LI20:2400:C_1_TCTL"
TCAV_PHASE_SETPOINT = "TCAV:LI20:2400:PDES"
# The toggler's other writes (12-17), which actuate's toggler makes as Ryan Loney's script does (XTCAV_toggler.py of
# 11-02, his whole file compared 12-15): at each switch one call that takes the klystron off or onto beam code 10 (the
# modulator's triggers; ops' slc_klys.deact / react), then the enable, the two feedback PADs' trigger delays and the
# phase setpoint. The PADs trigger on the accelerate pulse while the TCAV is on and on the standby pulse while it is
# off, so the LLRF settles before the next switch. At rest (the script's exit; read on srv01 on 11-02 and 12-15):
# enable 0, the delays at accelerate, the setpoint +90, the klystron off the beam and the amplitude about 0.02 MV.
TCAV_PAD_DELAYS = ("TCAV:LI20:2400:D_TDES", "TCAV:LI20:2400:K_TDES")
TCAV_DELAYS_ON = (-1161, -682)      # ns: accelerate
TCAV_DELAYS_OFF = (30690, 31300)    # ns: standby (the script's numbers; not yet seen live)
TCAV_KLYSTRON_SERVICE = "KLYS:LI20:41:TACT"         # AIDA-PVA: VALUE 1 / 0 with BEAM 10
TCAV_ON_BEAM = "FCUDKLYS:LI20:4:ONBEAM10.RVAL"      # 0 while the klystron is off the beam (the script's start test)
TCAV_OFF_S, TCAV_ON_S = 2.0, 4.0    # the script's cycle: off, -90, off, +90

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
# collimator; the beam rate and the BC20 energy feedback (12-17: both change for the sextupole block and back after
# it). A PV that doesn't answer is recorded as None.
BEAM_RATE = "EVNT:SYS1:1:BEAMRATE"
BC20_FEEDBACK = "PHYS:SYS1:1:F2LFB_BC20E"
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
    "PSDL:LT10:250:TACT": "UV laser pulse-stacker delay (drive to witness), readback, ps",     # answered 12-14
    "PSDL:LT10:250:TDES": "UV laser pulse-stacker delay, setpoint, ps",                        # (124.5 ps)
    "WATR:IN10:1:RFG_CHW_TMP": "RF gun chilled water out, deg F",
    "WATR:IN10:1:RFG_HX_TMP": "RF gun heat exchanger out, deg F",
    "WATR:IN10:1:RFG_SUP_TMP": "RF gun water supply, deg F",
    "COLL:LI20:2085:GETGAP": "BC20 jaw collimator gap, mm",
    "COLL:LI20:2085:GETCENTER": "BC20 jaw collimator centre, mm",
    BEAM_RATE: "beam rate, Hz",
    BC20_FEEDBACK: "BC20 energy feedback, 0 when off",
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
# The movers' cams (Zack 12-15): the GUI turns a mover's (x, y, roll) setpoint into three cam angles (sext_real2cams.m),
# each an arcsine; when an argument leaves [-1, 1] the cams can't reach the point, and the GUI doesn't move that mover
# and sets its "setpoint OK" flag to 0 (within ~0.35 s). x and y are the setpoints of MOVER_AXES, same origin. At roll 0
# the cams reach |y| <= 1.588 mm and |x| + |y| <= 2.245 mm; a mrad of roll moves the edges by 0.1-0.3 mm. Sergei
# Kladov's port of sext_real2cams.m (slicebpm_sergei tune_common.py, section 1c; actuate.cam_arguments), with
# sext_init.m's constants, mm, the same for all four: cam radius R, lift L (1/16 in), half the cam 2-3 spacing S1, cam 1
# to the cam 2-3 midpoint S2, bore to the cam axis C (vertical) and to the cam 2-3 midpoint A (horizontal), bore to the
# V block B: formula and constants checked against sext_real2cams.m and sext_init.m on srv01 on 12-15. His archive
# check of 11-20: S2ER y +1.10 with x at +1.16 was refused, 0.011 mm past cam 2. The roll setpoints (mrad; set in the
# GUI, usually left alone) and the flags answered on srv01 on 12-15 (DESC "SEXT 2145 Roll setpoint", "SEXT 2145
# setpoint OK", ...; the rolls read 0, the flags 1).
CAM = {"R": 31.0, "L": 1.5875, "S1": 34.925, "S2": 290.5, "C": 282.0416, "A": 139.6238}
CAM["B"] = CAM["C"] + CAM["S1"] - 2 ** 0.5 * CAM["R"]
MOVER_ROLL = {"S1EL": "SIOC:SYS1:ML00:AO561", "S2EL": "SIOC:SYS1:ML00:AO511", "S2ER": "SIOC:SYS1:ML00:AO526",
              "S1ER": "SIOC:SYS1:ML00:AO576"}
MOVER_OK = {"S1EL": "SIOC:SYS1:ML00:AO531", "S2EL": "SIOC:SYS1:ML00:AO532", "S2ER": "SIOC:SYS1:ML00:AO533",
            "S1ER": "SIOC:SYS1:ML00:AO534"}
STRENGTHS = {       # magnet: (BDES, BACT, the magnet service's name), kG
    "S1EL": ("LI20:LGPS:2145:BDES", "LI20:LGPS:2145:BACT", "LGPS:LI20:2145"),
    "S2EL": ("LI20:LGPS:2165:BDES", "LI20:LGPS:2165:BACT", "LGPS:LI20:2165"),
    "S2ER": ("LI20:LGPS:2335:BDES", "LI20:LGPS:2335:BACT", "LGPS:LI20:2335"),
    "S1ER": ("LI20:LGPS:2365:BDES", "LI20:LGPS:2365:BACT", "LGPS:LI20:2365"),
}
MAGNET_SERVICE = "MAGNETSET:BDES"
# Per kind (Ryan 12-14): the largest change of one axis or magnet in one write, the net change of each from where
# the session armed, and (movers) the absolute setpoint limit, until Zack gives each mover's (the movers reach about
# +-3 mm). Movers' reach: the cam lift (mm) the procedures keep in hand from the cams' edges (sextupoles' bounds and
# calibration); a write is checked against the exact edge, so a point on a planned edge is always accepted (Sergei's
# layering too).
SEXT_WRITE = {"mover": {"step": 0.3, "budget": 1.0, "absolute": 2.0, "reach": 0.05},
              "strength": {"step": 150.0, "budget": 300.0}}

# PV name -> what it is and the stage that added it
READ: dict[str, str] = {
    CAMERA: "DTOTR2 XTCAV camera image, raw flat array",
    **{name: f"DTOTR2 {what}" for name, what in CAMERA_SETTINGS.items()},
    TCAV_AMPLITUDE: "XTCAV amplitude readback, MV",
    TCAV_PHASE: "XTCAV phase readback, deg",
    TCAV_ENABLE: "XTCAV enable (0 Disabled, 1 Enabled), written by the toggler",
    TCAV_PHASE_SETPOINT: "XTCAV phase setpoint, deg, written by the toggler",
    **{name: f"{what}" for name, what in L1.items()},
    **{name: f"{what}" for name, what in L2.items()},
    **{name: f"{what}" for name, what in {**BLEN, **DRIFT, **MAGNETS}.items()},
    **{name: f"{what}" for name, what in {**BEAM, **SLOW}.items()},
    **{bdes: f"sextupole {magnet} strength setpoint, kG" for magnet, (bdes, _, _) in STRENGTHS.items()},
    **{roll: f"sextupole {magnet} mover roll setpoint, mrad" for magnet, roll in MOVER_ROLL.items()},
    **{ok: f"sextupole {magnet} mover setpoint OK (0: the GUI refused one)" for magnet, ok in MOVER_OK.items()},
}


# Slice-BPM scans (12-17), slicescan.py: the jaw sweep, its BSA event definition and the signals it records. The names
# are those Yiheng Ye's code read and wrote on srv01 on 12-04 (slicebpm2027_1204); the others answered on srv01 on 12-14
# (to_srv01/sextupole_pv_check.py) but toroid 2452's. A scan records None for any that doesn't answer.
# The BC20 collimator jaws, left 2085 and right 2086: their motor records' setpoint, readback, moving flag and speed.
JAWS = {side: {field: f"COLL:LI20:{n}:MOTR.{field}" for field in ("VAL", "RBV", "MOVN", "VELO")}
        for side, n in (("left", 2085), ("right", 2086))}
# BSA event definitions, the slots Yiheng's bsa.py looks for a free one in: the name a user reserves one with (empty when
# free), the pulses averaged per measurement, the measurements to take, on (1) / off (0), and the measurements taken.
EDEF_SLOTS = range(1, 12)
EDEF = {n: {field: f"EDEF:SYS1:{n}:{field}" for field in ("NAME", "AVGCNT", "MEASCNT", "CTRL", "CNT")}
        for n in EDEF_SLOTS}
# Recorded shot by shot, each from its BSA history buffer <name>HST<slot>: the BPMs his analysis uses (his BPM_PVS, in
# its order), then the charge of each shot at the injector and in sector 20 and its pulse ID and time (names from the
# LCLS BSA convention, as SLAC's edef package reads pulse IDs).
SLICE_BPMS = {f"BPMS:LI20:{bpm}:{q}": f"BPM {bpm} {what}" for bpm in (3156, 3218, 2445)
              for q, what in (("X", "x, mm"), ("Y", "y, mm"), ("TMIT", "charge, electrons"))}
SLICE_SHOTS = {
    "TORO:IN10:591:TMIT": "injector toroid, electrons",
    "TORO:LI20:2040:TMIT": "sector 20 toroid, electrons",
    "TORO:LI20:2452:TMIT": "toroid after BC20, electrons (none of its PVs answered on 12-14: recorded as None)",
    "PATT:SYS1:1:PULSEID": "pulse ID",
    "PATT:SYS1:1:SEC": "time stamp, seconds past the EPICS epoch",
    "PATT:SYS1:1:NSEC": "time stamp, nanoseconds",
}
HISTORY = {n: {name: f"{name}HST{n}" for name in [*SLICE_BPMS, *SLICE_SHOTS]} for n in EDEF_SLOTS}
# Checked before each scan (Yiheng's preflight_check; the TCAV's amplitude is TCAV_AMPLITUDE): BEAM_RATE and
# BC20_FEEDBACK, defined with SLOW
# The BC20 sextupoles' supplies (S3EL and S3ER are two magnets each), named as in MAGNETS, and Q0D's
SEXTUPOLES = {"S1EL": "LI20:LGPS:2145", "S2EL": "LI20:LGPS:2165", "S3EL": "LI20:LGPS:2195", "S3ER": "LI20:LGPS:2275",
              "S2ER": "LI20:LGPS:2335", "S1ER": "LI20:LGPS:2365"}
SEXTUPOLE_BDES = {name: f"{supply}:BDES" for name, supply in SEXTUPOLES.items()}
SEXTUPOLE_BACT = {name: f"{supply}:BACT" for name, supply in SEXTUPOLES.items()}    # in MAGNETS
Q0D = "LI20:LGPS:3141:BACT"             # in MAGNETS: the analysis's transport from BPM 3156 to 3218 needs it
Q0D_BDES = "LI20:LGPS:3141:BDES"
# Read once before each scan, never during it: the movers (MOVERS), the magnets (MAGNETS: Q0D, the final-focus quads
# and correctors, the LI19 quads, the sextupoles' BACTs), L1's and L2's setpoints (SLICE_SETPOINTS), these, and one
# value of each PV a step records (slicescan.read_slow).
SLICE_SLOW = {
    Q0D_BDES: "Q0D supply setpoint, kG",
    **{SEXTUPOLE_BDES[name]: f"sextupole {name} supply setpoint" for name in SEXTUPOLES},     # answered 12-14
    "BPMS:LI20:2147:TMIT57": "BPM 2147 charge, Sergei Kladov's loss signal",                  # answered 12-14
}
SLICE_SETPOINTS = [*L1_SETPOINTS, *(n for n in L2 if n.endswith("PDES"))]
# To read once before each scan when their names are confirmed (sextupole_pv_check.py): the BC20 quads, Q6E, the BC20
# bend energy and the TCAV toggler's state.
SLICE_SLOW_LATER: dict[str, str] = {}
# The only PVs slicescan.py writes: the jaws' setpoints and speeds, and the event definitions' control PVs.
SLICE_WRITE = [*(JAWS[side][field] for side in JAWS for field in ("VAL", "VELO")),
               *(EDEF[n][field] for n in EDEF_SLOTS for field in ("NAME", "AVGCNT", "MEASCNT", "CTRL"))]
# This section's names, all added to READ
SLICE_READ = {
    **{JAWS[side][field]: f"BC20 {side} jaw {what}" for side in JAWS for field, what in
       (("VAL", "setpoint, mm"), ("RBV", "readback, mm"), ("MOVN", "moving (1)"), ("VELO", "speed, mm/s"))},
    **{EDEF[n][field]: f"BSA event definition {n} {what}"
       for n in EDEF_SLOTS for field, what in (("NAME", "name"), ("AVGCNT", "pulses averaged"),
                                               ("MEASCNT", "measurements to take"), ("CTRL", "on / off"),
                                               ("CNT", "measurements taken"))},
    **{HISTORY[n][name]: f"BSA history, event definition {n}: {({**SLICE_BPMS, **SLICE_SHOTS})[name]}"
       for n in EDEF_SLOTS for name in HISTORY[n]},
    BEAM_RATE: "beam rate, Hz",
    BC20_FEEDBACK: "BC20 energy feedback, 0 when off",
    **SLICE_SLOW,
}
READ.update(SLICE_READ)
READ.update({TCAV_PAD_DELAYS[0]: "XTCAV feedback PAD trigger delay, ns", TCAV_PAD_DELAYS[1]: "XTCAV diagnostic PAD "
             "trigger delay, ns", TCAV_ON_BEAM: "XTCAV klystron on beam code 10 (0: no)"})
