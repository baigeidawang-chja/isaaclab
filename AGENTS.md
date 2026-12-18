# AGENTS.md

## Project overview

This repository is an Ubuntu-based wheeled-robot control research project built on NVIDIA Isaac Lab.

The active research line is **Cobra Flex proprioceptive local terrain
adaptation and motion/task recovery for industrial pump-room patrol**.
Local low traction remains a research condition, not the entire objective.
Car4WD, Ackermann MPC, and PPO experiments
remain historical baselines, not the current vehicle or default algorithm.

The project studies command following, low-traction locomotion, proprioceptive state estimation, failure prediction, and protective control for a wheeled robot.

The reinforcement-learning algorithm is **not fixed to DreamerV3**.

Different research stages may use different algorithms or training stacks, including:

- skrl PPO
- recurrent PPO variants
- DreamerV3
- other reinforcement-learning or model-based methods when explicitly required

Do not assume that DreamerV3 is the default algorithm for the repository.

***

## Current phase: 4F-2A-R2 completed; STOP for external review (2026-12-18)

The single-session isolated simulation authorization is over. The selected
M3 seed 42 (supervised GRU, 1500 steps, five correction rounds) achieved
M+C in P01, P06, delayed R2 and the known five-tick interruption. P01/P06
restarts replicated the same histories. Frozen combinations: M3 10/12,
T53 11/12; seeds 43/44 both failed unperturbed P06. Two single-endpoint
wheel exceedances remain failures. No original S pass, independent new
entry, hardware validation, generalization or validated position hold.
Preserve all archives and rejections. See
agent/experiments/2026-12-18_cobra_flex_4F2AR2.md. No new simulation,
fitting, reverse permission, 4F-2B, opening external tests, real bus,
restoring old navigation, commit or push without new authorization.

## Historical phase: 4F-2A-R completed; STOP for external review (2026-12-17)

Only isolated simulations were authorized. This authorization has ended.
One supervised recovery GRU, 500 updates, no correction. Six successful
physics batches (37 vehicle trajectories). P01 and its delayed R2 view
passed the new movement gate, not strict continuous load/active reversal.
P06 and five-packet override failed. No advantage over timers or counting
established. Preserve all failures and the original 4F-2A gate unchanged.
See agent/experiments/2026-12-17_cobra_flex_4F2AR.md. Do not restart
simulation, reverse, train, tune on migration cases, enter 4F-2B, enable
hardware or blind tests, commit or push without new authorization.

## Historical phase: 4F-2A physical gate failed (2026-12-17)

Single-session isolated reverse authorization has ended. P01 continuous
handoff and negative T=11 verified. 51 nonzero branches, 42 exclusive
clearances, 23 confirmations, no uninterrupted holds. No usable demonstration:
no recovery fit, checkpoint, correction, R2/P06 recovery or blind testing.
Keep HU-Robust frozen and old scoring intact. Do not start additional
physics, training, 4F-2B, hardware, commit or push without fresh approval.
See agent/experiments/2026-12-17_cobra_flex_4F2A.md.

## Historical phase: 4F-1R7 completed (2026-12-17)

One supervised HU-Robust fit, nine communication views of the original
demonstration, 300 full-batch updates. Exactly two Isaac Sim starts (37
development and 17 held-combination slots). Keep HU-Robust as the straight
development candidate and HU-300 as frozen reference. R1/R2 each produced
600 autonomous brake packets; R1 still had eight hold interruptions. R3+
clearance remained 3.836 mm. C1 re-drove at 7.05 s, then re-braked without
rear entry. Task denied one proposal but did not fix wheel-end holding.
No full physical qualification or general robustness. P01 is an offline
replay index, not a restart state or movement permission. No further runs,
training, reverse, release, 4F-2, hardware, commit or push without explicit
authorization. See agent/experiments/2026-12-17_cobra_flex_4F1R7.md.

## Historical phase: 4F-1R6 completed (2026-12-17)

Retain HU-300 as a straight-line development candidate only. Three simulator
launches (12 nominal, 60 perturbation, 3 contact slots), 289 tests passed.
Both H-300 and HU-300 continued exactly 100 AdamW updates and autonomously
sustained the nominal 600 packets, not blind validation or position hold.
H-300 had 15 false requests on O080-Pulse. HU-200 mission replay blocked
two nominal re-drives. HU-300 re-drove on R1/R2; R3+ and R3- continuous
zeros still had six interruptions each. No full three-road physical pairing.
No safety certification or learned release. Only proposed priority: wheel-end
holding under uninterrupted zero commands. No extra runs, changes, training,
4F-2, reverse, hardware, commit or push without new approval.
See agent/experiments/2026-12-17_cobra_flex_4F1R6.md.
Earlier stage authorizations and pauses below are historical only.

## Historical 4F-1R5 completed (2026-12-17)

Two launches, 12 new development traces, 281 tests passed. One offline fit
per input variant. Neither pure policy sustained 30 s. R5-HU had no positive
mission false requests on D/O080, sent at 6.85 s, confirmed at 9.031 s and
passed the short window (28.716 mm). It resumed at 27.35 s and crossed at
27.7585 s. HU-Z passed both behavioral windows via external continuation;
this is NOT autonomous protection or position hold. R4-Seq-Task prevented
75 forward packets through verified mission arbitration, reusing Seq-Z
physics. Its 31 wheel interruptions remain. No qualified full pairs, no
blind tests. Preserve the archives, failure logs and R4-Seq reference.
See agent/experiments/2026-12-17_cobra_flex_4F1R5.md. Proposed HU mission
authority check is not authorized. No more physics, training, 4F-2, hardware,
commit or push without explicit new approval.

## Historical 4F-1R4 completed (2026-12-17)

Five simulator launches, 14 new development traces, 266 passing tests.
R4-Seq achieved autonomous short-window behavior on the original three
routes, not full protection. At the 6.45 s send the first stop confirmed
at 9.024 s; both actor and Z broke wheel tolerance at 12.5895 s before
the actor resumed at 13.30 s. The rear crossed at 13.805 s. No qualified
rescue demonstration, so Corr was not trained. Weight and Long failed;
full contact and pairing 0/3 for Seq; zero blind tests. Preserve the seals
and all failures. See agent/experiments/2026-12-17_cobra_flex_4F1R4.md.
Only proposed priority: timing versus physical wheel holding at continuous
zero command. No further training, physics, 4F-2, commit or push without
new authorization.

## Historical 4F-1R3 completed (2026-12-17)

Three physics launches, 18 new development trajectories, 256 tests. R3-Dense
passed D/O080 behavior but sent only one initial zero packet at 6.45 s on
O070, resumed at 6.50 s and crossed at 7.795 s without confirming a stop.
The only additional ablation (R3-Mask) produced identical physical records.
External Z and TwoPacket are diagnostics only. Contact and strict pairing
0/3; blind runs 0. Preserve the seals, failures and original R2 records.
See agent/experiments/2026-12-17_cobra_flex_4F1R3.md. No more simulations,
training, recovery, 4F-2, deployment, commit or push without new authorization.

## Historical 4F-1R2 completed (2026-12-17)

Five simulator launches, 26 new development traces. M11: D and O080 clean;
O070 requested 6.40 s, sent zero 6.45 s, resumed 6.75 s and crossed at
7.6035 s. Same-send external Z passed only the short hold. Contact and
paired qualification 0/3, no blind evaluation. Keep failures and seals.
See agent/experiments/2026-12-17_cobra_flex_4F1R2.md. No further runs,
training, recovery, 4F-2, deployment, commit or push without authorization.

## Historical 4F-1R completed (2026-12-17)

CF-HC requested at 5.95 s and sent zero at 6.00 s on O070, but released
and crossed the entry. The externally held reference also broke tolerance.
No D/O080 requests; primary physical/contact pair qualification 0/3; no
blind tests. Native PPO did not establish protection. See
agent/experiments/2026-12-17_cobra_flex_4F1R.md and the 20261217_142739_4F1R
review bundle. Preserve the sealed records including audit_01. No further
physics, training, C4, 4F-2, hardware, commit or push without authorization.

## Historical 4F-1 reviewed locally (2026-12-17)

Frozen corrected H+42, H and S: zero stop requests, including O070. Primary
contact gate 3/21, paired qualification 0/21, blind tests 0. Rule M10 triggered
early but broke hold 11 times. No learned protection and no 4F-2 physics:
recovery gate failed. See NIGHT_STATUS.md and agent/experiments/2026-12-17_cobra_flex_4F1_overnight.md.
Use only the 050151_4F1_reset revision for learned results. Prior seven training
series quarantined: the asset parent pose is not the physical root link reset
pose. Do not use earlier training checkpoints as matched evidence. No more
training, recovery, physical runs, hardware, commit or push without authorization.

### Historical overnight scope

User authorized a single supervised overnight run at main@11fa9a6, replacing
only the historical 4F-0 stop and count. See NIGHT_STATUS.md and the sealed
protocol at cobra_flex_risk_night/20261217_001004_4F1. Resume verified stages
only through run_cobra_night.py. Use 4F-0 physics unchanged, 23 sensor features
only, no time or command input. H+ seed 42 exclusively gates any physical
recovery. O075 stress only, no blind trials. No hardware, commit or push.
Stop at the end of this protocol. Historical gates follow.

## Historical Cobra 4F-0

59 conditions completed, H/S each 24 updates, 225 tests passed. No autonomous
stop request on O070, no H false stop on either passable development case.
Only four clock interventions held with clearance; no reliable deadline.
All B1 contact gates failed. No new work or training without authorization.

2026-12-16 user authorization at main@a518674 supersedes the 4E-1R stop
only for this study. No new scenes, tuning, probing, retreat, deployment,
holdout use, extra training, commit or push. The navigation layer may use
position. H and S use only received encoder/IMU histories and relative
quality metadata; never feed navigation, sent commands, absolute clocks,
geometry, current or paired data into either network. O070 requires an
autonomous timely request, actual braking, positive rear clearance and
uninterrupted confirmed hold. Neither natural arrest, scheduled sends nor
H-Z latching count as learned protection. D/O080 must pass without false
requests. Preserve the original contact and dry gates separately.
See agent/experiments/2026-12-16_cobra_flex_risk_stop.md. Stop for review
after the fixed 59 conditions and two 24-update budgets.

## Historical Cobra 4E-1R

2026-12-16 at main@d5a5fde. The bounded straight development study replaces
the earlier unexecuted 4E-1 proposal. All 26 O070 conditions were observed
for 75 s without a four-wheel exit, including autonomous H4/H2/S4, projections,
early/late permission controls and truth-aided T. No conditional swap triggered.
Keep contact failures: O070-B1 has 149999/150000 supported steps, D-B1 also
fails. Do not expand rescue training, retune, add scenarios, open holdouts,
run further physics, commit or push. No controller or hardware validation
claim. Traditional controls are contrasts only, never policy labels.
See agent/experiments/2026-12-16_cobra_flex_wheel_coordination.md.

## Historical Cobra 4E-0

2026-12-16 at main@53b645e. The user authorized only the 16 critical-passage
development cases. Keep the 3C-1 linear envelope, kp_x2, clock and all gates.
Dry H fixed the switch at 7.450 s. All 16 ran; one interrupted O070 batch
was archived and restarted from reset. Eight exited, five were censored at
75 s, three O075 step cases left the deck laterally (partial evaluation).
Only D-R and D-W pass condition-level gates. No qualified B1 failure rescued
by R/W with speed recovery. Keep the contact failures and geometry exclusions.
R/W are action contrasts only, never labels or policy rules. No new physics,
training, blind tests, tuning, next stage, commit or push without approval.
See agent/experiments/2026-12-16_cobra_flex_critical_passage.md.

## Historical 4B-4D straight development

2026-12-16 authorization at main@405bf7f supersedes previous waiting clauses
only for the completed straight action study, parallel Gym environment and
one bounded MLP-PPO training and independent replay. Preserve 3C-1 kp_x2
with the original linear torque envelope, 0.5 ms physics, 1 ms servo and
50 ms control. No E-series envelope or turning-model change.

The final terrain adaptation, protective intervention and recovery decisions
must be learned through reinforcement learning. Never give artificial rule
labels, fixed triggers, holds or recovery schedules to the policy. B2/A1-A3
are independent development comparators only. Keep actor and critic causal,
use original task demand for evaluation and preserve contact audit failures.

18/18 conditions completed, 8/18 pass contact, only the V2-A3 pair passes
the dry and low-traction gates together. 32 environments selected locally.
12,288 transitions and three PPO updates, separate checkpoint reload verified.
Replay loses more progress than B1 on all four tasks. No policy qualification
or blind test. See agent/experiments/2026-12-16_cobra_flex_patrol_rl.md.
No further physics, training, tuning, formal evaluation, next node, commit
or push without new authorization.

## Historical 4A-2B second group

2026-12-16 completion: exactly3 new starts, all exit0, E02 read-only. E03/E04/E05
last2s differential ratios87.847/100.003/100.003percent but yaw only8.074/9.616/
9.616percent; all C-class partial stable turning, no qualified normal model.
E04/E05 actual trajectories identical; max request.118102 and submitted.114327Nm,
so added.150 capacity unused. Both contain4 FL forward-command reversal events.
Whole-run contact5.5ms gaps fail; no new case confirms stop/hold. Preserve failures.
Historical218 runs qualified offline:13 S1 runs/11 distinct normal trajectories,
10 basic low-traction pairs,4 pass additional conservative common-prefix audit,
zero independent blind holdouts. Review archives repaired with case_data.
See agent/experiments/2026-12-16_cobra_flex_torque_capacity.md and the separate
straight_data_qualification record. No default actuator adoption, next-node
run, controller, training, commit or push without new authorization.

2026-12-16 authorization at main@8bcfa19a6dce: exactly THREE new physical
starts E03/E04/E05, in order, with candidate T0=.100/.125/.150Nm. Read-only
E02 is .080Nm. Reuse its low-speed constant envelope, full G-L12 clock,
USD, PI/AW/response, .5ms physics/1ms servo/50ms control and dry contact.
The candidate is isolated; baseline.json, original reference_check and all
historical defaults remain unchanged. No low-yaw runs, N01 rerun, smoke,
repeat, tuning, new controller or learning. Also audit historical straight
data offline and repair ignored review archives using case_data, not runs.
Complete evidence, figures, tests and archive; then STOP for external review.
No automatic4A-2C/4A-3/4B or Git commit/push. Capacity values are simulation
sensitivity assumptions, not DDSM400 specifications or calibrated limits.

## Historical4A-2A / first4A-2B completion

2026-12-16 user authorization supersedes the historical waiting clauses ONLY
for seven differential_sensitivity runs: N01/N02 roll +/-1e-5 on G-S00;
N03/N04 physics .25ms on G-L03/L12 with fixed1ms servo; N05 yaw+90deg on
G-L03; E01/E02 candidate low-speed constant .080Nm envelope on G-L03/L12.
Keep complete historical clocks, USD, kp_x2, contact and solver. No extra smoke,
repeats, torque increase, controller or training. Independent candidate only;
historical defaults remain unchanged. Preserve dirty submodules. Finish all
analysis and archive, then STOP for external review; no commit/push or next node.

Completed2026-12-16 at main@d023a5823166: exactly7 starts, all exit0;
816300 formal physics steps,3265200 wheel rows,188 offline tests/zero skips,
21 inspected PNG/vector-PDF figures. Historical13 runs reprocessed read-only.
N01's positive roll was lost in float32/USD initialization: INVALID variable,
not evidence of roll insensitivity. Preserve failure, no eighth run. A recorded
pre-N02 double-quaternion runtime-spawn correction made N02/N05 effective;
source USD and historical defaults remain unchanged. Thus only6 valid variables.
E01/E02 actual outer torque increased but differential tracking remains only
2.897/.689percent and yaw near zero. Full-run contact passes N05 only; half-step
physics increased contact gaps and did not establish convergence. Motion recovery
does not remove PI/torque memory. N03/E01 never confirm stopping: post-confirm
metrics are NA, not zero. No normal-turn calibration or hardware validation.
See agent/experiments/2026-12-16_cobra_flex_differential_sensitivity.md and
agent/results/cobra_flex/20261216_4A2AB_r1/README.md. Do not run further physics,
4A-2Bsecond/4A-2C/4A-3/4B, controllers or training without new authorization.
The .100/.125/.150Nm proposals and correct-positive-roll repeat are plans only.

## Historical4A-1 completion

Thesis: 《基于本体状态反馈的轮式机器人局部地形适应与恢复策略研究》.
Industrial circulating-water pump-room skid-steer patrol. Historical commands
and proprioceptive time-series -> interaction anomaly -> known-demand risk ->
local terrain adaptation and motion/task recovery. Navigation may use external
localization; core anomaly/risk/protection remains proprioceptive and causal.
User authorized13 differential_diagnosis runs: four fixed-base air runs, then
nine ground runs; .15m/s, yaw0/+/-.3/.6/.9/1.2,15s plateau. Freeze4A complete
USD/kp_x2/contact/solver, .5ms physics/1ms servo/50ms control. Read-onlyPI,
system-COM/contact diagnostics, no physics retuning or new controller.
Preserve old dry_turning and all historical failures. Finish4A-1 then STOP;
4A-2/4A-3/4B onward are plans only, including an ideal-localization navigation
feedback contrast. No commit/push. See roadmap v3 and latest experiment record.

Completed2026-12-16: exactly13 physical starts, all exit0;1179100 formal
physics steps and4716400 wheel rows.173 offline tests pass, zero skipped.
Eighteen PNG/vector-PDF figures inspected. Airborne differential tracking
passes; grounded last2s differential ratios are only.533-1.995percent, all
eight turns fail sustained response/stability. All nine full-run contact
gates fail5.5ms gaps, although turn-phase gates pass. Six ground cases lose
strict hold after first confirmation. Do not treat these as qualified normal
turn training data, validated hardware torque limits or reliable holding.
Old/new common prefixes match exactly. A post-run read-only bbox audit fix
includes invisible guide collisions; raw audits/source hashes are preserved,
and no physics was rerun or changed. Report:
agent/experiments/2026-12-16_cobra_flex_differential_diagnosis.md.
STOP here. Candidate model/contact tests are plans only; no4A-2/4A-3/4B
implementation, gain tuning, controller, commit or push without authorization.

## Historical4A completion (2026-12-15)

**Node4A engineering completed; dry moving-turn and contact gates failed. Await review.**
The latest user authorization supersedes conflicting historical goals below.
Research now concerns causal proprioceptive temporal wheel-ground anomaly,
task-demand-conditioned constraint risk, and graded protective responses.
Rear-wheel-before-entry stopping is retained as a historical/special case,
NOT the sole objective. Preserve all3A/3B/3C results and unresolved numeric,
contact, identifiability and holding limitations.
Use `eval_cobra_flex.py --scenario dry_turning --turning-case D30-L`.
Ten registered runs only: .15/.30/.40m/s S/L/R, then identical D30-L repeat.
Same five-body USD/full G01_kp_x2, .5ms physics/1ms servo/50ms control,
single seamless .8/.6/min horizontal plane, nominal mapping track .159m.
Clock-only smoothed90degree references; no yaw feedback/trajectory correction,
low traction, gain/geometry/solver changes, probe, training or protection.
Audit contact separately from motion; failed contact data are not qualified
normal-model training data. Preserve true-Iq invalid and causal feedback age.
New roadmap: `agent/CobraFlex_pump_room_roadmap_v2.md`.
Complete4A and STOP for review; no4B, commit or push.

Completion2026-12-15: exactly10 physical starts, all exit0;479700 formal
physics steps,1918800 wheel rows;158 offline tests pass, zero skipped.
Twenty-five PNG/vector-PDF figures inspected. Straight .15/.30/.40m/s
tracking is good, but all six turns achieve less than .14degree instead of90.
Actual differential wheel speed does not follow the correctly mapped targets;
.40m/s outer wheels additionally saturate about61.6percent of the turn plateau.
All full-run contact audits fail the unchanged2ms gate (longest5.5ms,
initial stationary phase); no qualified normal-turn training data.
Radius/apparent track stay NA. D30-L repeat is byte-identical, technical only.
Read agent/experiments/2026-12-15_cobra_flex_dry_turning.md and its audit bundle.
No new physics/controller changes or4B until external review and authorization.

## Historical development phases

The current active development phase is:

**Cobra 3C-2 remediation and 3C-3 strip-length study completed; await review**

User authorization at main@ecf72a92d96058e61d819c53faff7f2bec8e1a1e supersedes
the historical wait below only for this scope. First regress historical data
and strict P/N/U geometry, then at most ten new starts: L05/L09/L10/L11/L20,
each dry before oil. Reuse the verified2m D/O pair. Frozen .5ms physics,1ms
servo,50ms control,kp_x2,USD,8percent,.10/.08,V2 clock-only commands.
Independent short-strip gates do not require1s common wheel occupancy.
Retain contact audit failures. No retries/smoke/brakes/probes/controllers,
training,node4,Git commit or push. Stop after3C3 for external review.
Current output: cobra_flex_strip_length/20261215_3C3_r1.

Completed exactly ten new starts (all exit0) plus two verified2m reuses.
146 offline tests pass with real CSV tests enabled, zero skipped;18 PNG/PDF
figures individually inspected. Read the strip_length experiment record and
agent/results/cobra_flex/20261215_3C3_r1. All five short-oil tasks pass without
confirmed deficit, but ALL matching short dry cases fail frozen contact audit:
strict applicability stays U, not qualified negative data. LONG-O confirms16s,
recovers28.8s, exits36.1365s: P geometry/task, contact-limited, not immobilized.
Historical O07 is U: reverse rear exits break both first-confirmation windows.
Keep original progress labels; late evidence has NA valid lead.
Different-length trajectories diverge near the COMMON ENTRY even on all dry
ground, before the different exits. Early paired differences are NOT validated
length sensing. Only .5L/.9L have positive front-recovery-before-rear windows
1.5685/.314s; these are not safe stopping budgets. No new controller/probe,
node4, training, physical starts, Git commit/push without further authorization.
Stop here. Historical authorization/wait statements below describe old stages.

Historical 3C-2 completion (unchanged evidence):

Exactly four authorized new starts exited0; two verified historical runs reused.
Six cases complete. G08-O07 confirmed deficit13.35s before the15s speed step,
did not exit by75s; G08-O08 recovered and exited36.1365s; G08-O09/G07-O08
exited24.878/24.870s with no confirmed deficit. These are one-run observations.
O07 late rear centers remain only~.3mm inside the entry: actual contact-material
allocation remains unresolved, not proven uniform-low immobilization.
O09/G07-O08 contact gaps2.5/5ms exceed the original2ms audit criterion; retain.
Original6/20 histories and causal-prefix gates regressed;133 offline tests pass.
19 PNG/PDF figures inspected. Read the traction_margin experiment record and
agent/results/cobra_flex/20261215_3C2_r1. No further starts,3C3, tuning,
protection/training, Git commit or push without explicit new authorization.
Frozen kp_x2 is still a comparison baseline, not reliable slope position hold.

User approved3C1 research and authorized engineering remediation plus3C2 on
2026-12-15 at main@11a9849892f6dde3543f7bb2be8e3670185ae05f. This supersedes
the historical wait below only for3C2. Use independent traction_margin case IDs:
G08-D and G08-O08 reuse verified V2 records; only G08-O07, G08-O09, G07-D,
G07-O08 may start new physics (cap4, no extra smoke/retries). Fixed .5ms physics,
1ms servo,50ms control, complete kp_x2, USD and V2 schedule. Central .10/.07,
.10/.08,.10/.09 at8percent and .10/.08 at7percent are sensitivity assumptions.
Dry first, exact runtime material audit, effective-time metrics and causal-prefix
gates mandatory. Preserve all original criteria and numeric-contact failures.
Outputs: cobra_flex_traction_margin/20261215_3C2_r1; lightweight review artifacts
also in agent/results. Stop after3C2 for review; no3C3, controller/probe/training,
parameter tuning, Git commit/push. Historical phase notes below remain historical.

Historical3C1 completed2026-12-15 at main@65b0312: five new successful physical starts plus
one matching historical V2-D reuse; no additional physics authorized. All six
exited. V1 oil had no confirmed progress failure; V2/V3 oil confirmed16/16.25s,
recovered28.80/28.85s and exited36.1365/36.2015s. The ramp reduced initial
wheel-ground mismatch, not observed passage time. Own-reference labels and
equal-reference physical comparisons must remain separate. V1 dry has an
original strict contact-audit failure; V2/V3 dry pass. Historical20 refs retain
10 dry task passes but only6 full strict passes. Preserve these limitations.
All pre15s matched histories are exact; paired early evidence is NOT a
single-vehicle alarm, unknown-future prediction or safe braking deadline.
121 offline tests passed,15 PNG/PDF figures inspected. Record:
`agent/experiments/2026-12-15_cobra_flex_motion_demand.md`.
STOP: no3C-2/3C-3, further physics, control/probe/training, commit or push
without new authorization. Frozen kp_x2 remains a comparison baseline,
not certified slope position hold. Instructions below describe completed work.

2026-12-15 user review conditionally accepted3B-R and authorized ONLY3C-1,
superseding the historical waiting clauses below. Baseline main@65b0312.
Use `eval_cobra_flex.py --scenario motion_demand --motion-demand V1|V2|V3`:
8percent, original origin, physics0.5ms/servo1ms/control50ms, frozen kp_x2,
USD/materials/contact/feedback. Six dry/oil results, at most6 NEW starts;
reuse fully matching historical V2-D. No smoke, retries, braking, probes,
other origins or tuning. Audit dry fully and seal before oil; keep original
strict contact failures visible, exploratory evidence is not a qualified
danger-positive. Preserve actual bbox-radius command mapping. Run at least30s,
exit+2s up to75s; geometry only manages evaluation end. Analyze actual-time
tails, 18 shared0-30 reference cross-evaluations and causal pre15s histories.
No3C-2/3C-3, controller, training, commit or push. Stop after3C-1 for review.

Historical3B-R completion:

3B-R completed exactly four successful new physical starts;20 unbraked
references analyzed. Historical128 branches remain99 strict/106 final-recovery
passes,64 original ticks unchanged. Undefined post-confirmation values are NA;
missing ticks never establish a global deadline. With servo fixed1ms, solver
1/.5/.25ms still changes oil recovery and exit. All10 oil references confirm
insufficient progress at16.000s, but long failure is not robust. Paired early
wheel evidence survives, absolute timing and IMU are sensitive; not an online
alarm or transferable braking budget. Keep kp_x2 frozen as a comparison model,
not certified position hold. See the2026-12-15 numerical-reliability record.
3C has a design draft only. Await explicit approval before any new physics.

2026-12-15 user authorization supersedes the previous waiting gate only for3B-R.
Baseline main@4d0d86cb5569710403788cc44f7066005d9a45f5. Preserve all historical
raw data and submodule changes. New campaign: `cobra_flex_numerical_reliability/20261215_3BR_r1`.
Exactly four new unbraked30s starts:8percent, original/-.05m origins, dry/oil;
physics.25ms, fixed1ms servo,50ms control. Dry audit before each oil pair.
Reuse16 historical references and128 brake branches; no old batch reruns.
Freeze full kp_x2, USD, physics/contact/materials and failure/stop criteria.
Fix undefined hold metrics and gapped deadline semantics; use physical-time
recovery/dynamics and causal3A analysis. Prepare3C design only, do not run3C.
No additional brake/probe/controller/training, no extra physical starts or
.125ms, no Git commit/push. Complete3B-R then stop for user review.

Historical2026-12-15 supplemental authorization: preserve all131 starts/128 branches at
`cobra_flex_brake_window/20261214_3B_r1`. Use independent `brake_hold_review`
for timestamp-based reanalysis, registered1/.5ms comparisons, deterministic
repeats, servo1ms/physics.5ms separation and30s post-brake holds. Conditional
.25ms checks are bounded in `brake_hold_review.json`; maximum60 new starts.
Freeze kp_x2, USD, contact/friction/grade and strict stop thresholds. Old
brake_window keeps its1ms restriction. Retain every repeat and hold exit;
missing grid/reference data do not establish a deadline or passage loss.
Do not start3C or online protection. Stop after this supplemental review.

Supplement completed50 real starts with no physical-process errors;128 historical
branches/64 original ticks regressed unchanged. Half-step oil holds failed6/6;
quarter-step checks failed4/4, including3 never-confirmed cases. Repeats were
byte-identical technical repeats. Long holds still accumulate rollback; strict
speed tolerance is not position hold. Unbraked oil references also change from
persistent failure at1ms to recovery at finer steps. Do not infer numerical
convergence or a cross-start reliable deadline. Keep kp_x2 only as a reproducible
simulation execution baseline, not certified hardware/parking control. See
`agent/experiments/2026-12-15_cobra_flex_brake_hold_review.md` and stop for review.

Updated 2026-12-15. The governing research roadmap is v1.1 of
`agent/CobraFlex_局部低附着保护控制_VSCode_Codex分阶段执行书.md`, especially
sections 3, 5, 11 and 13. The user formally approved3A remediation and3B engineering,
then authorized the completed supplemental review. Historical entries:
`scripts/user/analyze_cobra_preentry.py` and
`scripts/user/eval_cobra_flex.py --scenario brake_window`.
Progress and evidence index: `agent/cobra_progress.md`.
Eight original slope runs were re-audited without physical reruns. Both 8%
oil runs contain early paired wheel evidence, not a validated online alarm
or a demonstrated stopping opportunity. Standard packet timing is simulated;
real Iq remains unavailable. Preserve original3A r1/r2; revised analysis uses a
new directory. Stage3B is an OFFLINE clock-scheduled zero-wheel-speed experiment,
not an online protector. Freeze full kp_x2, USD, slope/friction and old failure
criteria. No PI/ramp/torque/feedback queue resets at braking. Audit unbraked
prefixes, stop/hold and either-rear-wheel crossing at1ms. Register finite runs,
50ms refinement, offset and communication sensitivities in brake_window.json.
Stop after3B for user review; do not automatically run3C, probes or training.

3B completed131 real starts (128 brake branches) with frozen physics; see
`agent/experiments/2026-12-14_cobra_flex_brake_window.md`. Original-start
earliest contiguous first-confirmation-hold interval is8.80-9.10s on50ms grid.
Candidate9.15s leaves132.060mm wheel-center clearance but has a confirmed-hold
exit; shifted10.15s also exits. Later successful points do NOT bridge failures.
Final-window recovery and uninterrupted first-confirmed hold are separate.
Cross-start robust deadline and hardware protection are not established.
Keep timing/quantization counterexamples and all failed/unproven branches.

The sole core protection objective is a whole-vehicle stop BEFORE ANY rear
wheel enters a dangerous patch. Also evaluate normal passage, short-strip
passage and false-stop cost. Never substitute post-entry mitigation for this
goal. Initial traction is unknown and no entry cue is allowed. Geometry and
matched dry runs are offline evidence only. Hardware absence does not block
bounded simulation/algorithm development, but assumptions remain labelled.
Restricted active probing is a later permitted research option, not authorized
by completion of 3A. Do not manufacture extreme scenes to force success.

Every later method task must follow section 13: primary-paper verification,
classical-method lineage, module/input/assumption decomposition, falsifiable
fusion hypothesis, strongest single-module baseline, controlled ablations,
grouped held-out evaluation, and contribution/negative-result accounting.
Maintain `agent/research/cobra_flex/{literature_matrix.csv,method_lineage.md,
fusion_hypotheses.md}`; add ablation/decision records at 5A. No algorithm family
(including GRU, MPC or RL) is preselected. Paired differences are not single-run
detector scores; common-source residuals are not independent probabilities.

Historical physical entry: `scripts/user/eval_cobra_flex.py --scenario slope_strip --grade-percent 0 --slope-condition dry`.
Implementation namespace: `isaaclab_tasks.user.traction_protective_control.cobra_flex`.
Use the same `CobraFlex_5Body.usd` as the single-wheel load/release experiment;
verify its path/hash and runtime geometry instead of substituting the old
generated Cobra asset or CAR_CFG. Keep `ground_stop`, `air_load`, `air`, `acc`, and `turn`.

The user adopted `kp_x2` for node 2 and subsequent Cobra experiments: Kp=0.012,
Ki=0.010, torque limit=0.080 N*m, response=5 ms, anti-windup=50 ms.
These are simulation parameters, not DDSM400 factory settings. Freeze the full
actuator configuration against node1 G01_kp_x2, not just these five values.
New axle_traction defaults to and requires kp_x2; historical entry points keep
their original nominal default and support explicit kp_x2 for reproduction.

Completed slope follow-up froze `cobra_flex/slope_strip.json`: run all six
0/6/8 percent dry/oil pairs, oil static/dynamic=.10/.08, before deciding on
one -.05m along-slope offset pair at the minimum target-positive grade.
All three tiles and spawn have the same uniform grade; strip arclength .30-2.30m.
Use same-point COM XYZ projected on uphill tangent and also report historical
horizontal projection. Seal each dry assessment before same-grade oil; failed
dry patrols disable oil attribution, not completion of the six registered runs.
No posthoc grades/friction/criteria/gains/extra resistance/protection. Literature
analogy is not Cobra tire or field-contamination calibration.

Historical flat experiment freezes `cobra_flex/long_strip.json`: clock-only
0 ->0.05 ->0.20m/s, no entry cue/probe/protection. Same three coplanar tiles
in A/B; only central ground material differs, wheels stay high traction.
Evaluate COM progress in complete50ms intervals, exclude initial1s startup
and zero commands;20 consecutive intervals below50% expected progress confirm
failure. Evaluate globally before offline wheel-entry alignment. Approve dry A
and hash/seal criteria and source before B. Preregister B1=.20/.15,
B2=.02/.015, B3=.005/.00375; last two are sensitivity assumptions, not measured
oil values. Stop escalation at first target contrast, then one offset-.05m
paired check; no extra levels/retuning to obtain a positive result. Preserve
all passed and nontriggered runs. Historical axle/probe scope follows.

Node2 compared HH, LH, HL, LL (front/rear), with H=0.8/0.6 and
L=0.20/0.15 static/dynamic friction and min combination. Bind axle materials
to wheel collisions on the same seamless high-traction plane. This is fixed
whole-run axle traction, not a spatial strip or an entry event. Freeze the
historical axle_traction 19 s replay unchanged. The user approved the next
bounded probing experiment on 2026-12-10: axle_probe.json preregisters a25s
schedule, front/rear opposite +/-0.5rad/s offsets for2s each at0.10m/s,
with4s recovery between pulses. Freeze1ms physics and50ms control.
Run HH and check its gate before LH/HL/LL. Do not increase the registered
amplitude/duration after observing results. Analyze physical truth separately
from received wheel/IMU data. Replay sampling phases on the same raw trajectory,
not as independent experiments. No gains/threshold tuning, MPC/RL or classifier.

Long-term interface and evidence constraints:

- All four wheels remain in speed mode, including braking and protection.
- Initial traction is unknown to the controller; no oil/patch entry cue.
- Upper-layer outputs are four individual wheel-speed targets and status to
  the planner. Do not rename the historical center steering input as yaw rate.
- Online inputs: reference commands, wheel commands and encoder histories,
  per-wheel feedback timestamps/validity, IMU, and explicitly identified
  candidate current feedback. Keep age/freshness; held values are not new data.
- Materials, geometric boundaries, contact forces, true body ground speed,
  and world heading are scene/offline-evaluation quantities, not online inputs.
- Torque divided by Kt is model-derived, not measured Iq. Keep real Iq invalid
  until its definition and transmission path are established. Simulated
  sample times and communication delays must be labelled assumptions.
- Separate high-rate physics truth from deployment-format observations.
- Preserve old USDs, experiments, checkpoints, and local modifications.

The historical nominal single-wheel result is: steady incremental torque balance passed;
the 0.02 N*m sudden load produced about 128 ms reversal (also present at half
dt); real current and message delays still require calibration. See
`agent/experiments/2026-12-09_cobra_flex_5body_air_load.md`.
The adopted kp_x2 removed that reversal while extending load recovery from
2.454 to4.183 s (node0); node1 reduced startup overshoot to5.07%, maximum
forward excursion to8.329 mm and recoil to7.065 mm. Stop-tolerance confirmation
at0.683 s does not mean no subsequent motion. Preserve both gains' records.

Research order and node acceptance are maintained in `agent/objectives.md`.
The bounded probe has now completed all four groups with no sustained paired
separation under frozen criteria. See the2026-12-10 bounded-probe record; do not
automatically escalate amplitude or treat intentional axle mismatch as a label.

Long-strip follow-up completed2026-12-10: B1/B2 passed without confirmed
progress failure; only uncalibrated B3(.005/.00375) and its-.05m offset pair
confirmed1s insufficient progress, then recovered and exited. Preserve the
sealed criteria and all nontriggered results. Do not call this immobilization
or a validated online detector. See the long-strip experiment record.

***

## Current research namespace

New development for this research line belongs under:

`isaaclab_tasks.user.traction_protective_control`

Expected structure:

```text
source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/
  __init__.py
  cobra_flex/               # active Cobra vehicle, servo, protocol and logging
  mdp/
    __init__.py
    actions.py
    commands.py
    observations.py
    rewards.py
    terminations.py
    events.py
  config/
    __init__.py
    car4wd/
      __init__.py
      command_follow_env_cfg.py
      agents/
        __init__.py
        skrl_ppo_cfg.yaml
```

Do not continue adding new research features under:

- `isaaclab_tasks.user.dreamerv3`
- the legacy `user/project` FailureAware namespace

Existing code in those locations may be inspected as references, but new Cobra implementation should remain logically independent.

Do not move or delete legacy DreamerV3 or `user/project` code unless explicitly requested.

***

## Historical Car4WD scope

The following Car4WD Phase 1 sections, through Legacy-code boundaries, are
retained historical task-specific guidance. Their geometry, observation
allowances, steering action, MPC and PPO defaults do not apply to Cobra.
The common Working rules and repository-safety rules below remain active.

## Historical Car4WD Phase 1 task

Primary training task:

`Isaac-TractionProtect-CommandFollow-Car4WD-v0`

Primary play task:

`Isaac-TractionProtect-CommandFollow-Car4WD-Play-v0`

These task IDs describe the current development phase only.

Do not treat them as permanent repository-wide task IDs.

***

## Historical Car4WD Phase 1 training stack

Phase 1 uses:

- `ManagerBasedRLEnv`
- skrl
- MLP-PPO

Training entry point:

```bash
./isaaclab.sh -p scripts/reinforcement_learning/skrl/train.py
```

Play / evaluation entry point:

```bash
./isaaclab.sh -p scripts/reinforcement_learning/skrl/play.py
```

Typical training command:

```bash
./isaaclab.sh -p scripts/reinforcement_learning/skrl/train.py \
  --task Isaac-TractionProtect-CommandFollow-Car4WD-v0 \
  --num_envs 1024 \
  --algorithm PPO
```

Typical play command:

```bash
./isaaclab.sh -p scripts/reinforcement_learning/skrl/play.py \
  --task Isaac-TractionProtect-CommandFollow-Car4WD-Play-v0 \
  --checkpoint <checkpoint>
```

The current PPO configuration belongs in:

```text
traction_protective_control/config/car4wd/agents/skrl_ppo_cfg.yaml
```

Do not interpret this PPO entry point or configuration as a repository-wide algorithm restriction.

If a later task explicitly uses DreamerV3, recurrent PPO, or another algorithm, inspect that task's own training entry point and configuration instead of forcing the skrl PPO workflow onto it.

***

## Historical Car4WD Phase 1 architecture

### Robot asset

Reuse:

```python
isaaclab_assets.CAR_CFG
```

The robot configuration is currently based on the existing Car4WD asset.

Current user-confirmed vehicle geometry for `traction_protective_control`:

```text
wheel diameter = 0.130 m
wheel radius   = 0.065 m
wheelbase      = 0.411 m
track width    = 0.290 m
```

Do not reuse the historical `0.035 m` wheel radius, `0.407 m` wheelbase, or
`0.23346 m` track width for current execution, identification, or MPC.

Prefer reusing the existing robot model and actuator configuration rather than duplicating the asset definition.

Do not modify the upstream robot asset solely to implement Phase 1 command-following behavior unless necessary.

***

## Commands

Phase 1 uses planner-style commands:

```text
[desired_speed, desired_heading]
```

The policy-facing planner command should use:

```text
[desired_speed, heading_error]
```

where:

```text
heading_error = wrap_to_pi(desired_heading - current_heading)
```

Current command ranges (signed speed):

```text
desired_speed: -0.5 to 0.8 m/s
desired_heading: -0.4 to 0.4 rad
```

Command resampling should initially remain slow enough for the vehicle to establish a meaningful tracking response.

Negative desired speed requests reversing while the body follows the same
desired heading; do not rotate the heading command by pi. This reference
range is distinct from the ActionTerm physical input range `[-1.5, 1.5] m/s`.
The current nominal MPC uses the independently validated bidirectional model
`mpc/config/nominal_car4wd_bidirectional_model.json` and signed heading
linearization. Its planner reference range is now `[-0.5, 0.8] m/s`;
identified physical speed inputs and MPC input bounds are `[-1.5, 1.5] m/s`.
These are target/reference ranges, not hard guarantees on measured speed.
The older `nominal_car4wd_model.json` and forward-only MPC config remain
historical; do not combine them with bidirectional input bounds.

Recommended initial interval:

```text
6 to 10 seconds
```

Play configuration may use fixed or narrower commands to make behavior easier to inspect.

***

## Observations

Phase 1 policy observations should contain only information that is physically available or intentionally exposed to the controller.

Expected observation groups include:

- planner command:
  - desired speed
  - heading error
- base linear velocity in the body frame
- base angular velocity in the body frame
- projected gravity
- IMU state
- four wheel velocities
- previous action or rate-limited executed action

Wheel observations should explicitly select the four wheel joints defined by the current `CAR_CFG`.

Phase 1 observations must not expose privileged future-stage information such as:

- friction coefficient
- terrain type
- slip label
- stuck label
- failure label
- abort-required label
- front/rear traction label
- obstacle information
- waypoint information
- hidden simulator-only failure state

If privileged information is required for debugging, keep it outside the policy observation unless explicitly requested.

***

## Actions

The Phase 1 action semantics are:

```text
[executed_speed, steering_control]
```

Use a rate-limited continuous vehicle action implementation based on the existing `RateLimitedCarVWActionCfg` design where appropriate.

The implementation should remain independent of DreamerV3-specific action classes.

Expected wheel joints:

```text
joint_front_right_wheel_link_wheel
joint_front_left_wheel_link_wheel
joint_back_right_wheel_link_wheel
joint_back_left_wheel_link_wheel
```

Expected steering joints:

```text
joint_front_right_steer
joint_front_left_steer
```

Initial action configuration:

```text
scale = (1.5, 0.24)
offset = (0.0, 0.0)
bounding_strategy = "clip"
no_reverse = False
```

The normalized steering action range `[-1, 1]` therefore maps to the virtual
center-steering range `[-0.24, 0.24] rad`. This is intentionally slightly
inside the current Ackermann / steering-joint limit of approximately
`+-0.240085 rad` for the current `0.411 m` wheelbase and `0.290 m` track.

Documents and runs labelled `0.243 rad` are historical regression records.
Do not reinterpret them as the current action-interface scale, and do not
rewrite their recorded parameters.

Checkpoints trained with the legacy `0.8 rad` steering scale remain
shape-compatible, but their normalized steering outputs no longer have the
same physical meaning. Treat them as initialization candidates only, not as
behaviorally equivalent checkpoints or directly comparable baselines.

Checkpoints trained before the `0.065 m` wheel-radius and current Ackermann
geometry synchronization also require fresh evaluation under the current
execution mapping. Their earlier reward and tracking metrics are historical.

Do not remove reverse capability.

The action space should preserve future ability to:

- actively slow down
- stop
- reverse
- perform protective intervention

Prefer rate limiting after action bounding so the actual executed action remains physically meaningful and inspectable.

***

## Rewards

Phase 1 rewards should evaluate command following and basic motion quality.

Primary reward terms:

### Speed tracking

Reward the projection of world-frame vehicle velocity onto the desired command heading for matching the desired speed.

Do not simply reward raw forward body velocity if doing so conflicts with the commanded heading.

### Heading tracking

Reward alignment between vehicle heading and desired heading.

Use wrapped angular error.

### Upright stability

Penalize excessive roll/pitch or equivalent projected-gravity deviation.

### Action smoothness

Penalize excessive change in control action.

Prefer evaluating the actually executed rate-limited action when the purpose is physical control smoothness.

Phase 1 must not include rewards for:

- waypoint navigation progress
- obstacle avoidance
- collision recovery
- stuck recovery
- low-traction recovery
- backward escape behavior
- terrain traversal
- slip prediction
- failure prediction
- protective intervention

unless explicitly requested.

***

## Terminations

Phase 1 should keep termination logic minimal.

Expected termination conditions:

- time out
- vehicle flip
- optional wide out-of-bounds protection

Out-of-bounds termination exists only to prevent the vehicle from driving indefinitely away from the useful flat test region.

Do not use it as a navigation objective.

Phase 1 must not introduce:

- success-distance termination
- no-progress failure
- blocked-recovery termination
- stuck termination
- waypoint success
- recovery success

unless explicitly requested.

***

## Phase boundaries

The intended development sequence is:

### Phase 1 — Command following

Flat, high-traction terrain.

Validate:

- task registration
- observations
- continuous vehicle actions
- action rate limiting
- speed tracking
- heading tracking
- PPO learning behavior

Algorithm baseline:

**MLP-PPO**

### Phase 2 — Low-traction and proprioceptive estimation

After the Phase 1 baseline is stable, introduce:

- low-friction terrain
- traction variation
- physically observable traction-related signals
- proprioceptive estimation

Do not implement Phase 2 features while debugging the Phase 1 baseline.

### Phase 3 — Failure prediction and protective execution

Only after the earlier stages are stable, introduce:

- failure prediction
- protective execution
- intervention logic
- abort / recovery decisions where required by the research design

### Recurrent policies

Do not introduce GRU-PPO merely because the final research problem may require temporal memory.

Establish a stable MLP-PPO baseline first.

Use recurrence only when there is evidence that partial observability or temporal inference requires it.

***

## Reuse policy

Reuse existing code where it provides a clean implementation reference.

Potential reference sources include:

- `isaaclab_assets.CAR_CFG`
- `user/project/mdp/actions.py`
- existing `RateLimitedCarVWActionCfg`
- existing Car4WD command-following environment
- existing skrl PPO configuration
- generic `ManagerBasedRLEnvCfg` examples

Reuse should mean:

1. understand the original implementation,
2. extract the minimum useful mechanism,
3. rename it consistently,
4. remove legacy semantics that do not belong to the new task.

Do not blindly copy entire old modules.

***

## Legacy-code boundaries

### DreamerV3

Do not depend on:

```text
isaaclab_tasks.user.dreamerv3.*
```

for Phase 1 unless a specific reusable utility is explicitly justified.

Do not import:

- Dreamer runtime
- RSSM components
- Dreamer wrappers
- Dreamer-specific action terms
- TwoPointRecover logic
- BlockedRecovery logic
- medium-state logic

into the new CommandFollow task.

DreamerV3 remains available for later experiments but is not the architectural base of this new task.

### FailureAware project code

Do not carry the old FailureAware semantic model into Phase 1.

Do not expose or train against:

- `FailureAwareCommandCfg`
- `stuck_label`
- `slip_label`
- `abort_required_label`
- `front_traction_label`
- `rear_traction_label`

unless the user explicitly moves development into a later phase.

### Navigation-task logic

Do not introduce:

- waypoint navigation
- obstacle maps
- obstacle contact recovery
- height scanners
- waypoint pose commands
- navigation success distance
- obstacle-specific termination logic

into CommandFollow.

***

## Working rules

Treat this repository as the primary editable codebase.

Prefer task-specific changes over modifications to upstream Isaac Lab.

Do not modify the external Isaac Lab installation unless explicitly requested.

Before editing:

1. identify the current task and algorithm,
2. inspect the relevant implementation,
3. identify one concrete hypothesis or implementation goal,
4. inspect only the files necessary for that goal.

Make the smallest reasonable change that can test the hypothesis.

Do not change several unrelated environment or RL mechanisms in the same experiment.

After editing, inspect:

```bash
git diff
```

Do not refactor unrelated code while implementing a focused research change.

***

## Debugging priorities

For environment or training failures, first determine which layer contains the problem.

Recommended order:

### 1. Task registration

Check:

- Gym task registration
- Python package imports
- `env_cfg_entry_point`
- agent configuration entry point
- Train/Play task IDs

### 2. Scene and asset

Check:

- robot spawn
- joint names
- actuator configuration
- IMU prim path
- terrain
- reset state

### 3. Commands

Check:

- command shape
- resampling
- heading convention
- angle wrapping
- command ranges

### 4. Observations

Check:

- observation dimensions
- tensor shapes
- coordinate frames
- normalization/scaling
- NaN / Inf
- privileged-information leakage

### 5. Actions

Check:

- policy action shape
- bounding
- scaling
- rate limiting
- wheel target conversion
- steering target conversion
- actual executed action

### 6. Rewards

Check:

- sign
- magnitude
- scale
- frame convention
- reward domination
- unintended reward exploitation

### 7. Terminations and resets

Check:

- time-out semantics
- flip detection
- reset correctness
- unexpected truncations

### 8. Learning algorithm

Only after the environment interface is shown to be correct, inspect:

- PPO hyperparameters
- normalization
- learning rate
- rollout length
- minibatches
- entropy
- clipping
- value loss
- gradient stability

For non-PPO tasks, inspect the corresponding algorithm-specific components instead.

Do not immediately blame the RL algorithm for an environment-interface bug.

***

## Performance interpretation

Do not assume that higher raw episode return alone means that the controller improved.

For CommandFollow, evaluate relevant physical/task metrics such as:

- speed tracking error
- heading tracking error
- command-follow success
- action smoothness
- flip rate
- episode duration
- stability

When later research stages are added, introduce stage-specific metrics separately.

Do not use a future-stage metric to redefine success for Phase 1.

***

## Verification workflow

Use the lightest useful verification level.

For the active Cobra node, use offline protocol/analysis tests, a bounded
scene smoke test, and the requested physical replay. PPO training and policy
evaluation below apply only to historical or explicitly requested RL tasks.

Recommended order:

1. syntax / import checks
2. task registration check
3. environment creation
4. observation/action shape inspection
5. random-policy smoke test
6. short PPO training
7. play / checkpoint evaluation
8. longer baseline training only when justified

Do not immediately launch a long training run after modifying environment code.

A failed command must be diagnosed from its actual traceback or output before making another speculative change.

***

## Historical Car4WD Phase 1 acceptance checks

Before treating CommandFollow as a usable baseline, verify:

- the training task is discoverable by Gym
- the play task is discoverable by Gym
- the environment can be instantiated
- observation dimensions remain stable
- policy observations contain no unintended privileged information
- all observation tensors are finite
- action outputs are finite
- wheel velocity targets are finite
- steering targets are finite
- rate limiting behaves as configured
- random actions do not generate immediate NaN / Inf
- resets are stable
- PPO can start training
- speed-tracking reward shows meaningful learning trend
- heading-tracking reward shows meaningful learning trend
- learned behavior can be reproduced in play/evaluation

Do not move to Phase 2 solely because the environment runs.

The Phase 1 command-following baseline should first demonstrate meaningful learning.

***

## Experiment discipline

For every control, simulation, protocol, or RL modification, record:

- research question or hypothesis
- task
- algorithm
- changed files
- changed parameters
- exact command
- log directory
- important metrics
- result
- conclusion

Use:

```text
agent/experiment_template.md
```

for experiment notes.

When comparing experiments, change as few variables as practical.

Do not claim that a modification improves performance without experimental evidence.

***

## Safety and repository hygiene

Do not run destructive commands unless explicitly requested, including:

```text
rm -rf
git reset --hard
git clean -fd
git push --force
```

Do not delete:

- checkpoints
- run directories
- W&B data
- useful experiment logs

Do not overwrite a known-good checkpoint.

Do not commit, push, merge, rebase, or rewrite Git history unless explicitly requested.

Do not install or upgrade:

- CUDA
- NVIDIA drivers
- Isaac Sim
- Isaac Lab
- PyTorch
- skrl
- core environment packages

merely to fix an application-level problem without first identifying and explaining the dependency issue.

Do not create a new Python environment unless explicitly requested.

***

## Agent helper scripts

Agent helper scripts may read machine-specific overrides from:

```text
agent/agent.env
```

`agent.env` contains local execution parameters only.

Do not use it to define permanent architectural assumptions about:

- the reinforcement-learning algorithm
- the research stage
- the project design

Because this repository may use several training stacks, helper scripts must not assume that every task uses DreamerV3.

If a helper script is specific to an algorithm, its name and configuration should make that dependency explicit.

Examples:

```text
agent_train_skrl_short.sh
agent_train_dreamer_short.sh
agent_eval_skrl.sh
```

rather than hiding different training systems behind an incorrect global default.

Never put:

- API keys
- W&B keys
- passwords
- access tokens
- other secrets

inside `AGENTS.md` or committed environment files.
