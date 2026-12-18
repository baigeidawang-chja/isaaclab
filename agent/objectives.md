# Agent objectives

Use this file for medium-term engineering objectives, not permanent Codex rules.

## Current task: 4F-2A-R2 finished; wait for external review

The simulation-only recovery permission is no longer active. Archive
20261218_150713_4F2AR2: fixed M3 seed 42 demonstrates two-entry recovery
and sustained retraction after the known interruption under M+C, not S.
Do not treat the twelve new interruption schedules as new physical entries.
Retain T53 and C50 as strong baselines. The priority for review is whether
the final return to zero can maintain safety margin across initializations
without re-entry or a wheel-speed violation. No new runs or 4F-2B authorized.

## Historical task: 4F-2A-R finished; wait for external review

The single-session simulated retreat permission has expired. In archive
20261217_212119_4F2AR, the frozen 500-step supervised GRU demonstrated
autonomous motion recovery in P01 and its R2 feedback variant. Continuous
support and original strict acceptance remain unproven. Preserve the deeper
P06 failure and L5 interruption failure; no test-driven refitting. The sole
proposal for later review is identifiability of remaining retreat demand
under matched command histories. No new authorization for 4F-2B or hardware.

## Historical task: Cobra 4F-2A stopped at the demonstration gate

Archived 20261217_202552_4F2A. Signed packets changed actual motion, but
zero of 51 nonzero P01 branches met clearance and strict renewed holding.
Do not train on failures. No learned recovery or transfer result. Next
proposal only: investigate sub-millisecond support gaps on the N076 prefix.
Await external review. No standing reverse, simulation or training authority.

## Historical task: Cobra 4F-1R7

Keep HU-Robust as a development candidate only. Known single communication
perturbations improved, but C1 included real re-drive. Wheel-end strict hold
and full three-road qualification remain unresolved. The P01 replay proposal
is offline only. Do not run 4F-2, recovery, more training or physics without
new authorization. See cobra_progress.md and the 2026-12-17 4F-1R7 report.

## Historical task: Cobra 4F-0, stop after the registered evaluation

Test whether causal sensor history supports a timely stop on O070 without
stopping on D/O080. O075 is a post-freeze stress check. Four wheel speed
loops, original timing and navigation, separate binary decision, one tick
queue. A local replan request has no authority to hold or move the vehicle.
Do not use diagnostic timings for actions or training. Preserve negative
evidence; no expansion of the matrix or transition to retreat or deployment.
See [4F-0](experiments/2026-12-16_cobra_flex_risk_stop.md).

## Historical 4E-1R wheel coordination

No O070 rescue in 26 full 75 s development evaluations. Actual earlier
intervention is not itself a successful passage. Keep geometry, support
and matched-dry exclusions separate from outcomes. Stop expansion of
rescue training. Preserve the original 4E-0 archive, all negative results,
unused holdouts and the distinction between external navigation, traditional
comparators, diagnostic permissions and autonomous policies.
See experiments/2026-12-16_cobra_flex_wheel_coordination.md.

## Historical 4E-0 critical passage

All 16 straight development cases ran. D and O080 passed through under
ordinary navigation; neither O075 nor O070 passed under low demand.
O075 accelerated runs are geometry-limited, not full 75 s observations.
No demonstrated rescue by rate limiting or delayed acceleration.
Retain the dry costs, strict contact gates, original actuator, unused
holdouts and RL-only final decision objective. Do not train on hand-coded
labels. Review contact and lateral trajectory validity before further work.
See experiments/2026-12-16_cobra_flex_critical_passage.md. Stop here.

## Historical 4B-4D straight development

Final protective action and recovery must be learned via reinforcement
learning, including onset, magnitude, duration and return to navigation.
No policy imitation of rules. Keep position-based navigation separate from
proprioceptive policy inputs. Score against unchanged task demand.
The 18-condition study and one bounded skrl run are complete. Only one
paired condition passes all gates. The reloaded policy underperforms B1.
Independent holdouts remain unused. Before any formal training consider
contact validity, delayed reward ranking, communication-phase effects,
episode resets and timeout handling. These are recommendations only.
See experiments/2026-12-16_cobra_flex_patrol_rl.md. Stop for user review.

## Historical 4A-2B second group

Three starts/three exit0, no extra physics. Increased capacity establishes wheel
differential, not normal yaw tracking: E03/E04/E05 yaw8.074/9.616/9.616percent.
All are C-class; contact and recovery/holding still fail. .150 adds no actual
output over .125 in this clock; E04/E05 identical traces are not independent
random replication. Keep original default. Normal90 PI buildup only.040-.050Nm
under stated approximation; do not infer normal-turn success from long plateaus.
Historical straight qualification:218 runs,13 S1/11 distinct trajectories,
4 low-traction pairs pass all added evidence layers, no independent holdout.
Archive repaired locally/trackable, not committed. Next PI/contact investigation
or bounded straight holdout design needs authorization; no4A-3/4B advancement.
Reports: experiments/2026-12-16_cobra_flex_torque_capacity.md and
experiments/2026-12-16_cobra_flex_straight_data_qualification.md.

Explicitly authorized only E03/E04/E05 on the E02/G-L12 clock, T0=.100/.125/.150
Nm, all other physical parameters frozen. Three physical starts maximum, no
smoke/repeat/low-yaw run. Independently compute friction-circle capacity and
PI buildup for long platforms and actual90degree schedules before physics.
Audit complete parameter propagation, actual capacity use, turning, contact,
recovery and deployment observability separately. In parallel qualify historical
straight data by physical run and restore trackable case_data review bundles.
Root: cobra_flex_torque_capacity/20261216_4A2B2_r1. Finish then stop for review;
no next-node physics, controllers, training, commit or push. Historical defaults
and raw data remain unchanged. All proposed next matrices are plans only.

## Historical4A-2A / first4A-2B status

Execute exactly seven registered single-variable differential_sensitivity runs.
N01/N02 initial roll, N03/N04 fixed-servo finer physics, N05 initial yaw,
E01/E02 independent envelope-only candidate, no torque increase. Recompute
historical13 cases read-only; keep separate engineering, numerical, motion and
hardware credibility gates. No4A-2Bsecond/4A-2C/4A-3/4B/controller/training.
Output cobra_flex_differential_sensitivity/20261216_4A2AB_r1; stop for review.

Seven launches exited0, but N01 requested positive roll did not reach physics.
Preserve its failure and pre-N02 initialization-precision amendment; six valid
single-variable cases, no unregistered rerun.188 tests pass/zero skips,21 figures
inspected.13 historical cases and frozen sources/USD regressed unchanged.
E01/E02 increased drive torque and recovered longitudinal speed, NOT turning.
Smaller physics dt worsened full-run gaps and does not establish convergence.
Current model remains unsuitable for normal-turn calibration. Only plan bounded
maximum-torque contrasts and measured-contact-model candidates; no implementation
of those stages until new approval. Keep complete G01_kp_x2 default unchanged.
Report: experiments/2026-12-16_cobra_flex_differential_sensitivity.md.

## Historical4A-1 status

Actual start main@442673666d95ea56a69bb55784b3f7a30af277ca; preserve dirty submodules.
Thesis 《基于本体状态反馈的轮式机器人局部地形适应与恢复策略研究》.
Execute thirteen frozen-physics air/ground15s differential plateaus, audit4A PI
history and contact mechanics, official motor assumptions and geometry. No tuning.
Research order:4A(done, ability/contact failed),4A-1(completed diagnosis),4A-2physical-model
reasonableness,4A-3normal-turn calibration/basic feedback,4Bterrain-demand pairs,
4Cideal external-localization navigation contrast,4Dfeedback/demand intervention,
5normal response,6anomaly,7risk,8adaptation/recovery,9hardware.
All13 registered starts completed,1179100 formal physics steps,173 offline
tests pass/zero skips,18 inspected PNG/PDF figures. Airborne tracking passes,
ground turning does not: last2s differential ratio.533-1.995percent. Full-run
contact gates fail all9 ground cases;6 lose strict holding after confirmation.
Longer integration reaches torque limits without establishing useful yaw.
Motor capacity and rigid contact remain uncalibrated/coupled hypotheses.
See experiments/2026-12-16_cobra_flex_differential_diagnosis.md and its bundle.
STOP for review. All later work, including the proposed bounded single-variable
contact/numerical/envelope tests, is planning only. Do not automatically run it.

## Historical4A objective: pump-room patrol, causal interaction anomaly and task risk

2026-12-15 explicit user supersession, actual main@086c4a68efab:
execute only4A dry straight/turn ability. Temporal proprioception -> abnormal
wheel-ground response -> known task-demand-conditioned risk -> graded response
is the new main line. Rear-before-entry stopping is a retained special case.
See `CobraFlex_pump_room_roadmap_v2.md` for4A/4B/4C/5-9 and historical mapping.
Freeze full kp_x2/USD, .5ms/1ms/50ms, .159m nominal mapping; ten dry runs.
No new controller or low-traction study. Contact/motion/model credibility are
separate gates. Finish analysis/archive then stop for external review.

Completed4A:10 successful physical starts,158 offline tests/zero skips,
25 inspected PNG/PDF figures. Straight speed tracking is good, but all six
moving turns fail to establish the requested yaw response; all full-run
contact audits fail the historical2ms threshold. Radius/track identification
is NA; these are not qualified normal-turn training data. Do not start4B.
Next proposed work, NOT authorized: bounded normal-turn execution/contact
diagnosis, then kinematic calibration only after actual differential motion
is established. Preserve all physics/gains and negative results for review.

## Historical objectives (preserved, superseded where conflicting)

Updated 2026-12-15. The active platform is the four-wheel differential-drive
Cobra Flex, under `traction_protective_control/cobra_flex`. Preserve the
Car4WD/Ackermann/PPO work below as history, not active configuration.

Current authorization:3C-2 offline remediation followed by bounded3C-3 strip
length study at main@ecf72a92d96058e61d819c53faff7f2bec8e1a1e. At most ten
new starts, five lengths each dry then oil; verified2m pair reused. Frozen
0.5ms physics/1ms servo/50ms control,kp_x2,V2,8percent,.10/.08. No protection,
probe, training or node4. Stop for review after the complete authorized study.
Historical gate statements below are retained as history and superseded only
within this explicit scope. The physical configuration is not ground truth.

This authorization is now completed:10 new successful starts plus2 verified
long-strip reuses,146 offline tests/zero skips,18 inspected PNG/PDF figures.
O07 strictly U after reverse-entry audit; original progress labels unchanged.
All five short oil tasks pass, but corresponding dry contact audits fail;
do not label them qualified negative training examples. LONG-O temporarily
fails then recovers/exits. Different-length dry trajectories also diverge at
the common entry, so early paired differences do not establish length sensing.
Only .5L/.9L have positive front-recovery windows. Stop for external review.
Node4 nominal wheel-model/interface work is a conditional recommendation,
not authorization; no controller/probe/training or further physics this round.
See `agent/experiments/2026-12-15_cobra_flex_strip_length.md` and its tracked bundle.

Historical completed authorization:3B-R numerical credibility/failure/evidence review,
main@4d0d86cb5569710403788cc44f7066005d9a45f5. User accepted supplemental
engineering, not hold reliability or convergence. Reuse16 references and128
brakes, add ONLY four unbraked quarter-step/fixed1ms-servo runs. Correct NA/gap
semantics; evaluate20 references, causal evidence, dynamics and literature.
3C receives a design document only; stop for review after3B-R. No new controls,
training, physics tuning or Git operations. Previous waiting clauses below
are historical gates, superseded only within this bounded authorization.

Completed four new starts, all exit0,20 references and128 historical branches
reprocessed. Historical99 strict/106 final-recovery passes unchanged. Fixed1ms
servo does not remove solver-step sensitivity: all oil cases confirm16s, but
recovery/exit vary strongly. Early paired axle evidence persists without a
transferable send deadline. Numerical convergence, long failure and reliable
parking hold remain unestablished. Await3B-R review;3C is design-only.
See `agent/experiments/2026-12-15_cobra_flex_numerical_reliability.md`.

### Research sequence

1. Single-wheel execution baseline: completed the supplied five-body USD
   load/release bench. Steady incremental torque balance passed. A 0.02 N*m
   sudden load caused about 128 ms reversal, also observed at 0.5 ms dt.
   Real current feedback and message timing remain uncalibrated. Keep this
   result, including the transient failure, unchanged.
2. Five-body full-vehicle normal baseline: node 1 completed.
   Free chassis, high-traction flat ground, 0 -> 0.10 m/s -> hold -> 0.
   Verify contacts, one wheel-speed loop, logging and stopping without tuning.
3. Four front/rear axle traction combinations: completed node 2 and bounded probe.
   Order HH, LH, HL, LL (front/rear). The user adopted kp_x2 for this and
   subsequent Cobra nodes; retain nominal only for historical reproduction.
4. Completed: six uniform-slope dry/oil runs plus the prescribed offset pair.
   Stage3A remediation formally approved. Preserve r1/r2 and the completed
   reanalysis of eight original runs without repeating their physics.
5. Completed3B:131 real starts,128 brake branches, frozen physics. Original
   earliest uninterrupted-hold grid ends9.10s;9.15/shifted10.15s both exhibit
   confirmed-hold exits despite about132mm wheel-center clearance. No cross-start
   robust deadline established. Supplemental review also completed50 new starts;
   holding and unbraked-failure persistence are timestep-sensitive. Its engineering
   review was accepted;3B-R and the subsequently authorized3C1/3C2/3C3 studies
   are complete. Current gate is external review of3C2 remediation/3C3, not
   permission for further physics. These separate early evidence, dangerous
   outcomes and actually feasible protection; holding/convergence remain open.
6. Stage 4: deployable differential nominal baseline and dry identification;
   stage 5A passive evidence/rules, then 5P only when justified by timing budget.
   Stage 6: grouped data, causal learning only if it improves strong simple baselines.
7. Stage 7: blind protective-algorithm tests; freeze models before held-out
   conditions; evaluate rear-entry-prevention AND unnecessary intervention.
8. Real-vehicle calibration and revalidation: motor dynamics, current meaning,
   timing, geometry, IMU and contact assumptions, followed by paired tests.

Execution nodes are numbered from the single-wheel node 0; full vehicle is
node 1 and axle traction is node 2.

### Permanent Cobra interface constraints

- Governing roadmap: execution book v1.1. Core success is whole-vehicle stopping
  before ANY rear wheel enters, including hold and clearance margins; assess
  normal/short-strip passage and false-stop cost, not just progress recovery.
- All wheels use speed mode throughout; output four wheel-speed targets plus
  planner status. Initial traction is unknown; no oil-strip entry cue.
- Online data: references, wheel command/encoder histories, individual
  feedback sample/receive timing and validity, IMU, candidate current.
- Keep truth ground speed, world heading, material, boundaries and contact
  force solely in simulation diagnostics/offline evaluation.
- Torque/Kt is a model-derived equivalent current, never actual Iq.
  Simulated asynchronous timing is an assumption, not a hardware measurement.
- Keep old experiments immutable; use new external-drive result directories.
- Restrained active probing is allowed later, not this 3A/3B task. Do not create
  unjustified extreme scenes. Missing hardware is not a reason to stop bounded
  simulation development or to claim hardware validation.

### Stage 3A delivery and next gate

See `agent/cobra_progress.md` and `agent/experiments/2026-12-14_cobra_flex_preentry.md`.
All eight historical raw runs/hash sets, command packets, dry seals, frozen
configuration and old failure predicates passed audit. Enhanced timestamp and
receive-only conservative replay are separate. G08_O and G08_O_shift show early
aligned wheel residuals, with phase-0 possible sends 9.15/10.15s versus first
rear entry 11.945/12.947s. These are offline paired evidence, NOT alarms or
stopping guarantees. IMU alone did not sustain early paired confirmation;
candidate torque-derived current added no earlier W-combination confirmation.
No short-strip evidence, real timing/Iq, noise robustness or independent detector
validation is available. All eight runs remain discovery/regression, not test data.

The user has now approved3A conditionally and authorized3B physical stopping
branches from v1.1 section5, with frozen kp_x2 and preserved PI/feedback history.
Do not infer the latest safe send from the remaining geometric time alone.

### Completed3B contract and review gate

2026-12-15: user approved3A remediation and3B engineering, authorizing only a
supplemental hold/numerical review at `main@e34a099573d87ea26392cdb0fe44bba597e6cd5d`.
New root: `cobra_flex_brake_hold_review/20261215_hold_review_r1`. Completed128 raw
branch reanalyses,24 timestep/material combinations, candidate deterministic
repeats, solver/servo separation, seven30s holds and bounded quarter-step checks.
All50 new physical starts exited0; strict hold and numerical convergence are NOT
established. Unbraked failure persistence also changes with dt. No PI/contact/
criterion tuning and no3C. Its engineering review is accepted; physical reliability
is not. Frozen contract below is original3B.

Engineering delivery is complete, not a validation of an online protector.
See `agent/experiments/2026-12-14_cobra_flex_brake_window.md` and the new
external `cobra_flex_brake_window/20261214_3B_r1` directory. Keep kp_x2 frozen
for comparison; investigate holding-limit sensitivity before certifying backup
stopping. Do not retune thresholds to erase single-step failures. No automatic3C.

Freeze `cobra_flex/brake_window.json` before new physics; dry-first paired
times8.80/9.15/10.40/11.35/11.80/11.90/11.95s at8percent. Check same-material
unbraked prefixes, then50ms boundary coverage, -.05m start,0/6percent false-stop
cost and explicitly hypothetical downstream delay/sequential wheel effects.
Keep1ms truth separate from50ms deployment observations. Stop acceptance uses
slope-plane speed<=.01, yaw<=.05, all wheel speeds<=.2, continuous.5s and hold
through6s after send, with at least2s post-confirmation. Record transient holds,
recoil/drift and ANY rear crossing; wheel-center margin is not a tire-footprint
guarantee. No rollback safety threshold is calibrated. No online detector,
active probing, MPC/RL, training, hardware deployment or Git commit/push.

### Methodology required for every subsequent node

1. Update primary-source search/version/access status and classical citations.
2. Specify each module's causal inputs, equations, outputs, assumptions and cost.
3. Write a falsifiable complementarity claim, strongest single-module comparator
   and failure/abandonment condition before collecting the new test results.
4. Keep W, W+I and candidate C sensor ablations distinct from algorithm changes;
   align timing, command exposure, run-level split and false-stop constraints.
5. Preserve raw innovations before quality weighting, abstain on insufficient
   evidence, and never multiply common-source scores as independent likelihoods.
6. From 5A maintain ablation_plan.csv and decision_log.md; after each stage record
   supported contributions, negative results, uncertainty and next review gate.
   The current paired OR availability table is not a classifier ablation study.

### Historical slope node acceptance and scope

Completed follow-up: `slope_strip.json` preregistered six runs G00_D/O, G06_D/O,
G08_D/O with dry=.80/.60 and candidate oil=.10/.08. Always finish all six;
then only if a target contrast occurs, repeat the smallest positive grade
at along-slope spawn offset -.05m. Same30s clock, USD/servo/feedback frozen.
Rotate the entire three-tile plane and spawn, no grade break at strip entry.
Main progress uses COM XYZ tangent projection; also preserve XY result.
Each dry assessment is sealed before its oil pair, including unsuccessful dry
outcomes (which cannot support an oil-specific target contrast). No tuning,
extra grades or extra resistance. GB50350-2015 is grade context; rubber/oil
friction literature is an analogy, not measured Cobra/site parameters.

Completed locally2026-12-10: all six slope dry/oil runs plus the preregistered
-.05m pair at8%. All three dry grades pass. Oil0/6% have only.10/.25s
unconfirmed deficits. Oil8% starts insufficient progress at15s, confirms16s,
persists to30s, both offsets; final1s slope speeds.030505/.033262m/s.
The robot still moves forward, not permanently immobilized. Same-grade
initial states and conservative pre-entry trajectories match exactly.
Flat dry exactly reproduces historical A2. Initial zero-command rollback
on6/8% is19.84/26.43mm in formal0-3s and must not be mislabelled oil failure.
No tuning/protection or actual Iq validation. See
`agent/experiments/2026-12-10_cobra_flex_slope_strip.md` and external
`cobra_flex_slope_strip/20261210_slope_r1/analysis_final`.

Previous flat request: freeze kp_x2 and replay0 ->.05 ->.20m/s on matched
spatial ground tiles. A all high, B only center low. `long_strip.json` freezes
geometry, clock schedule, finite three friction levels and-.05m repeat offset.
Main failure is20 consecutive complete50ms positive-command intervals with
COM progress<50% reference integral, initial startup1s excluded. Confirm dry
pass and seal before any B, then evaluate globally and align to rear entry.
No steering, probes, protection, classifier, MPC or gain changes. Preserve
historical node2/probe criteria and raw data; no inferred entry-detection delay.

Completed locally2026-12-10: long-strip A2/B1/B2/B3 and one-.05m A/B3 check.
A and B1(.20/.15), B2(.02/.015) had no confirmed failure. B3(.005/.00375)
confirmed1s progress deficit at16s after rear entry, recovered by16.4s; both
offsets had1.35s insufficient-progress streaks and eventually exited. These
are uncalibrated simulation sensitivity results, not permanent immobilization
or online detection evidence. Initial dry simultaneous-contact gate failed;
preserved and revised before all B runs to per-wheel contact/gap checks.
See `agent/experiments/2026-12-10_cobra_flex_long_strip.md` and external
`cobra_flex_long_strip/20261210_long_strip_r1/analysis_final`.

### Historical node2 scope

The user approved bounded probing after node2 on2026-12-10. Current follow-up:
`eval_cobra_flex.py --scenario axle_probe`, frozen kp_x2 and the same wheel
materials/asset. Predeclare +/-0.5rad/s opposing axle offsets for2s, swap axle
roles after4s recovery, keep left/right equal and mean command0.10m/s.
Run HH gate then LH/HL/LL, no amplitude escalation. Compare command-corrected
encoder histories and IMU, model current separately; four offline feedback
phase replays test sampling sensitivity, not physical repeatability. Keep the
historical node2 acceptance below scoped to its original19s replay.

- Reuse `eval_cobra_flex.py`, five-body asset loading, CobraSpeedServo and
  recorder. Add `axle_traction`; preserve historical scene defaults/behavior.
- Verify the supplied USD SHA-256, free base, four wheel contacts and forward
  sign, zero duplicate implicit wheel drives, and complete configuration equal
  to G01_kp_x2: Kp=.012, Ki=.010, torque=.080 N*m, response=.005 s,
  anti-windup=.050 s. These remain simulation assumptions.
- Register steady-state and stopped criteria before running. Separate physical
  truth, deployment observations and model-current feedback; record freshness.
- Run HH first and check against historical G01_kp_x2, then LH/HL/LL once
  each with the same 19s schedule. Ground stays high; per-axle wheel collision
  materials use H=.8/.6 or L=.20/.15 (simulation test values), min combination.
- Audit USD bindings and PhysX materials; record contacts and post-settle states.
- Evaluate LH vs HH, LH vs HL and LL using phase-specific physical responses
  and causal deployment observations. Distinguish held/asynchronous encoder
  values, real refreshes, ideal IMU and model-derived candidate current.
- No spatial-entry timing, old matrix, MPC/RL, retuning, extra excitation or
  classifier training. Use outcomes to choose strips versus controlled probing.

Single-wheel evidence:
`agent/experiments/2026-12-09_cobra_flex_5body_air_load.md`.
Raw data: `IsaacLabTrainingData/cobra_flex_air_load/20261209_5body_r1`.
Node 1 completed locally on 2026-12-10: one 2s smoke and one 19s formal run,
380 formal control steps / 19000 physics steps. Same USD and servo parameters;
free body, all four contacts, no positive-command wheel reversal. Steady mean
speed 0.0998354m/s, maximum drive heading drift 0.002429deg. The registered
stop tolerance is first reached persistently at1.139s and confirmed at1.638s.
Zero-speed braking produces recoil (minimum body vx -0.0146034m/s); preserve
it as a normal-ground baseline limitation, not an oil/low-traction label.
Maximum forward braking excursion is0.0131731m, distinct from the much smaller
net stopping displacement. This is one local run, not hardware validation.
Evidence: `agent/experiments/2026-12-10_cobra_flex_node1_ground_stop.md`.
Data: `IsaacLabTrainingData/cobra_flex_ground_stop/20261210_node1_r1/G01`.
Historical node1 above used nominal and remains unchanged.

User-approved fixed actuator update, 2026-12-10: node0 kp_x2 removed F02's
128ms reversal, retained torque balance, but load recovery lengthened from
2.454s to4.183s. Node1 kp_x2 passed original criteria: startup overshoot5.065%,
maximum forward8.329mm, recoil7.065mm, stop onset/confirmation .184/.683s.
Small recoil continues after confirmation; this is not a zero-motion guarantee.
Evidence: `agent/experiments/2026-12-10_cobra_flex_node0_kp_x2.md` and
`agent/experiments/2026-12-10_cobra_flex_node1_kp_comparison.md`.
Frozen reference: `IsaacLabTrainingData/cobra_flex_ground_stop/20261210_node1_kp_x2_r1/G01_kp_x2`.

Node2 completed locally on2026-12-10: HH/LH/HL/LL each one19s run, fixed kp_x2,
380 control /19000 physics steps each. Runtime USD bindings and PhysX materials
verified; HH raw trajectory reproduced node1 exactly. All four passed the original
normal-ground metrics; max forward8.329-8.337mm and stop confirmation.683s.
LH/HL/LL showed no sustained descriptive encoder/IMU difference under this0.10m/s
excitation. Isolated IMU pulses and large asynchronous transient axle differences
are confounds, not low-traction labels. Model-current differences added no sustained
separation; actual Iq remains unavailable. Recommended next prerequisite is a
separately approved, bounded wheel-speed probing experiment with kp_x2 frozen,
before claiming unknown-entry strip observability. No probing/control was run here.
Evidence: `agent/experiments/2026-12-10_cobra_flex_node2_axle_traction.md`.
Data: `IsaacLabTrainingData/cobra_flex_axle_traction/20261210_node2_r1`; final analysis_v3.

Approved bounded-probe follow-up completed2026-12-10: HH/LH/HL/LL each one25s
real Isaac Sim run,500control/25000physics steps, same fixed actuator/materials.
Opposing axle offsets+/-0.5rad/s for2s each, recovery4s, no amplitude escalation.
All gates passed, forward-command reversals/saturation0; four causal feedback
phase replays on each same trajectory yielded no sustained paired differences
under unchanged thresholds. Do not interpret this as fundamental impossibility.
Probe produced an approximately+/-0.010Nm axle torque bias during same-speed
recovery from PI memory; the mirrored pulse is not an independent initial-state
comparison. No classifier, stronger probing or unknown-entry detector justified
yet. Next design should explicitly address probe force demand and state/history
before further excitation; keep actuator frozen and do not lower thresholds.
Record: `agent/experiments/2026-12-10_cobra_flex_node2_bounded_probe.md`.
Data: `IsaacLabTrainingData/cobra_flex_axle_probe/20261210_probe_r1`; final analysis.

## Historical objective: Car4WD Phase 1 CommandFollow baseline

Everything below is preserved Car4WD history. It does not set Cobra geometry,
action semantics, privileged-input allowances, or the active research sequence.

Build and validate a clean MLP-PPO baseline for wheeled-robot planner-command following on flat, high-traction ground.

Configured execution geometry is wheel diameter `0.130 m`, wheelbase
`0.411 m`, and track width `0.290 m`; steering action scale is `0.24 rad`.
The current research assumption is ideal Ackermann geometry with steering-axis
and wheel-center offsets ignored. Contact structure and drive limits remain
fixed under the user's 2026-11-19 scope decision.
Earlier PPO checkpoints and tracking results were recorded with a different
execution geometry. They are historical and do not establish a current-geometry
CommandFollow baseline.

The active task is:

`Isaac-TractionProtect-CommandFollow-Car4WD-v0`

The policy must follow planner-provided desired speed and heading commands using only proprioceptive, real-robot-available observations and the rate-limited continuous action semantics:

`[executed_speed, steering_control]`

Primary Train/Play planner speed range is `[-0.5, 0.8] m/s`. Negative speed
means reversing with the same body-heading reference. The ActionTerm retains
`[-1.5, 1.5] m/s` input headroom; this is not a hard measured-speed limiter.
Scripted step-task profiles keep their separate prescribed levels.

### Engineering objectives

- Keep the task isolated under `isaaclab_tasks.user.traction_protective_control`.
- Verify command generation, observation ordering and scaling, action scaling and rate limiting, reset behavior, rewards, and terminations independently before tuning PPO.
- Establish a reproducible skrl MLP-PPO baseline before introducing recurrent policies.
- Re-evaluate and, if needed, retrain PPO on the current geometry before making
  current-geometry policy-performance claims.
- Keep policy observations free of friction, terrain-type, slip, stuck, contact, failure, and other simulator-privileged labels.
- Store training outputs, checkpoints, console logs, and local W&B data on the configured external drive.
- Change one RL mechanism or hypothesis at a time and record each experiment with `agent/experiment_template.md`.

### Success criteria

- `scripts/agent_smoke_test.sh` completes its bounded run without registration, import, NaN/Inf, or environment-step failures.
- `scripts/agent_train_short.sh` completes the configured short run and produces a loadable checkpoint.
- Evaluation records mean absolute speed error, mean absolute heading error, vehicle tilt/upright statistics, and action smoothness.
- A trained policy improves speed and heading tracking over zero-action and random-action baselines under the same command distribution.
- Train and play runs use the intended task IDs and write their outputs to the configured external-drive directories.

### Nominal-model progress

The current default is the independently validated bidirectional model:
`mpc/config/nominal_car4wd_bidirectional_model.json`, with matching
`nominal_car4wd_bidirectional_osqp_mpc.json` and validation evidence.
Identification-only model selection used 8000 samples; the separate 5040-sample
validation was evaluated once after freezing parameters. Physical speed inputs
are [-1.5, 1.5] m/s; current planner/MPC references are [-0.5, 0.8] m/s.
The model has dt=0.05 s, three signed speed regions, zero selected delays,
first-order steering, and unit-gain Ackermann yaw. Independent validation RMSE:
0.04834 m/s speed, 0.000452 rad steering, 0.05258 rad/s algebraic yaw rate.
The previous forward-only model and 2026-11-16 results remain historical files.

Reverse MPC now uses signed heading linearization and compatible constraints.
35 offline tests and 1460 real Isaac Sim steps (reverse fixed, reverse heading,
signed speed and joint steps) passed with no solver fallback. Current record:
`agent/experiments/2026-11-20_bidirectional_nominal_mpc.md`.

The 2026-11-24 Chapter 2 runs and 2026-11-26 high-speed diagnostic used the
former 1.2 m/s planner upper bound and remain historical, immutable records.
The new 0.8 m/s longitudinal matrix is complete locally: 12 formal runs,
29 stages, plus three technical short tests and four longer holds. Results:
`agent/experiments/2026-11-26_nominal_mpc_longitudinal_ref08.md`. The high-end
mean tracks the command, but sustained in-band stability remains unproven.
Do not retune the model or MPC weights to match historical results.
Keep validation data out of tuning. Actuator/contact settings remain fixed
under the user's scope decision; PPO re-evaluation is a separate work item.

## Out of scope for Phase 1

Do not add the following until the CommandFollow baseline is stable and measured:

- low-traction or oil-contaminated terrain
- slip, stuck, contact, or failure labels in policy observations
- proprioceptive traction-state estimation
- failure prediction
- protective intervention or recovery behaviors
- waypoint navigation and obstacle recovery rewards
- GRU-PPO or DreamerV3 changes

## Historical Car4WD research sequence

After Phase 1 is stable, advance in separate, controlled stages:

1. Add low-traction terrain and evaluation scenarios without privileged policy inputs.
2. Add proprioceptive state estimation and validate estimation quality independently.
3. Add failure-risk prediction with explicit labels used for supervision, not as policy observations.
4. Add protective execution behavior such as active slowdown, stopping, reversing, or takeover.
5. Compare MLP-PPO with GRU-PPO only after the environment and baseline metrics are stable.
# 当前活动节点：3C-2整改及3C-3带长研究（2026-12-15授权）

先只读复算历史六组、六组运动需求和20条参照，严格区分不足标签、P/N/U、
接触数值限制和真实危险。0.07反向退带不能直接算严格P。
随后最多十次新启动，五档短带各干地先行；复用核验后的2m干/低附着两组。
冻结完整kp_x2、USD、.5ms物理/1ms伺服/50ms控制及V2时钟指令。
仅开展通行、因果本体证据和潜在误停研究，不执行保护或探测、不训练。
短带独立验收，保留历史长带共同占据条件和接触数值失败。
结果写cobra_flex_strip_length/20261215_3C3_r1，完成后停止审核，不进入节点4。

# 历史活动节点：3C-2完成（2026-12-15）

4次新启动均成功，2条历史复用；6组完整、133测试通过。报告见
`agent/experiments/2026-12-15_cobra_flex_traction_margin.md`。
0.07组75s未驶出，后轮靠入口约0.3mm；0.08组恢复驶出，正余量两组无确认不足。
接触归属、数值收敛、真实危险后果和停车保持仍未证明。3C3只准备草案，禁止自动执行。

先完成3C1接触/前缀验收/有效窗口整改，再执行独立traction_margin六组，
2条核验复用、最多4次新物理启动。固定完整kp_x2、.5ms物理/1ms伺服、V2需求。
仅登记8%下动摩擦.07/.08/.09和7%下.08及匹配干地。不得扩档、调参或训练。
方法流程继续原文核查、经典溯源、模块拆解、因果反例和独立基线；本轮仅研究。
完成3C2后等待审核。以下3C1授权作为历史保留。

# 历史活动节点：3C-1（2026-12-15授权）

只执行运动需求与低附着失效形成机理研究。冻结kp_x2、USD、坡面及判据，
使用0.5ms物理/1ms伺服；六组V1/V2/V3干低配对，上限6次新启动。
按真实时间审计、保留全部失败，完成后停止等待审核。
旧3B-R及以下阶段说明均作为历史依据，不构成后续节点的自动授权。
