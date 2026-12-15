"""Stage 3A: immutable eight-run audit and causal evidence, not a detector."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze_cobra_ground_stop import WHEELS, write_json
from analyze_cobra_slope_strip import analyze, pair, read, MODULE, REPO
from analyze_cobra_probe import resample
from long_strip import digest
from preentry_features import features, descriptive_events, first_rear_entry, visibility_classification


def protocol_audit(r):
    records = [json.loads(line) for line in (r["run"] / "protocol.jsonl").read_text().splitlines()]
    d = r["deploy"]
    assert len(records) == len(d) == 600
    for row, packet in zip(d.to_dict("records"), records):
        assert packet["tx"]["T"] == 11 and packet["rx"]["T"] == 1001
        assert abs(packet["command_time_s"] - row["command_time_s"]) < 1e-9
        assert abs(packet["receive_time_s"] - row["observation_time_s"]) < 1e-9
        for wheel, wire in zip(WHEELS, ("M1", "M2", "M4", "M3")):
            target = packet["tx"][wire] * 2 * np.pi / 600
            assert abs(target - row[wheel + "_command_rad_s"]) < 1e-9
    return dict(rows=len(records), tx_matches_deployment=True,
                control_period_s=.05, wire_order="FL=M1,FR=M2,RL=M4,RR=M3",
                rx_caveat="Historical T1001 is a synchronous simulator snapshot, not a real serial capture. "
                          "Receive-only analysis instead bundles the asynchronous replay and removes hidden timestamps.")


def seal_audit(root, dry, oil):
    seal = read(root / ("seal_" + dry + ".json"))
    prereg = read(root / "preregistration.json")
    commands = [json.loads(line) for line in (root / "commands.jsonl").read_text().splitlines()]
    launched = [c for c in commands if "--output-dir" in c["argv"] and
                Path(c["argv"][c["argv"].index("--output-dir") + 1]).name == oil]
    assert len(launched) == 1 and launched[0]["exit_code"] == 0
    assert prereg["created_unix_s"] < seal["created_unix_s"] < launched[0]["start_unix_s"]
    assert seal["integrity_passed"] and all(seal["dry_gate"].values())
    assert seal["configuration"] == prereg["configuration"] == read(root / oil / "slope_strip.json")
    return dict(preregistered_unix_s=prereg["created_unix_s"], sealed_unix_s=seal["created_unix_s"],
                oil_start_unix_s=launched[0]["start_unix_s"], dry_gate_passed=True)


def specs(cfg, mode):
    th = cfg["visibility_thresholds"]
    names = ("front_held_error", "rear_held_error", "held_axle_residual", "held_lateral_residual")
    if mode == "enhanced":
        names += ("front_error", "rear_error", "axle_residual", "lateral_residual")
    result = {s: (th["wheel_rad_s"], "rad/s", tuple(w for w in WHEELS if s.split('_')[0] in w)
                  if s.startswith(("front_", "rear_")) else WHEELS, "W") for s in names}
    result.update(imu_ax_m_s2=(th["imu_ax_m_s2"], "m/s^2", (), "I"),
                  yaw_residual_rad_s=(th["imu_yaw_rate_rad_s"], "rad/s", (), "I"))
    for s in ("front_model_current", "rear_model_current", "axle_model_current"):
        ws = tuple(w for w in WHEELS if s.split('_')[0] in w) if not s.startswith("axle") else WHEELS
        result[s] = th["model_current_a"], "A_model_only", ws, "C_candidate"
    return result


def windows(result):
    front, rear = result["geo"]["first_front_entry_s"], first_rear_entry(result["geo"])
    if front is None or rear is None:
        raise ValueError("Missing entry: cannot label a pre-rear window")
    return [("zero", 0., 3.), ("startup", 3., 4.), ("approach", 4., front),
            ("front_only", front, rear), ("rear_to_acceleration", rear, 15.),
            ("acceleration_to_16", 15., 16.), ("after_16", 16., 30.)]


def stats(values):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    return dict(n=len(v), mean=float(np.mean(v)) if len(v) else None,
                rms=float(np.sqrt(np.mean(v*v))) if len(v) else None,
                max_abs=float(np.max(abs(v))) if len(v) else None)


def window_rows(result, f, phase):
    rows = []
    signals = [s for s in f if s.endswith(("_error", "_residual", "_model_current"))]
    signals += ["imu_ax_m_s2", "imu_short_change_m_s2", "yaw_residual_rad_s",
                "wheel_inertial_raw_m_s", "wheel_inertial_detrended_m_s"]
    for name, lo, hi in windows(result):
        d = f[(f.time_s >= lo - 1e-10) & (f.time_s < hi - 1e-10)]
        counts = {w: int(d[w + "_new"].sum()) for w in WHEELS}
        for signal in signals:
            rows.append(dict(run=result["run"].name, mode=f["mode"].iloc[0], phase_s=phase,
                             window=name, start_s=lo, end_exclusive_s=hi, signal=signal,
                             new_samples=json.dumps(counts), imu_updates=int(d.imu_new.sum()),
                             **stats(d[signal])))
    return rows


def compare_features(a, b, fa, fb, phase, cfg):
    rows, events = [], []
    front, rear = b["geo"]["first_front_entry_s"], first_rear_entry(b["geo"])
    mode = fb["mode"].iloc[0]
    for signal, (threshold, unit, ws, channel) in specs(cfg, mode).items():
        ev = descriptive_events(fb, fa, signal, threshold, ws, cfg)
        # Events are computed globally. Geometry is introduced only here.
        for event in ev:
            events.append(dict(pair=b["run"].name, mode=mode, phase_s=phase, signal=signal,
                               kind="offline_paired_difference_not_alarm", **event))
        confirmed = [e for e in ev if e["confirmation_s"] is not None]
        early = [e for e in confirmed if front <= e["first_s"] and e["earliest_send_s"] < rear]
        before = [e for e in confirmed if e["first_s"] < front]
        late = [e for e in confirmed if e["confirmation_s"] >= rear]
        send_late = [e for e in confirmed if front <= e["first_s"] and
                     e["confirmation_s"] < rear <= e["earliest_send_s"]]
        after = [e for e in confirmed if e['earliest_send_s'] >= rear]
        m = (fb.time_s >= front) & (fb.time_s < rear)
        delta = (fb[signal] - fa[signal]).to_numpy()
        st = stats(delta[m])
        rows.append(dict(pair=b["run"].name, mode=mode, phase_s=phase, signal=signal,
                         channel=channel, unit=unit, threshold=threshold,
                         first_front_s=front, first_rear_s=rear,
                         front_only_max_abs=st["max_abs"], front_only_rms=st["rms"],
                         first_crossing_s=ev[0]["first_s"] if ev else None,
                         first_confirmation_s=confirmed[0]["confirmation_s"] if confirmed else None,
                         early_confirmation_s=early[0]["confirmation_s"] if early else None,
                         early_send_s=early[0]["earliest_send_s"] if early else None,
                         first_possible_send_s=confirmed[0]['earliest_send_s'] if confirmed else None,
                         valid_pre_rear_send_s=early[0]['earliest_send_s'] if early else None,
                         after_rear_send_s=after[0]['earliest_send_s'] if after else None,
                         late_send_by_s=after[0]['earliest_send_s']-rear if after else None,
                         send_lead_to_first_rear_s=rear-early[0]['earliest_send_s'] if early else None,
                         early_events=len(early), pre_front_events=len(before), late_events=len(late),
                         confirmed_but_send_too_late_events=len(send_late),
                         classification=visibility_classification(ev, front, rear)))
    return rows, events


def physical_tables(a, b):
    rows, differences = [], []
    for r in (a, b):
        for label, lo, hi in windows(r):
            for w in WHEELS:
                d = r["wheel_trace"]
                d = d[(d.wheel == w) & (d.time_s >= lo) & (d.time_s < hi)]
                rows.append(dict(run=r["run"].name, window=label, wheel=w,
                                 mismatch_mean_m_s=float(d.signed_mismatch_m_s.mean()),
                                 mismatch_peak_m_s=float(d.signed_mismatch_m_s.abs().max()),
                                 encoder_error_mae_rad_s=float(d.target_minus_encoder_rad_s.abs().mean()),
                                 torque_mean_nm=float(d.submitted_torque_nm.mean()),
                                 contact_fraction=float(d.contact_detected.mean()),
                                 saturated_fraction=float(d.torque_saturated.mean())))
    for w in WHEELS:
        x, y = [r["wheel_trace"][r["wheel_trace"].wheel == w].reset_index(drop=True) for r in (a, b)]
        for signal in ("signed_mismatch_m_s", "target_minus_encoder_rad_s", "submitted_torque_nm"):
            d = y[signal] - x[signal]
            changed = np.flatnonzero(abs(d) > 1e-12)
            for label, lo, hi in windows(b):
                mask = (y.time_s >= lo) & (y.time_s < hi)
                differences.append(dict(pair=b["run"].name, wheel=w, signal=signal, window=label,
                                        first_numeric_difference_s=float(y.time_s.iloc[changed[0]]) if len(changed) else None,
                                        **stats(d[mask])))
    return rows, differences


def plot_timeline(r, f, out):
    fig, axes = plt.subplots(5, 1, figsize=(12, 12), sharex=True)
    axes[0].plot(r["trace"].end_s, r["trace"].reference_speed_m_s, "k--", label="Reference")
    axes[0].plot(r["trace"].end_s, r["trace"].actual_progress_speed_m_s, label="COM progress (offline)")
    for w in WHEELS:
        d = r["wheels"][r["wheels"].wheel == w]
        axes[1].plot(d.post_time_s, d.post_speed_rad_s, lw=.4, alpha=.6)
        new = f[w + "_new"] == 1
        axes[1].plot(f.time_s[new], f.loc[new, w + "_encoder_rad_s"], ".", ms=2, label=w)
    axes[2].plot(f.time_s, f.held_axle_residual, label="Held command-corrected")
    axes[2].plot(f.time_s, f.axle_residual, label="Past-time aligned")
    axes[3].plot(f.time_s, f.imu_ax_m_s2, label="Specific force (gravity included)")
    axes[4].plot(f.time_s, f.front_model_current, label="Front model current")
    axes[4].plot(f.time_s, f.rear_model_current, label="Rear model current")
    for ax, unit in zip(axes, ["m/s", "rad/s", "rad/s", "m/s^2", "A (model)"]):
        for t, color, style in [(r["geo"]["first_front_entry_s"], "green", ":"),
                                (first_rear_entry(r["geo"]), "red", "--"), (15., "black", ":")]:
            ax.axvline(t, color=color, ls=style, lw=.8)
        ax.set_ylabel(unit); ax.legend(fontsize=8, loc="best"); ax.grid(alpha=.2)
    axes[-1].set_xlabel("Formal time [s]; green=first front, red=FIRST rear, black=acceleration (offline)")
    fig.suptitle(r["run"].name + ": raw physics and received evidence; no online event cues")
    fig.tight_layout(); fig.savefig(out / (r["run"].name + "_timeline.png"), dpi=140); plt.close(fig)


def plot_zoom(a, b, fa, fb, visibility, out):
    front, rear = b["geo"]["first_front_entry_s"], first_rear_entry(b["geo"])
    fig, axes = plt.subplots(6, 1, figsize=(13, 15), sharex=True)
    for r, f, color in ((a, fa, "#0072b2"), (b, fb, "#d55e00")):
        name = r["run"].name
        for axis, ws, style in (("front", WHEELS[:2], "-"), ("rear", WHEELS[2:], "--")):
            d = r["wheel_trace"][r["wheel_trace"].wheel.isin(ws)].groupby("time_s").signed_mismatch_m_s.mean()
            axes[0].plot(d.index, d, style, color=color, lw=.65, label=name + " " + axis)
        axes[1].plot(f.time_s, f.axle_residual, color=color, lw=.8, label=name + " aligned")
        axes[1].plot(f.time_s, f.held_axle_residual, color=color, ls=":", lw=.6, label=name + " held")
        for w in WHEELS[:2]:
            new = f[w + "_new"] == 1
            axes[2].plot(f.time_s[new], f.loc[new, w + "_encoder_rad_s"], ".", ms=3, color=color)
        axes[2].plot(f.time_s, f.front_left_command_rad_s, "k--", lw=.5)
        axes[3].plot(f.time_s, f.imu_ax_m_s2, color=color, label=name)
        axes[4].plot(f.time_s, f.wheel_inertial_detrended_m_s, color=color, label=name + " detrended proxy")
        axes[5].plot(f.time_s, f.axle_model_current, color=color, label=name + " model front-rear")
    relevant = visibility[(visibility.pair == b["run"].name) & (visibility["mode"] == "enhanced") &
                          (visibility.phase_s == 0) & visibility.early_send_s.notna()]
    for _, row in relevant.iterrows():
        axis = axes[5] if row.channel == "C_candidate" else axes[3] if row.channel == "I" else axes[1]
        axis.axvline(row.early_send_s, color="#009e73", ls="-.", lw=.8)
        axis.plot(row.early_send_s, 0, "v", color="#009e73", ms=5)
    for ax, unit in zip(axes, ["R omega - ds/dt\n[m/s] (truth)", "Axle residual\n[rad/s]", "Received front\n[rad/s]",
                               "IMU specific force\n[m/s^2]", "Delta-v proxy\n[m/s] (NOT slip)", "Model axle current\n[A], NOT Iq"]):
        # Autoscale on the displayed interval, not the later 0.20m/s excitation.
        visible = []
        for line in ax.lines:
            x, y = np.asarray(line.get_xdata()), np.asarray(line.get_ydata())
            if len(x) != len(y) or len(x) < 3: continue
            visible.extend(y[(x >= front-.5) & (x <= rear+.25) & np.isfinite(y)])
        if visible:
            low, high = min(visible), max(visible)
            pad = max((high-low)*.12, 1e-5)
            ax.set_ylim(low-pad, high+pad)
        ax.axvline(front, color="green", ls=":"); ax.axvline(rear, color="red", ls="--")
        ax.set_xlim(front - .5, rear + .25); ax.set_ylabel(unit); ax.grid(alpha=.2)
        if ax.get_legend_handles_labels()[0]: ax.legend(fontsize=7, loc="best", ncol=2)
    axes[-1].set_xlabel("Formal time [s]; dots=received fresh values; triangles=earliest paired-evidence send, NOT alarm")
    fig.suptitle(b["run"].name + ": first-front to FIRST-rear window; 1ms geometry estimates")
    fig.tight_layout(); fig.savefig(out / (b["run"].name + "_preentry_zoom.png"), dpi=160); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--runs", nargs="+")
    args = p.parse_args()
    cfg = read(MODULE / "preentry_analysis.json")
    names = args.runs or cfg["runs"]
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    shutil.copy2(MODULE / "preentry_analysis.json", args.output / "analysis_config.json")
    node2 = read(MODULE / "axle_traction.json")
    for k in ("visibility_thresholds", "visibility_min_span_s", "visibility_min_fresh_samples_per_wheel"):
        assert cfg[k] == node2[k], "Historical descriptive criteria must not change"
    audit = dict(head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
                 status=subprocess.check_output(["git", "status", "--short"], cwd=REPO, text=True),
                 root=str(args.root.resolve()), analysis_config_sha256=digest(MODULE / "preentry_analysis.json"),
                 missing=[], runs={}, physical_experiments_this_stage=0)
    rows, windows_all, events_all, vis_all, wheel_events = [], [], [], [], []
    physical, physical_diff, quality, sensor_sets, confounds, confound_events = [], [], [], [], [], []
    frozen = {p.name: digest(p) for p in args.root.iterdir() if p.is_file()}
    ref = args.root.parents[1] / "cobra_flex_ground_stop/20261210_node1_kp_x2_r1/G01_kp_x2"
    usd = Path("/home/chja/myproject/CobraFlex_5Body.usd")
    audit["current_usd_sha256"] = digest(usd) if usd.exists() else None
    write_json(args.output / "input_audit.json", audit)
    for dry in [n for n in names if "_D" in n]:
        oil = dry.replace("_D", "_O")
        if oil not in names: continue
        audit.setdefault("seals", {})[dry] = seal_audit(args.root, dry, oil)
        loaded = []
        for n in (dry, oil):
            run = args.root / n
            old_hash = args.root / "analysis_final" / n / "raw_hashes.json"
            if not run.exists() or not old_hash.exists():
                audit["missing"].append(str(run if not run.exists() else old_hash)); continue
            hashes = read(old_hash)
            for filename, expected in hashes.items():
                if not (run / filename).is_file(): raise FileNotFoundError(run / filename)
                if digest(run / filename) != expected: raise ValueError("Changed historical input: " + str(run / filename))
            # Reuse full CSV, sample/receive and physics/control validation. Writes only NEW output.
            r = analyze(run, args.output / "truth_audit" / n)
            assert read(run / "config.json") == read(ref / "config.json")
            assert r["meta"]["usd_sha256"] == audit["current_usd_sha256"]
            for artifact in ("events_slope.json", "events_horizontal.json"):
                assert read(args.output / "truth_audit" / n / artifact) == read(args.root / "analysis_final" / n / artifact)
            assert r["geo"]["entry_s"] == read(args.root / "analysis_final" / n / "geometry_events.json")["entry_s"]
            audit["runs"][n] = dict(raw_sha256=hashes, original_commit=r["meta"]["git_commit"],
                                   rows={"physics_truth":len(r["truth"]), "physics_steps":len(r["wheels"]),
                                         "deployment":len(r["deploy"])}, termination=r["meta"]["termination_reason"],
                                   history_hashes_match=True, old_failure_regression=True,
                                   frozen_reference_matches=True, protocol=protocol_audit(r))
            s = dict(r["summary"], first_rear_entry_s=first_rear_entry(r["geo"]))
            s["front_to_first_rear_s"] = s["first_rear_entry_s"] - s["first_front_entry_s"]
            rows.append(s)
            for w, evs in r["geo"]["per_wheel"].items():
                for e in evs: wheel_events.append(dict(run=n, wheel=w, **e))
            loaded.append(r)
            print("Audited " + n, flush=True)
        if len(loaded) != 2: continue
        a, b = loaded
        check = pair(a, b, args.output)
        assert all(check["gates"].values())
        ph, pdiff = physical_tables(a, b); physical += ph; physical_diff += pdiff
        zero_features = {}
        for phase in cfg["sampling_phase_offsets_s"]:
            observations = []
            for r in (a, b):
                feedback = read(r["run"] / "criteria.json")["feedback"]
                d, packets = resample(r["wheels"], r["deploy"], feedback, phase)
                observations.append(d)
            for mode in ("enhanced", "standard"):
                ff = []
                for r, d in zip((a, b), observations):
                    f = features(d, cfg, mode)
                    ff.append(f)
                    f.insert(0, "run", r["run"].name); f.insert(1, "phase_s", phase)
                    f.to_csv(args.output / (r["run"].name + "_" + mode + "_" + str(phase) + "_features.csv"), index=False)
                    windows_all += window_rows(r, f, phase)
                    if phase == 0:
                        for w in WHEELS:
                            t = f.loc[f[w+"_new"] == 1, "time_s"]
                            quality.append(dict(run=r["run"].name, mode=mode, wheel=w,
                                first_valid_s=float(f.loc[f[w+"_valid"]==1, "time_s"].min()),
                                independent_updates=int(len(t)), held_rows=int(((f[w+"_valid"]==1)&(f[w+"_new"]==0)).sum()),
                                invalid_rows=int((f[w+"_valid"]==0).sum()), max_new_gap_s=float(t.diff().max()),
                                max_age_s=float(f[w+"_age_s"].max()), max_sample_span_s=float(f.wheel_sample_span_s.max())
                                if mode=="enhanced" else None))
                    if phase == 0 and mode == "enhanced":
                        zero_features[r["run"].name] = f
                        plot_timeline(r, f, args.output)
                        zero = f.copy()
                        for signal, (threshold, unit, ws, channel) in specs(cfg, mode).items():
                            zero[signal] = 0.
                            for e in descriptive_events(f, zero, signal, threshold, ws, cfg):
                                confound_events.append(dict(run=r["run"].name, signal=signal, unit=unit,
                                    role="absolute descriptive crossing; NOT a validated alarm", **e))
                vis, ev = compare_features(a, b, *ff, phase, cfg)
                vis_all += vis; events_all += ev
                for label, channels in (("W", ["W"]), ("W+I", ["W", "I"]),
                                        ("W+C", ["W", "C_candidate"]), ("W+I+C", ["W", "I", "C_candidate"]),
                                        ("I", ["I"]), ("C", ["C_candidate"])):
                    selected = [v for v in vis if v["channel"] in channels and v["early_send_s"] is not None]
                    first = min(selected, key=lambda v:v["early_send_s"]) if selected else None
                    sensor_sets.append(dict(pair=b["run"].name, mode=mode, phase_s=phase, sensors=label,
                        early_candidate=bool(first), earliest_send_s=first["early_send_s"] if first else None,
                        limiting_signal=first["signal"] if first else None,
                        lead_s=first["send_lead_to_first_rear_s"] if first else None,
                        caveat="paired descriptive difference; NOT alarm; C is hypothetical extension; standard timing simulated"))
        plot_zoom(a, b, zero_features[dry], zero_features[oil], pd.DataFrame(vis_all), args.output)
        for r in (a, b):
            f = zero_features[r["run"].name]
            for label, lo, hi in windows(r):
                m = (f.time_s >= lo) & (f.time_s < hi)
                for signal in ("held_axle_residual", "axle_residual", "imu_ax_m_s2", "imu_short_change_m_s2",
                               "wheel_inertial_raw_m_s", "wheel_inertial_detrended_m_s"):
                    confounds.append(dict(run=r["run"].name, window=label, signal=signal, **stats(f.loc[m, signal])))
        write_json(args.output / "input_audit.json", audit)
    for name, data in (("run_timeline", rows), ("wheel_events", wheel_events), ("signal_windows", windows_all),
                       ("pair_visibility", vis_all), ("physical_windows", physical), ("physical_pair_differences", physical_diff),
                       ("channel_quality", quality), ("sensor_combinations", sensor_sets), ("normal_confound_summary", confounds)):
        pd.DataFrame(data).to_csv(args.output / (name + ".csv"), index=False)
    write_json(args.output / "visibility_events.json", events_all)
    write_json(args.output / "absolute_confound_events.json", confound_events)
    # Consolidate only after causal processing; run labels never enter the extractor.
    paths = sorted(args.output.glob("*_features.csv"))
    if paths: pd.concat([pd.read_csv(f) for f in paths], ignore_index=True).to_csv(args.output / "causal_features.csv", index=False)
    for n, r in audit["runs"].items():
        assert all(digest(args.root/n/f) == h for f, h in r["raw_sha256"].items())
    assert all(digest(args.root/f) == h for f, h in frozen.items())
    audit.update(historical_root_sha256=frozen, raw_inputs_unchanged_after_analysis=True,
                 completed_pairs=len(rows)//2, status="complete" if len(rows)==len(names) else "partial_missing_inputs")
    write_json(args.output / "input_audit.json", audit)
    sources = [Path(__file__), MODULE/"preentry_features.py", MODULE/"preentry_analysis.json",
               REPO/"scripts/user/test_cobra_preentry.py"]
    (args.output / "source_snapshot").mkdir()
    for source in sources: shutil.copy2(source, args.output / "source_snapshot" / source.name)
    write_json(args.output / "receipt.json", dict(argv=sys.argv, started_unix_s=started, ended_unix_s=time.time(),
        python=sys.executable, numpy=np.__version__, pandas=pd.__version__,
        sources={str(s.relative_to(REPO)):digest(s) for s in sources}, physical_runs=0))
    print(json.dumps(dict(status=audit["status"], runs=len(rows), output=str(args.output)), indent=2))


if __name__ == "__main__":
    main()
