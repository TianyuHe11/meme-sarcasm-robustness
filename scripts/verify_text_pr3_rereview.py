"""Re-review checks for PR #3 revision 4365ddf against the reviewed 3a49aa8.

Scope: committed robustness artifacts only. No training, model inference,
downloads, checkout changes, or Test scoring. Standard library only.

Every input is read with `git show <pinned commit>:<path>` from this
repository's object store, so the result does not depend on the checked-out
branch or on any worktree. The pinned perturbation module is executed in
memory from 4365ddf (it imports only the standard library; checked below).

Label references come from the shared corrupted-text CSV in the pinned
commit. This script does not re-verify labels against the raw dataset.

Exit status: 0 only if every check group passes; 1 if any check fails;
2 on a usage error.
"""

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
OLD = "3a49aa86b21df06dbfb69a9418806a55d242e044"  # reviewed 2026-11-13
NEW = "4365ddf05187c3b234a65400d7301e8a1656724f"  # revision under re-review
R = "Team_Review/text/robustness"
N_SAMPLES = 699
NO_TEXT = "[NO_TEXT]"
METRIC_TOL = 1e-12  # recomputation tolerance for floats written by the same code path
# Prediction CSVs and error-analysis tables serialize the same probability with
# different float repr (e.g. 0.47880300879478455 vs 0.4788030087947845), so the
# cross-file probability check uses a tolerance and reports exact mismatches.
CROSS_FILE_PROB_TOL = 1e-12

# Expected run identities. Sources in NEW: the README robustness commands
# (`--run_id ...`), configs/*.json (model_name, seed, threshold, freeze_encoder),
# and evaluate_robustness.py (SPLIT = "validation"; freeze_encoder -> encoder_mode).
MODELS = {
    "finetuned_reference": {
        "run_id": "distilbert_finetuned_reference_seed42",
        "config": "configs/text_finetuned.json",
    },
    "frozen_seed42": {
        "run_id": "distilbert_frozen_seed42",
        "config": "configs/text_frozen.json",
    },
}

PRED_COLUMNS = ["sample_id", "true_label", "predicted_label", "probability_1",
                "model_name", "split", "seed", "run_id", "encoder_mode",
                "condition", "perturbation", "rate", "perturbation_seed"]
IDENTITY = ["model_name", "split", "seed", "run_id", "encoder_mode"]
METRICS = ["macro_f1", "macro_f1_degradation", "accuracy",
           "precision_0", "recall_0", "f1_0", "precision_1", "recall_1", "f1_1"]
CHANGE_TYPES = ["stayed_correct", "corruption_hurt", "corruption_helped", "stayed_wrong"]
OLD_EA_COMPARE_EXACT = ["true_label", "clean_predicted_label", "perturbed_predicted_label",
                        "clean_correct", "perturbed_correct", "change_type",
                        "original_text", "perturbed_text"]
EA_PROBS = ["clean_probability_1", "perturbed_probability_1"]


class CheckError(Exception):
    """Fatal input problem (missing file/column, duplicate key, bad value)."""


# ----------------------------------------------------------------- helpers

def git_bytes(*args):
    env = dict(os.environ, GIT_NO_LAZY_FETCH="1")
    res = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, env=env)
    if res.returncode != 0:
        raise CheckError(f"git {' '.join(args)} failed: {res.stderr.decode().strip()}")
    return res.stdout


def show(commit, path):
    return git_bytes("show", f"{commit}:{path}")


def read_csv(commit, path, required):
    text = show(commit, path).decode("utf-8")
    reader = csv.DictReader(io.StringIO(text, newline=""))
    header = reader.fieldnames or []
    missing = [c for c in required if c not in header]
    if missing:
        raise CheckError(f"{commit[:7]}:{path} missing columns {missing}")
    if len(set(header)) != len(header):
        raise CheckError(f"{commit[:7]}:{path} duplicate column names")
    return list(reader)


def unique_index(rows, key_fields, label):
    index = {}
    for row in rows:
        key = tuple(row[k] for k in key_fields)
        if key in index:
            raise CheckError(f"{label}: duplicate key {key}")
        index[key] = row
    return index


def to_label(value, label):
    if value not in ("0", "1"):
        raise CheckError(f"{label}: label {value!r} not in {{0, 1}}")
    return int(value)


def to_prob(value, label):
    p = float(value)
    if not math.isfinite(p) or not 0.0 <= p <= 1.0:
        raise CheckError(f"{label}: probability {value!r} not finite in [0, 1]")
    return p


def to_bool(value, label):
    if value not in ("True", "False"):
        raise CheckError(f"{label}: boolean {value!r} not True/False")
    return value == "True"


def metrics(y_true, y_pred):
    """Binary metrics with class order [0, 1]; zero_division -> 0.0 (sklearn default value)."""
    out = {}
    for c in (0, 1):
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[f"precision_{c}"], out[f"recall_{c}"], out[f"f1_{c}"] = prec, rec, f1
    out["macro_f1"] = (out["f1_0"] + out["f1_1"]) / 2
    out["accuracy"] = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)
    return out


def classify(clean_ok, pert_ok):
    if clean_ok and pert_ok:
        return "stayed_correct"
    if clean_ok:
        return "corruption_hurt"
    if pert_ok:
        return "corruption_helped"
    return "stayed_wrong"


class Group:
    """Collects failures; PASS only when every sub-check in the group passed."""

    def __init__(self, name):
        self.name, self.failures, self.notes = name, [], []

    def expect(self, cond, message):
        if not cond:
            self.failures.append(message)

    def note(self, message):
        self.notes.append(message)


# ------------------------------------------------------------ check groups

def check_pins(g, ctx):
    for sha in (OLD, NEW):
        resolved = git_bytes("rev-parse", f"{sha}^{{commit}}").decode().strip()
        g.expect(resolved == sha, f"{sha} resolves to {resolved}")
    src = show(NEW, "src/text/perturbations.py")
    imports = re.findall(r"^\s*(?:import|from)\s+([\w.]+)", src.decode(), re.M)
    g.expect(set(imports) <= {"hashlib", "random", "string"},
             f"perturbations.py imports beyond stdlib: {imports}")
    ns = {"__name__": "pr3_perturbations_4365ddf"}
    exec(compile(src, f"{NEW}:src/text/perturbations.py", "exec"), ns)
    ctx["perturb_text"] = ns["perturb_text"]
    g.expect(ns.get("NO_TEXT") == NO_TEXT, "NO_TEXT constant changed")
    protocol = json.loads(show(NEW, f"{R}/perturbation_protocol.json"))
    ctx["seed"] = protocol["perturbation_seed"]
    ctx["conditions"] = [(f"{p}_{int(r * 100)}pct", p, r)
                         for p in protocol["perturbations"] for r in protocol["rates"]]
    g.expect(len(ctx["conditions"]) == 9, "protocol does not define 3x3 conditions")
    ctx["cond_map"] = {"clean": ("none", 0.0), **{c: (p, r) for c, p, r in ctx["conditions"]}}
    g.expect(ns.get("PERTURBATION_SEED") == ctx["seed"],
             "module default seed differs from protocol perturbation_seed")
    for name, spec in MODELS.items():
        cfg = json.loads(show(NEW, spec["config"]))
        spec["model_name"] = cfg["model_name"]
        spec["seed"] = str(cfg["seed"])
        spec["threshold"] = float(cfg["threshold"])
        spec["encoder_mode"] = "frozen" if cfg["freeze_encoder"] else "fine_tuned"
        spec["split"] = "validation"
        readme = show(NEW, "Team_Review/text/README.md").decode()
        g.expect(f"evaluate_robustness --run_id {spec['run_id']}" in readme,
                 f"{name}: run_id not documented in README robustness commands")
        g.note(f"{name}: expected {[spec[k] for k in IDENTITY]}, threshold {spec['threshold']}")
    g.note(f"perturbation_seed {ctx['seed']}; conditions {[c[0] for c in ctx['conditions']]}")


def check_shared_csv(g, ctx):
    path = f"{R}/corrupted_validation_text.csv"
    old_b, new_b = show(OLD, path), show(NEW, path)
    g.expect(old_b == new_b, "corrupted CSV bytes differ between 3a49aa8 and 4365ddf")
    g.note(f"sha256 {hashlib.sha256(new_b).hexdigest()}")
    rows = read_csv(NEW, path, ["sample_id", "true_label", "original_text", "perturbed_text",
                                "perturbation", "rate", "perturb_seed"])
    g.expect(len(rows) == 9 * N_SAMPLES, f"{len(rows)} rows, expected {9 * N_SAMPLES}")
    by_cond = {}
    for row in rows:
        cond = f"{row['perturbation']}_{int(round(float(row['rate']) * 100))}pct"
        by_cond.setdefault(cond, []).append(row)
    expected = {c for c, _, _ in ctx["conditions"]}
    g.expect(set(by_cond) == expected, f"condition set {sorted(by_cond)} != protocol")
    first = None
    labels = {}
    for cond, crs in by_cond.items():
        ids = [r["sample_id"] for r in crs]
        g.expect(len(ids) == N_SAMPLES and len(set(ids)) == N_SAMPLES,
                 f"{cond}: {len(ids)} rows / {len(set(ids))} unique ids")
        if first is None:
            first = ids
        g.expect(ids == first, f"{cond}: sample_id order differs from first condition")
        for r in crs:
            lab = to_label(r["true_label"], f"shared CSV {cond}")
            g.expect(labels.setdefault(r["sample_id"], lab) == lab,
                     f"{r['sample_id']}: true_label differs across conditions")
    seeds = {r["perturb_seed"] for r in rows}
    g.expect(seeds == {str(ctx["seed"])}, f"perturb_seed values {seeds}")
    mism = 0
    for r in rows:
        regen = ctx["perturb_text"](text=r["original_text"], sample_id=r["sample_id"],
                                    perturbation=r["perturbation"], rate=float(r["rate"]),
                                    seed=int(r["perturb_seed"]))
        mism += regen != r["perturbed_text"]
    g.expect(mism == 0, f"{mism} perturbed texts do not regenerate")
    g.note(f"{len(rows)} rows regenerated with explicit seed; {mism} mismatches")
    ctx["shared"] = {c: unique_index(crs, ["sample_id"], f"shared {c}") for c, crs in by_cond.items()}
    ctx["ids"], ctx["labels"] = first, labels
    ctx["unchanged"] = {c: sum(r["original_text"] == r["perturbed_text"] for r in crs)
                        for c, crs in by_cond.items()}
    g.note(f"unchanged per condition {ctx['unchanged']}")


def check_no_text(g, ctx):
    bad = []
    for text in [None, "", "  ", "\t\n", NO_TEXT, f" {NO_TEXT} "]:
        for _, p, _ in ctx["conditions"]:
            for rate in (0.05, 0.1, 0.2, 1.0):
                out = ctx["perturb_text"](text=text, sample_id="validation_000001",
                                          perturbation=p, rate=rate, seed=ctx["seed"])
                if out != NO_TEXT:
                    bad.append((text, p, rate, out))
    g.expect(not bad, f"placeholder changed: {bad[:5]}")
    g.note("6 missing-text inputs x 3 perturbations x 4 rates")


def check_predictions(g, ctx, name):
    spec = MODELS[name]
    folder = f"{R}/predictions/{name}"
    listed = set(git_bytes("ls-tree", "--name-only", NEW, f"{folder}/").decode().split())
    expected_files = {f"{folder}/predictions_clean.csv"} | {
        f"{folder}/predictions_{c}.csv" for c, _, _ in ctx["conditions"]}
    g.expect(listed == expected_files, f"prediction files {sorted(listed ^ expected_files)} differ")
    preds = {}
    for cond, pert, rate in [("clean", "none", 0.0)] + ctx["conditions"]:
        label = f"{name}/{cond}"
        rows = read_csv(NEW, f"{folder}/predictions_{cond}.csv", PRED_COLUMNS)
        ids = [r["sample_id"] for r in rows]
        g.expect(len(rows) == N_SAMPLES and len(set(ids)) == N_SAMPLES,
                 f"{label}: {len(rows)} rows / {len(set(ids))} unique ids")
        g.expect(ids == ctx["ids"], f"{label}: sample_id set/order differs from shared CSV")
        bad_thr = 0
        for r in rows:
            t = to_label(r["true_label"], label)
            p = to_label(r["predicted_label"], label)
            prob = to_prob(r["probability_1"], label)
            g.expect(ctx["labels"].get(r["sample_id"]) == t, f"{label}: {r['sample_id']} label mismatch")
            bad_thr += p != int(prob >= spec["threshold"])
            meta = {k: r[k] for k in IDENTITY + ["condition", "perturbation", "rate", "perturbation_seed"]}
            want = {**{k: spec[k] for k in IDENTITY}, "condition": cond, "perturbation": pert,
                    "perturbation_seed": str(ctx["seed"])}
            if any(meta[k] != v for k, v in want.items()) or float(meta["rate"]) != rate:
                g.expect(False, f"{label}: metadata {meta} != expected {want}, rate {rate}")
                break
        g.expect(bad_thr == 0, f"{label}: {bad_thr} predictions violate probability_1 >= threshold")
        preds[cond] = unique_index(rows, ["sample_id"], label)
    ctx.setdefault("preds", {})[name] = preds


def check_summary(g, ctx, name):
    spec, preds = MODELS[name], ctx["preds"][name]
    rows = read_csv(NEW, f"{R}/{name}_robustness_summary.csv",
                    IDENTITY + ["condition", "perturbation", "rate", "perturbation_seed", "perturb_seed",
                                "n_samples", "n_unchanged", "unchanged_fraction"] + METRICS)
    idx = unique_index(rows, ["condition"], f"{name} summary")
    want = {"clean"} | {c for c, _, _ in ctx["conditions"]}
    g.expect(set(c for (c,) in idx) == want, f"summary conditions {sorted(c for (c,) in idx)}")
    rec = {}
    for (cond,), r in idx.items():
        p = preds[cond]
        ids = ctx["ids"]
        rec[cond] = metrics([int(p[(i,)]["true_label"]) for i in ids], [int(p[(i,)]["predicted_label"]) for i in ids])
    worst = 0.0
    for (cond,), r in idx.items():
        g.expect(all(r[k] == spec[k] for k in IDENTITY), f"{name}/{cond}: identity {[r[k] for k in IDENTITY]}")
        g.expect((r["perturbation"], float(r["rate"])) == ctx["cond_map"][cond],
                 f"{name}/{cond}: perturbation/rate {r['perturbation']}/{r['rate']} do not match condition")
        g.expect(r["perturbation_seed"] == r["perturb_seed"] == str(ctx["seed"]), f"{name}/{cond}: seed fields")
        g.expect(r["n_samples"] == str(N_SAMPLES), f"{name}/{cond}: n_samples {r['n_samples']}")
        exp_unch = N_SAMPLES if cond == "clean" else ctx["unchanged"][cond]
        g.expect(int(r["n_unchanged"]) == exp_unch, f"{name}/{cond}: n_unchanged {r['n_unchanged']} != {exp_unch}")
        g.expect(abs(float(r["unchanged_fraction"]) - exp_unch / N_SAMPLES) <= METRIC_TOL,
                 f"{name}/{cond}: unchanged_fraction")
        m = dict(rec[cond], macro_f1_degradation=rec["clean"]["macro_f1"] - rec[cond]["macro_f1"])
        for k in METRICS:
            d = abs(float(r[k]) - m[k])
            worst = max(worst, d)
            g.expect(d <= METRIC_TOL, f"{name}/{cond}: {k} saved {r[k]} vs recomputed {m[k]}")
    g.note(f"10 conditions x {len(METRICS)} metrics; max |saved - recomputed| = {worst:.3g} (tol {METRIC_TOL})")
    ctx.setdefault("summary", {})[name] = idx


def check_summary_vs_old(g, ctx, name):
    old = unique_index(read_csv(OLD, f"{R}/{name}_robustness_summary.csv", ["condition"] + METRICS),
                       ["condition"], f"{name} old summary")
    new = ctx["summary"][name]
    g.expect(set(old) == set(new), f"old/new summary condition sets differ")
    n_diff, worst = 0, 0.0
    for key in set(old) & set(new):
        for k in METRICS:
            d = abs(float(old[key][k]) - float(new[key][k]))
            n_diff += d != 0.0
            worst = max(worst, d)
    g.expect(n_diff == 0, f"{n_diff} metric values not exactly equal; max |diff| {worst:.3g}")
    g.note(f"exact float comparison of {len(METRICS)} metrics x {len(new)} conditions: "
           f"{n_diff} differ, max |diff| {worst:.3g}")


def check_error_analysis(g, ctx, name):
    spec, preds = MODELS[name], ctx["preds"][name]
    path = f"{R}/{name}_error_analysis.csv"
    base = ["condition", "sample_id"] + OLD_EA_COMPARE_EXACT + EA_PROBS
    old = unique_index(read_csv(OLD, path, base), ["condition", "sample_id"], f"{name} old EA")
    new_rows = read_csv(NEW, path, base + IDENTITY + ["perturbation", "rate", "perturbation_seed",
                                                      "probability_change", "text_unchanged"])
    new = unique_index(new_rows, ["condition", "sample_id"], f"{name} new EA")
    want_keys = {(c, i) for c, _, _ in ctx["conditions"] for i in ctx["ids"]}
    g.expect(set(old) == want_keys, f"old EA keys: {len(old)}, expected {len(want_keys)}")
    g.expect(set(new) == want_keys, f"new EA keys: {len(new)}, expected {len(want_keys)}")

    # old vs new, per sample
    field_diff, prob_diff, prob_worst = Counter(), Counter(), 0.0
    for key in want_keys & set(old) & set(new):
        for k in OLD_EA_COMPARE_EXACT:
            field_diff[k] += old[key][k] != new[key][k]
        for k in EA_PROBS:
            d = abs(float(old[key][k]) - float(new[key][k]))
            prob_diff[k] += d != 0.0
            prob_worst = max(prob_worst, d)
    g.expect(sum(field_diff.values()) == 0, f"old vs new field differences {dict(field_diff)}")
    g.expect(sum(prob_diff.values()) == 0,
             f"old vs new probabilities not exactly equal {dict(prob_diff)}; max |diff| {prob_worst:.3g}")
    g.note(f"old vs new over {len(want_keys)} rows: field diffs {dict(field_diff)}; "
           f"probabilities unequal as parsed floats {dict(prob_diff)}, max |diff| {prob_worst:.3g}")

    # clean result repeated across conditions must be identical within each version
    for label, table in (("old", old), ("new", new)):
        incons = 0
        for i in ctx["ids"]:
            vals = {(table[(c, i)]["clean_predicted_label"], table[(c, i)]["clean_probability_1"])
                    for c, _, _ in ctx["conditions"] if (c, i) in table}
            incons += len(vals) > 1
        g.expect(incons == 0, f"{label} EA: {incons} samples with inconsistent clean results across conditions")

    # new EA against new predictions, shared CSV and re-derived fields
    counts = {c: Counter() for c, _, _ in ctx["conditions"]}
    unch = Counter()
    bad = Counter()
    xf_inexact, xf_worst = 0, 0.0

    def prob_matches(saved, table_value):
        nonlocal xf_inexact, xf_worst
        d = abs(float(saved) - float(table_value))
        xf_inexact += d != 0.0
        xf_worst = max(xf_worst, d)
        return d <= CROSS_FILE_PROB_TOL

    for (cond, sid), r in new.items():
        pert = cond.rsplit("_", 1)[0]
        rate = int(cond.rsplit("_", 1)[1][:-3]) / 100
        clean, pp, sh = preds["clean"][(sid,)], preds[cond][(sid,)], ctx["shared"][cond][(sid,)]
        t = to_label(r["true_label"], f"{name} EA")
        cp, pp_lab = to_label(r["clean_predicted_label"], name), to_label(r["perturbed_predicted_label"], name)
        bad["identity"] += any(r[k] != MODELS[name][k] for k in IDENTITY) or r["perturbation"] != pert \
            or float(r["rate"]) != rate or r["perturbation_seed"] != str(ctx["seed"])
        bad["true_label"] += t != ctx["labels"][sid] or clean["true_label"] != r["true_label"]
        bad["clean_vs_predictions"] += clean["predicted_label"] != r["clean_predicted_label"] \
            or not prob_matches(clean["probability_1"], r["clean_probability_1"])
        bad["perturbed_vs_predictions"] += pp["predicted_label"] != r["perturbed_predicted_label"] \
            or not prob_matches(pp["probability_1"], r["perturbed_probability_1"])
        bad["texts_vs_shared_csv"] += r["original_text"] != sh["original_text"] \
            or r["perturbed_text"] != sh["perturbed_text"]
        c_ok, p_ok = cp == t, pp_lab == t
        bad["correct_flags"] += to_bool(r["clean_correct"], name) != c_ok or to_bool(r["perturbed_correct"], name) != p_ok
        ct = classify(c_ok, p_ok)
        bad["change_type"] += r["change_type"] != ct
        pc = float(r["probability_change"])  # finite first: NaN would slip past a "> tol" test
        bad["probability_change"] += not math.isfinite(pc) or not (
            abs(pc - (float(r["perturbed_probability_1"]) - float(r["clean_probability_1"]))) <= METRIC_TOL)
        tu = sh["original_text"] == sh["perturbed_text"]
        bad["text_unchanged"] += to_bool(r["text_unchanged"], name) != tu
        counts[cond][ct] += 1
        unch[cond] += tu
    g.expect(sum(bad.values()) == 0, f"new EA re-derivation failures {dict(bad)}")
    g.note(f"new EA re-derivation failures by field: {dict(bad)}")
    g.note(f"EA vs prediction CSV probabilities: {xf_inexact} not equal as parsed floats, "
           f"max |diff| {xf_worst:.3g} (tolerance {CROSS_FILE_PROB_TOL})")
    ctx.setdefault("derived_counts", {})[name] = (counts, unch)


def check_error_summary(g, ctx, name):
    spec = MODELS[name]
    counts, unch = ctx["derived_counts"][name]
    path = f"{R}/{name}_error_summary.csv"
    new = unique_index(read_csv(NEW, path, IDENTITY + ["condition", "perturbation", "rate", "perturbation_seed",
                                                       "n_samples", "n_unchanged", "unchanged_fraction"] + CHANGE_TYPES),
                       ["condition"], f"{name} error summary")
    old = unique_index(read_csv(OLD, path, ["condition"] + CHANGE_TYPES), ["condition"], f"{name} old error summary")
    want = {(c,) for c, _, _ in ctx["conditions"]}
    g.expect(set(new) == want and set(old) == want, "error summary condition sets differ from protocol")
    for (cond,), r in new.items():
        g.expect(all(r[k] == spec[k] for k in IDENTITY), f"{cond}: identity")
        g.expect((r["perturbation"], float(r["rate"])) == ctx["cond_map"][cond],
                 f"{cond}: perturbation/rate {r['perturbation']}/{r['rate']} do not match condition")
        g.expect(r["perturbation_seed"] == str(ctx["seed"]), f"{cond}: perturbation_seed")
        g.expect(r["n_samples"] == str(N_SAMPLES), f"{cond}: n_samples")
        g.expect(int(r["n_unchanged"]) == unch[cond] == ctx["unchanged"][cond], f"{cond}: n_unchanged")
        g.expect(int(ctx["summary"][name][(cond,)]["n_unchanged"]) == unch[cond], f"{cond}: robustness vs error summary n_unchanged")
        g.expect(abs(float(r["unchanged_fraction"]) - unch[cond] / N_SAMPLES) <= METRIC_TOL, f"{cond}: unchanged_fraction")
        got = {k: int(r[k]) for k in CHANGE_TYPES}
        g.expect(got == {k: counts[cond][k] for k in CHANGE_TYPES}, f"{cond}: counts {got} != re-derived {dict(counts[cond])}")
        g.expect(sum(got.values()) == N_SAMPLES, f"{cond}: change-type counts sum to {sum(got.values())}")
        if (cond,) in old:
            g.expect(got == {k: int(old[(cond,)][k]) for k in CHANGE_TYPES}, f"{cond}: counts differ from 3a49aa8")


# --------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.parse_args(argv)

    print("PR #3 re-review verification")
    print(f"old commit: {OLD}")
    print(f"new commit: {NEW}")
    try:
        head = git_bytes("rev-parse", "HEAD").decode().strip()
    except CheckError as exc:
        head = f"unavailable ({exc})"
    print(f"checker repository HEAD: {head} (inputs are read from the pinned commits, not this checkout)")
    print(f"checker sha256: {hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}")
    print(f"python: {sys.executable} {platform.python_version()}")
    print("scope: committed artifacts only; no training, inference, or raw-dataset label check\n")

    ctx = {}
    plan = [("pinned commits, protocol and expected identities", check_pins, None),
            ("shared corrupted CSV: bytes, completeness, labels, regeneration", check_shared_csv, None),
            ("[NO_TEXT] preservation", check_no_text, None)]
    for name in MODELS:
        plan += [(f"{name}: prediction files, ids, labels, probabilities, threshold, metadata", check_predictions, name),
                 (f"{name}: robustness summary recomputation and degradation", check_summary, name),
                 (f"{name}: robustness summary metrics vs 3a49aa8", check_summary_vs_old, name),
                 (f"{name}: per-sample error analysis vs 3a49aa8 and re-derivation", check_error_analysis, name),
                 (f"{name}: error summary counts and unchanged texts", check_error_summary, name)]

    failed = 0
    for title, fn, arg in plan:
        g = Group(title)
        try:
            fn(g, ctx) if arg is None else fn(g, ctx, arg)
        except Exception as exc:  # any error fails the group; never downgraded to a note
            g.failures.append(f"ERROR {type(exc).__name__}: {exc}")
        status = "PASS" if not g.failures else "FAIL"
        failed += status == "FAIL"
        print(f"[{status}] {title}")
        for n in g.notes:
            print(f"    - {n}")
        for f in g.failures[:20]:
            print(f"    ! {f}")
        if len(g.failures) > 20:
            print(f"    ! ... {len(g.failures) - 20} more failures")

    print(f"\nRESULT: {len(plan) - failed}/{len(plan)} groups passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
