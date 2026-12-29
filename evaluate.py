"""
evaluate.py
===========
Risk of the nominal filter F_theta and the corrected filter F_corr (paper
Problem 1) on the data of a SHIFTED policy, plus the empirical label rates
alpha / beta (paper Table 1).  Optionally the two baselines (baselines/) are
evaluated next to the DPF:
    PF         perception point estimate + conventional particle filter
    KalmanNet  Latent-KalmanNet: DPF encoder architecture + 128 -> 3 latent, trained
               end-to-end with the KalmanNet gain (as in the MountainCar version)

What is evaluated
-----------------
The filters are assessed ONLY on trajectories of a shifted policy (never on the
policy they were trained on).  In-distribution (ID) and out-of-distribution (OOD)
are properties of time steps, not of datasets: a time step of the shifted policy
is ID if its state (and hence its image) was visited in the model's training set,
OOD otherwise (state_support.py: (x, theta) grid cells holding >= --support-min-share
of the model's training poses; images are rendered with the same blur / contrast
conditions for both policies, so an image is novel exactly when its pose is).  The
risk is reported on the ID time steps, the OOD time steps and all time steps of the
shifted data.  These are ground-truth labels, not the detector labels z_x / z_y.

Every filter is run on WHOLE trajectories from t = 0 (the ID / OOD split is applied
to the per-step errors afterwards), and the risk is the paper's R_P (eq. 2): the
mean over time steps of the squared pose error of the weighted particle mean,
    ||F(h_t) - x_t||^2 = dx^2 + dtheta^2      (theta: circular mean, wrapped)
reported as  R (pose),  x = mean dx^2 (m^2),  theta = mean dtheta^2 (rad^2), per
group (ID / OOD / all), with se = standard error over trajectories (ratio estimator).

Two modes
---------
Single policy (one --split / --checkpoint): the shifted data comes from
--ood-split (its train + test files) and / or --ood-glob (required).

Cross evaluation (two of each: --split A B --checkpoint A B --coverage A B):
one DPF + one coverage model per policy (e.g. right and left).  Each policy's
original and corrected model is evaluated on the OTHER policy's data (its test
files; --shifted-files all uses its train + test files), with the other policy's
DPF (trained on that data) run as the reference, together with the other
policy's baselines if given.  ID / OOD of a time step always refer to the
training set of the evaluated model, also on the reference rows.

Results are printed AND saved under --out-dir:
    report.txt     everything printed to the terminal
    results.csv    one row per (model, evaluated data, filter), ID / OOD / all columns
    results.json   the same rows + label tables + ID supports + the run's arguments

Usage
-----
  # cross evaluation, right <-> left, with baselines
  python evaluate.py --split splits/split_cartpole_right_decoupled_blur.json splits/split_cartpole_left_decoupled_blur.json --checkpoint output/checkpoints/best_model_right.pt output/checkpoints/best_model_left.pt --coverage   output/checkpoints/coverage_right.pt output/checkpoints/coverage_left.pt --pf-perception output/baselines/pf/checkpoints/perception_right.pt output/baselines/pf/checkpoints/perception_left.pt --kalmannet  output/baselines/kalmannet/checkpoints/kalmannet_right.pt output/baselines/kalmannet/checkpoints/kalmannet_left.pt --ablations no_zx no_zy no_rates --gated --out-dir output/eval_cross

  # single policy
  python evaluate.py --split splits/split_cartpole_right_decoupled_blur.json \
      --checkpoint output/checkpoints/best_model_right.pt \
      --coverage   output/checkpoints/coverage_right.pt \
      --ood-split  splits/split_cartpole_left_decoupled_blur.json \
      --gated \
      --max-files 2000
      --
    
      
      [--betas 0.1 0.3 0.5 0.7 0.9] [--ablations no_zx no_zy no_rates] \
      [--num-particles 200] [--repeats 3] [--refit-coverage]

--names sets the policy names (default: "left"/"right" if the split file name
contains it, else the file stem).  In the per-policy lists (--coverage,
--pf-perception, --pf-noise, --kalmannet) "none" skips that policy's entry.
--pf-noise defaults to meas_noise<suffix>.json beside each perception checkpoint.
--betas sweeps the beta hyper-parameter (default: coverage.beta of the config).
--gated adds the OOD-gated filter (same checkpoint; on OOD images the proposer
is off and OOD-state particles get the mean likelihood of the ID particles,
on ID images the learned likelihood is used for every particle; see
dpf.DifferentiableParticleFilter._gating_active).
--ablations adds variants at the default beta with
    no_zx    every state treated as ID
    no_zy    every image treated as ID
    no_rates (1-beta)/(1-alpha) and beta/alpha replaced by 1
If a coverage file is missing or --refit-coverage is given, the coverage model
is re-fitted from the training trajectories of the split (and saved there).
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from coverage import CoverageModel, beta_note, config_beta, encode_files, manifest_files, print_label_tables
from state_support import add_support_args, support_from_args
from train import build_dpf, load_config

ABLATIONS = {"no_zx": "use_zx", "no_zy": "use_zy", "no_rates": "use_rates"}
BASELINE_LABELS = {"pf": "PF baseline", "kalmannet": "Latent-KalmanNet"}
ROOT = Path(__file__).resolve().parent
GROUPS = ("id", "ood", "all")


# ── argument helpers ───────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Risk of the nominal vs corrected DPF (+ baselines)",
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument("--split", nargs="+", required=True,
                   help="Split(s) the checkpoint(s) were trained on; two = cross evaluation")
    p.add_argument("--checkpoint", nargs="+", required=True, help="DPF checkpoint per split")
    p.add_argument("--coverage", nargs="*", default=None, help="coverage.pt per split")
    p.add_argument("--names", nargs="*", default=None, help="policy name per split")
    p.add_argument("--pf-perception", nargs="*", default=None,
                   help="PF baseline: perception checkpoint per split")
    p.add_argument("--pf-noise", nargs="*", default=None,
                   help="PF baseline: tuned measurement-noise JSON per split")
    p.add_argument("--kalmannet", nargs="*", default=None,
                   help="Latent-KalmanNet checkpoint per split")
    p.add_argument("--config", default="config/config.yaml")
    p.add_argument("--ood-split", default=None,
                   help="Single-policy mode: manifest of the shifted policy (train + test files)")
    p.add_argument("--ood-glob", default=None,
                   help="Single-policy mode: glob of extra .npz trajectories from a shifted policy")
    p.add_argument("--shifted-files", choices=["test", "all"], default="test",
                   help="Cross mode: which files of the other split are evaluated")
    p.add_argument("--betas", type=float, nargs="*", default=None,
                   help="beta values to sweep (default: coverage.beta of --config)")
    p.add_argument("--ablations", nargs="*", default=[], choices=sorted(ABLATIONS),
                   help="Ablation variants, run at the default beta")
    p.add_argument("--gated", action="store_true",
                   help="Also evaluate the OOD-gated filter")
    p.add_argument("--no-reference", action="store_true",
                   help="Cross mode: do not run the other policy's filters as references")
    p.add_argument("--num-particles", type=int, default=None)
    p.add_argument("--max-files", "--max-ood-files", "--max-test-files", dest="max_files", type=int,
                   default=None, help="Random subset of the shifted-policy trajectories (default: all)")
    p.add_argument("--batch-size", type=int, default=16, help="Trajectories filtered at once")
    p.add_argument("--repeats", type=int, default=3,
                   help="Filter runs per trajectory (particle filters are stochastic)")
    add_support_args(p)
    p.add_argument("--refit-coverage", action="store_true")
    p.add_argument("--no-proposer", action="store_true")
    p.add_argument("--out-dir", default="output/eval", help="Where report / csv / json are written")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def infer_name(split: str) -> str:
    stem = Path(split).stem.lower()
    for k in ("right", "left"):
        if k in stem:
            return k
    return Path(split).stem


def per_policy(values, n, flag):
    """Expand an optional per-policy list to length n ('none' -> None)."""
    if not values:
        return [None] * n
    if len(values) != n:
        raise SystemExit(f"{flag}: expected {n} value(s) (one per --split), got {len(values)}")
    return [None if v is None or v.lower() in ("none", "-") else v for v in values]


class Tee:
    """Duplicate stdout into a file (report.txt)."""

    def __init__(self, path):
        self.file = open(path, "w")
        self.stdout = sys.stdout

    def write(self, s):
        self.stdout.write(s)
        self.file.write(s)
        self.file.flush()

    def flush(self):
        self.stdout.flush()
        self.file.flush()


# ── data ───────────────────────────────────────────────────────────────────

def load_traj(path):
    with np.load(path) as d:
        images = np.asarray(d["images"], dtype=np.float32)
        states = np.asarray(d["states"], dtype=np.float32)
        actions = np.asarray(d["actions"], dtype=np.float32).reshape(-1)
    if images.ndim == 3:
        images = images[:, None]
    T = min(len(images), len(states), len(actions))
    return images[:T], states[:T], actions[:T]


def length_batches(files, batch_size):
    """Group trajectories of equal length (the filter needs a common T)."""
    by_len = {}
    for f in files:
        with np.load(f) as d:
            by_len.setdefault(int(d["states"].shape[0]), []).append(f)
    for T, fs in sorted(by_len.items()):
        for i in range(0, len(fs), batch_size):
            yield fs[i:i + batch_size]


# ── risk ───────────────────────────────────────────────────────────────────

def _ratio_se(S: np.ndarray, C: np.ndarray) -> float:
    """Standard error over trajectories of R = sum S / sum C (ratio estimator)."""
    K, tot = len(S), C.sum()
    if K < 2 or tot <= 0:
        return float("nan")
    R = S.sum() / tot
    return float(np.sqrt(K / (K - 1) * ((S - R * C) ** 2).sum()) / tot)


@torch.no_grad()
def risk_stats(filt, batches, N, device, repeats, seed, support=None):
    """
    R = mean over time steps of dx^2 + dtheta^2, pooled over repeats, plus its
    components and the standard error over trajectories.  `filt` is a
    DifferentiableParticleFilter or a baseline adapter (same call signature).

    With `support` (state_support.PoseSupport) the same statistics are also
    returned for the ID time steps (ground-truth pose inside the support) and the
    OOD time steps, with keys suffixed _id / _ood (e.g. R_id, se_R_ood, n_frames_id);
    the unsuffixed keys are over all time steps.
    """
    sums = {g: {m: [] for m in ("pose", "x", "theta")} for g in GROUPS}
    counts = {g: [] for g in GROUPS}
    for bi, files in enumerate(batches):
        data = [load_traj(f) for f in files]
        images = torch.from_numpy(np.stack([d[0] for d in data])).to(device)
        states_np = np.stack([d[1] for d in data])
        states = torch.from_numpy(states_np).to(device)
        actions = torch.from_numpy(np.stack([d[2] for d in data])).to(device)
        ins = (support.contains(states_np[..., 0], states_np[..., 2]) if support is not None
               else np.ones(states_np.shape[:2], dtype=bool))                   # (B, T)
        masks = {"id": ins, "ood": ~ins, "all": np.ones_like(ins)}
        ex = np.zeros(states_np.shape[:2]); et = np.zeros(states_np.shape[:2])
        for r in range(repeats):
            torch.manual_seed(seed + 1000 * r + bi)      # same randomness for every variant
            part, wts, _, _ = filt(images, actions, N)
            w = wts.unsqueeze(-1)
            est_x = (w * part[..., 0:1]).sum(-2)[..., 0]
            est_t = torch.atan2((w * torch.sin(part[..., 2:3])).sum(-2),
                                (w * torch.cos(part[..., 2:3])).sum(-2))[..., 0]
            dx = est_x - states[..., 0]
            dt = torch.atan2(torch.sin(est_t - states[..., 2]), torch.cos(est_t - states[..., 2]))
            ex += (dx ** 2).double().cpu().numpy(); et += (dt ** 2).double().cpu().numpy()
        for g, m in masks.items():                       # per-trajectory sums over repeats
            sums[g]["x"].append((ex * m).sum(1)); sums[g]["theta"].append((et * m).sum(1))
            sums[g]["pose"].append(((ex + et) * m).sum(1))
            counts[g].append(m.sum(1) * repeats)
        del images, states, actions
    out = {}
    for g in GROUPS:
        sfx = "" if g == "all" else f"_{g}"
        C = np.concatenate(counts[g]).astype(float)
        S = {m: np.concatenate(v) for m, v in sums[g].items()}
        tot = C.sum()
        nan = float("nan")
        out[f"R{sfx}"] = float(S["pose"].sum() / tot) if tot else nan
        out[f"R_x{sfx}"] = float(S["x"].sum() / tot) if tot else nan
        out[f"R_theta{sfx}"] = float(S["theta"].sum() / tot) if tot else nan
        out[f"se_R{sfx}"] = _ratio_se(S["pose"], C)
        out[f"n_frames{sfx}"] = int(tot // max(repeats, 1))
    out["n_traj"] = int(len(np.concatenate(counts["all"])))
    return out


def risk(dpf, batches, N, device, repeats, seed):
    """(R, R_x, R_theta) -- kept for scripts that import it."""
    s = risk_stats(dpf, batches, N, device, repeats, seed)
    return s["R"], s["R_x"], s["R_theta"]


# ── models ─────────────────────────────────────────────────────────────────

def load_policy(name, split, ckpt, cov_path, pf_ckpt, pf_noise, knet_ckpt, cfg, use_proposer,
                device, args):
    dpf = build_dpf(cfg, use_proposer, device)
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    dpf.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck)
    dpf.eval()
    cov = load_or_fit_coverage(dpf, split, cov_path, cfg, device, args.seed, args.refit_coverage, name)
    dpf.set_coverage(cov, enabled=False)
    baselines = {}
    if pf_ckpt:
        from baselines.filters import load_pf_baseline
        baselines["pf"] = load_pf_baseline(pf_ckpt, device, pf_noise, args.num_particles)
        m = baselines["pf"].meta
        print(f"[{name}] PF baseline: {pf_ckpt}  sigma_x={m['meas_std_x']:.4f}  "
              f"sigma_theta={m['meas_std_theta']:.4f}  init={m['init_mode']}")
    if knet_ckpt:
        from baselines.filters import load_kalmannet_baseline
        baselines["kalmannet"] = load_kalmannet_baseline(knet_ckpt, device)
        print(f"[{name}] Latent-KalmanNet: {knet_ckpt}")
    return dict(name=name, split=split, checkpoint=ckpt, coverage_path=cov_path, dpf=dpf, cov=cov,
                beta=config_beta(cfg, cov), stored_beta=float(cov.beta), baselines=baselines)


COVERAGE_KEYS = ("kde_support", "log_tau_x", "img_support", "ref_pose")


def load_or_fit_coverage(dpf, split, cov_path, cfg, device, seed=0, refit=False, name=""):
    """
    Load a coverage model, or fit it from the split's training trajectories.
    A file written by an older coverage.py (missing the current fields) is not
    overwritten: the refit model is saved beside it as <stem>_refit.pt.
    """
    tag = f"[{name}] " if name else ""
    save_to = cov_path
    if cov_path and os.path.exists(cov_path) and not refit:
        state = torch.load(cov_path, map_location="cpu", weights_only=False)
        missing = [k for k in COVERAGE_KEYS if k not in state]
        if not missing:
            print(f"{tag}loaded coverage model from {cov_path}")
            from coverage import held_out_source
            want, got = held_out_source(cfg), state.get("held_out_source", "train (held_out_frac)")
            if got != want:
                print(f"{tag}WARNING: {cov_path} was fitted with held-out data from {got}, the config "
                      f"asks for {want}; refit with coverage_fit.py (or pass --refit-coverage)")
            elif "n_held_out_traj" in state:
                print(f"{tag}  fit on {state['n_fit_traj']} train_files, held-out {state['n_held_out_traj']} "
                      f"{'test_files' if got == 'test' else 'train_files'}")
            return CoverageModel(state).to(device)
        stem, ext = os.path.splitext(cov_path)
        save_to = f"{stem}_refit{ext}"
        if os.path.exists(save_to):
            print(f"{tag}{cov_path} is outdated (missing {missing}); using {save_to}")
            return CoverageModel.load(save_to, device)
        print(f"{tag}WARNING: {cov_path} was written by an older coverage.py (missing {missing}); "
              f"refitting -> {save_to}")
    print(f"{tag}fitting the coverage model from {split}")
    cov = CoverageModel.fit_from_split(dpf, split, cfg, device, seed=seed)
    if save_to:
        cov.save(save_to)
    return cov


def configure(pol, mode, beta=None, flags=None):
    """Put a policy's DPF into nominal / corrected / gated mode."""
    dpf, cov = pol["dpf"], pol["cov"]
    dpf.use_gating = mode == "gated"
    dpf.use_correction = mode == "corrected"
    cov.set_beta(pol["beta"] if beta is None else beta)
    for k in ABLATIONS.values():
        setattr(cov, k, (flags or {}).get(k, True))


def reset(pol):
    configure(pol, "nominal")


# ── main ───────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir if Path(args.out_dir).is_absolute() else ROOT / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(out_dir / "report.txt")
    print(f"evaluate.py  {time.strftime('%Y-%m-%d %H:%M:%S')}\n  " + " ".join(sys.argv))

    n_pol = len(args.split)
    if n_pol not in (1, 2):
        raise SystemExit("--split takes one split (single mode) or two (cross evaluation)")
    if len(args.checkpoint) != n_pol:
        raise SystemExit("--checkpoint needs one checkpoint per --split")
    cross = n_pol == 2
    if cross and (args.ood_split or args.ood_glob):
        print("NOTE: --ood-split / --ood-glob are ignored in cross mode "
              "(the other split is the shifted policy)")
    names = args.names or [infer_name(s) for s in args.split]
    if len(names) != n_pol or len(set(names)) != n_pol:
        raise SystemExit("--names needs one distinct name per --split")
    covs = per_policy(args.coverage, n_pol, "--coverage")
    pfs = per_policy(args.pf_perception, n_pol, "--pf-perception")
    pf_noise = per_policy(args.pf_noise, n_pol, "--pf-noise")
    knets = per_policy(args.kalmannet, n_pol, "--kalmannet")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg = load_config(str(Path(args.config) if Path(args.config).is_absolute() else ROOT / args.config))
    use_proposer = cfg["model"]["use_proposer"] and not args.no_proposer
    N = args.num_particles or cfg["filter"]["num_particles"]

    policies = [load_policy(names[i], args.split[i], args.checkpoint[i], covs[i], pfs[i], pf_noise[i],
                            knets[i], cfg, use_proposer, device, args) for i in range(n_pol)]

    # ── ID supports: the poses visited in each model's training set ──
    for p in policies:
        p["support"] = support_from_args(p["split"], args)
        print(f"[{p['name']}] ID support: {p['support'].describe()}")

    # ── shifted-policy datasets (file lists only; images are loaded per batch) ──
    datasets = {}            # data name -> files
    plan = []                # (policy, data name, reference policy or None)
    for i, p in enumerate(policies):
        if cross:
            q = policies[1 - i]
            which = ("test_files",) if args.shifted_files == "test" else ("train_files", "test_files")
            d_sh = f"{q['name']} ({'test' if args.shifted_files == 'test' else 'all'})"
            datasets[d_sh] = manifest_files(q["split"], which, args.max_files, args.seed)
            plan.append((p, d_sh, None if args.no_reference else q))
        else:
            ood_files = []
            if args.ood_split:
                ood_files += manifest_files(args.ood_split, ("train_files", "test_files"))
            if args.ood_glob:
                matched = sorted(glob.glob(args.ood_glob))
                if not matched:
                    print(f"WARNING: no files match {args.ood_glob}")
                ood_files += matched
            own = set(manifest_files(p["split"], ("train_files", "test_files")))
            dropped = len([f for f in ood_files if f in own])
            ood_files = sorted(set(f for f in ood_files if f not in own))
            if dropped:
                print(f"NOTE: {dropped} file(s) of the model's own split dropped from the shifted data")
            if args.max_files is not None and len(ood_files) > args.max_files:
                ood_files = sorted(random.Random(args.seed).sample(ood_files, args.max_files))
            if not ood_files:
                raise SystemExit("Single-policy mode needs shifted-policy data: --ood-split and/or --ood-glob")
            datasets["shifted policy"] = ood_files
            plan.append((p, "shifted policy", None))

    # ── empirical label rates (paper Table 1), per coverage model ──
    all_tables = {}
    for p in policies:
        tables = dict(getattr(p["cov"], "label_tables", {}) or {})
        for (_p, dname, _ref) in plan:
            if _p is p:
                pose, enc, _ = encode_files(p["dpf"], datasets[dname], device, verbose=False)
                tables[dname] = p["cov"].label_table(pose, enc)
        print(f"\nLabel counts and empirical rates under the {p['name']} coverage model "
              f"(fit / held out: from coverage_fit)")
        print_label_tables(tables)
        print(f"  filter uses alpha_hat = {p['cov'].alpha:.4f}, {beta_note(p['beta'], p['cov'], p['stored_beta'])}")
        all_tables[p["name"]] = tables

    # ── filters ──
    def variants(p, ref):
        """(label, family, run spec) for one policy on one dataset."""
        v = [("nominal DPF", "dpf", (p, "nominal", None, {}))]
        for b in (args.betas if args.betas else [p["beta"]]):
            v.append((f"corrected DPF beta={b:g}", "dpf", (p, "corrected", b, {})))
        for a in args.ablations:
            v.append((f"corrected DPF {a} (beta={p['beta']:g})", "dpf",
                      (p, "corrected", p["beta"], {ABLATIONS[a]: False})))
        if args.gated:
            v.append(("gated DPF (OOD off)", "dpf", (p, "gated", None, {})))
        for k in p["baselines"]:
            v.append((BASELINE_LABELS[k], k, (p, k, None, {})))
        if ref is not None:
            v.append(("reference DPF (trained on eval policy)", "reference", (ref, "nominal", None, {})))
            for k in ref["baselines"]:
                v.append((f"reference {BASELINE_LABELS[k]} (trained on eval policy)", "reference",
                          (ref, k, None, {})))
        return v

    cache = {}

    def run(spec, dname, batches, support):
        p, mode, beta, flags = spec
        key = (p["name"], mode, beta, tuple(sorted(flags.items())), dname, id(support))
        if key not in cache:
            if mode in p["baselines"]:
                filt = p["baselines"][mode]
            else:
                configure(p, mode, beta, flags)
                filt = p["dpf"]
            cache[key] = risk_stats(filt, batches, N, device, args.repeats, args.seed,
                                    support=support)
            reset(p)
        return cache[key]

    print(f"\nRisk R (mean squared pose error, whole trajectories) on SHIFTED-policy data | "
          f"particles {N} | repeats {args.repeats}\n  ID / OOD: time steps whose ground-truth pose was / "
          f"was not visited in the evaluated model's training set")
    rows = []
    csv_path = out_dir / "results.csv"
    stat_keys = [f"{k}{'' if g == 'all' else '_' + g}" for g in ("id", "ood", "all")
                 for k in ("R", "R_x", "R_theta", "se_R", "n_frames")]
    fields = (["model_policy", "eval_data", "filter", "family"] + stat_keys
              + ["R_id_minus_nominal", "R_ood_minus_nominal", "R_minus_nominal", "n_traj",
                 "num_particles", "repeats"])
    with open(csv_path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        for p, dname, ref in plan:
            files = datasets[dname]
            batches = list(length_batches(files, args.batch_size))
            first = None
            for label, family, spec in variants(p, ref):
                s = run(spec, dname, batches, p["support"])
                if first is None:
                    first = s
                    print(f"\n== {p['name']} model on {dname}: {len(files)} trajectories, "
                          f"{s['n_frames']} time steps -- ID {s['n_frames_id']} "
                          f"({100 * s['n_frames_id'] / max(s['n_frames'], 1):.1f}%), OOD {s['n_frames_ood']}")
                    print(f"  {'filter':<52}{'R ID':>9}{'se':>8}{'R OOD':>9}{'se':>8}{'R all':>9}{'se':>8}"
                          f"{'x all':>9}{'θ all':>9}{'ΔR ID':>10}{'ΔR OOD':>10}")
                shown = label if family != "reference" else label.replace(
                    "(trained on eval policy)", f"({spec[0]['name']})")
                d = {g: s[f"R{'' if g == 'all' else '_' + g}"] - first[f"R{'' if g == 'all' else '_' + g}"]
                     for g in GROUPS}
                print(f"  {shown:<52}{s['R_id']:>9.4f}{s['se_R_id']:>8.4f}{s['R_ood']:>9.4f}"
                      f"{s['se_R_ood']:>8.4f}{s['R']:>9.4f}{s['se_R']:>8.4f}{s['R_x']:>9.4f}"
                      f"{s['R_theta']:>9.4f}{d['id']:>+10.4f}{d['ood']:>+10.4f}")
                row = dict(model_policy=p["name"], eval_data=dname, filter=label, family=family,
                           R_id_minus_nominal=d["id"], R_ood_minus_nominal=d["ood"], R_minus_nominal=d["all"],
                           num_particles=N, repeats=args.repeats, **s)
                rows.append(row)
                wr.writerow({k: row[k] for k in fields}); fh.flush()

    # ── summary table ──
    cols = [(p["name"], dname, f"{p['name']} on {dname.split(' ')[0]}" if cross else f"{p['name']} on shifted")
            for p, dname, _ in plan]
    labels = list(dict.fromkeys(r["filter"] for r in rows))
    lookup = {(r["model_policy"], r["eval_data"], r["filter"]): r for r in rows}
    cw = 19
    print("\nSummary: R (pose) ± se on the shifted-policy data   [model policy on evaluated policy]")
    print(f"  {'':<52}" + "".join(f"{c[2]:^{3 * cw}}" for c in cols))
    print(f"  {'filter':<52}" + "".join(f"{'ID':>{cw}}{'OOD':>{cw}}{'all':>{cw}}" for _ in cols))
    for lab in labels:
        cells = []
        for pn, dn, _ in cols:
            r = lookup.get((pn, dn, lab))
            for g in GROUPS:
                sfx = "" if g == "all" else f"_{g}"
                cells.append(f"{r['R' + sfx]:.4f} ± {r['se_R' + sfx]:.4f}" if r else "-")
        print(f"  {lab:<52}" + "".join(f"{c:>{cw}}" for c in cells))

    print("\nConstraint of Problem 1: R_ID(F) <= R_ID(F_theta) + eps -> read 'ΔR ID' (R_id_minus_nominal): "
          "the change on the time steps whose states were visited in training.")

    with open(out_dir / "results.json", "w") as fh:
        json.dump({
            "args": vars(args), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "num_particles": N,
            "policies": [{"name": p["name"], "split": p["split"], "checkpoint": p["checkpoint"],
                          "coverage": p["coverage_path"], "alpha": float(p["cov"].alpha),
                          "beta": float(p["beta"]), "beta_in_coverage_file": p["stored_beta"],
                          "baselines": {k: b.meta for k, b in p["baselines"].items()}}
                         for p in policies],
            "datasets": {k: {"n_files": len(v), "files": [os.path.relpath(f, ROOT) for f in v]}
                         for k, v in datasets.items()},
            "label_tables": all_tables,
            "id_support": {p["name"]: p["support"].to_dict() for p in policies},
            "results": rows,
        }, fh, indent=2, default=float)
    print(f"\nSaved report.txt, results.csv, results.json to {out_dir}")


if __name__ == "__main__":
    main()
