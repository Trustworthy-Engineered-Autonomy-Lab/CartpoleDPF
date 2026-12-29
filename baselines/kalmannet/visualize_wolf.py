"""
visualize_wolf.py  (CartPole port of visualize_wolf_kalmannet.py)
=================================================================
What the WoLF-KalmanNet update does, how c was fitted, and whether it works.  Called by
plot_error_vs_state.py (figures go to <out-dir>/wolf/); nothing is trained.

  calibration_pass(base, files, device)  one pass of the UNWEIGHTED filter over held-out
        trajectories of the training policy: innovation norms (c is a quantile of them) and,
        for a random subset of steps, the learned gain K, the Jacobian H and the innovation.
  eval_pass(base, wolf, batches, support, device)  KalmanNet and WoLF on the evaluation
        trajectories with per-step diagnostics.
  make_figures(...)  the four figures + summary.json:

  wolf_1_calibration.png  How c is fitted.  Top: distribution of the innovation norm ||y_t - y_hat_t||
                          on the calibration set (c is its quantile), next to the evaluation steps split
                          into in-support and out-of-support.  Bottom: the weight W^2(d), with the weight
                          typical calibration steps receive and the share of in-support / out-of-support
                          steps that end up down-weighted (W^2 < 0.5).
  wolf_2_mechanism.png    The components.  (a) how much of the network's gain survives, ||K_w|| / ||K||,
                          as the innovation grows (exact reweighting vs the W^2 shortcut), over the learned
                          gains of the calibration steps; (b) the resulting update ||K_w u|| d along each
                          step's innovation direction u: linear for KalmanNet, bounded for WoLF; (c) the
                          assumption behind the exact reweighting: are the eigenvalues of G = H K those of
                          a Kalman gain (real, in [0, 1))?
  wolf_3_trajectory.png   One evaluation trajectory (the one with the most out-of-support steps): x and
                          theta (ground truth, encoder measurement, both filters), errors, innovation vs c,
                          weight, and the size of the gain the network proposed vs the gain WoLF applied.
  wolf_4_summary.png      All evaluation trajectories: x and theta RMSE (in-support / out-of-support /
                          combined, 95% CIs of plot_error_vs_state.py), whether W^2 separates out-of-support
                          from in-support steps, and pose RMSE for every swept c.

Innovations are in the normalised measurement units of dynamics.py: x / 2.4 m, and (sin, cos) of the
angle (an angle error delta contributes the chord 2 |sin(delta / 2)|).
Colour = entity:  blue = WoLF,  orange = plain KalmanNet,  aqua = out-of-support steps,
grey = in-support steps / ground truth / measurements.
The evaluation trajectories are used for DISPLAY only; c never sees them.  The c sweep (figure 4 (d))
shows what c WOULD have been best on them, as a diagnostic: do not select c from it.
"""

from __future__ import annotations

import json
import math
import textwrap
from types import SimpleNamespace

import numpy as np
import torch

from baselines.common import X_HALF, load_traj
from baselines.kalmannet.wolf_kalmannet import WoLFLatentKalmanNet, wolf_gain, wolf_weight_sq

THEME = SimpleNamespace(surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", muted="#8a8985", grid="#e6e5e1",
                        blue="#2a78d6", orange="#eb6834", aqua="#1baf7a",
                        ramp=("#6da7ec", "#2a78d6", "#104281"))
LABEL_KN, LABEL_WOLF = "KalmanNet", "WoLF-KalmanNet"
G_NAMES = {"in": "in-support", "out": "out-of-support", "all": "combined"}


def _wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


# ── data passes ────────────────────────────────────────────────────────────

@torch.no_grad()
def calibration_pass(base, files, device, max_steps: int = 4000, seed: int = 0) -> dict:
    """
    The unweighted filter (c = inf) on each calibration trajectory, one at a time (images are not
    all held in memory).  Returns d (all innovation norms, t >= 1) and, for at most max_steps random
    steps, K (n, 4, 3), H (n, 3, 4), v (n, 3) innovation vectors.
    """
    probe = WoLFLatentKalmanNet(base, c=math.inf)
    probe.record = True
    base.eval()
    d, K, H, v = [], [], [], []
    for f in files:
        im, _st, ac = load_traj(f)
        probe(torch.from_numpy(im)[None].to(device), torch.from_numpy(ac)[None].to(device))
        d.append(probe.last_innov[0, 1:].double().cpu().numpy())
        K.append(probe.last_K_raw[0, 1:].double().cpu())
        H.append(probe.last_H[0, 1:].double().cpu())
        v.append(probe.last_innov_vec[0, 1:].double().cpu())
    d = np.concatenate(d)
    K, H, v = torch.cat(K), torch.cat(H), torch.cat(v)
    if len(K) > max_steps:
        idx = torch.from_numpy(np.random.default_rng(seed).choice(len(K), max_steps, replace=False))
        K, H, v = K[idx], H[idx], v[idx]
    return dict(d=d, K=K, H=H, v=v, n_files=len(files))


@torch.no_grad()
def eval_pass(base, wolf, batches, support, device) -> list:
    """
    KalmanNet (c = inf) and `wolf` on the evaluation trajectories (same batches as the main script).
    One dict per trajectory: gt (T,4), y_x / y_theta (encoder measurement, m / rad), est_kn / est_wolf
    (T,4), w2, innov (WoLF run's), g_raw / g (||K|| / ||K_w|| along the WoLF run), in_support (T,).
    """
    plain = WoLFLatentKalmanNet(base, c=math.inf, weight=wolf.weight, gain_mode=wolf.gain_mode,
                                sigma_path=wolf.sigma_path)
    out = []
    for files in batches:
        data = [load_traj(f) for f in files]
        im = torch.from_numpy(np.stack([x[0] for x in data])).to(device)
        ac = torch.from_numpy(np.stack([x[2] for x in data])).to(device)
        s_kn, y = plain(im, ac)
        s_wf, _ = wolf(im, ac)
        y = y.cpu().numpy()
        for i, (f, (_im, st, _ac)) in enumerate(zip(files, data)):
            out.append(dict(
                name=str(f).rsplit("/", 1)[-1], gt=st.astype(np.float64),
                y_x=y[i, :, 0] * X_HALF, y_theta=np.arctan2(y[i, :, 1], y[i, :, 2]),
                est_kn=s_kn[i].double().cpu().numpy(), est_wolf=s_wf[i].double().cpu().numpy(),
                w2=wolf.last_w2[i].double().cpu().numpy(), innov=wolf.last_innov[i].double().cpu().numpy(),
                innov_kn=plain.last_innov[i].double().cpu().numpy(),
                g_raw=wolf.last_gain_raw[i].double().cpu().numpy(), g=wolf.last_gain[i].double().cpu().numpy(),
                in_support=support.contains(st[:, 0], st[:, 2])))
        del im, ac
    return out


# ── style helpers ──────────────────────────────────────────────────────────

def _style(plt):
    th = THEME
    return plt.rc_context({
        "figure.facecolor": th.surface, "axes.facecolor": th.surface, "savefig.facecolor": th.surface,
        "text.color": th.ink, "axes.labelcolor": th.ink2, "xtick.color": th.ink2, "ytick.color": th.ink2,
        "axes.edgecolor": th.grid, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": th.grid, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "lines.linewidth": 1.7, "font.size": 9, "axes.titlesize": 10,
        "axes.titlelocation": "left", "axes.titlecolor": th.ink, "legend.frameon": False,
        "legend.fontsize": 8.5, "legend.labelcolor": th.ink2, "xtick.major.size": 3, "ytick.major.size": 0,
    })


def _vline(ax, x, text, y=0.97):
    ax.axvline(x, color=THEME.ink2, lw=1.0, zorder=2)
    ax.text(x, y, " " + text, transform=ax.get_xaxis_transform(), color=THEME.ink2, fontsize=8,
            va="top", ha="left")


def _caption(fig, text):
    fig.text(0.01, -0.012, textwrap.fill(text, int(fig.get_figwidth() * 14)), color=THEME.ink2,
             fontsize=7.5, va="top", ha="left")


def _shade(ax, mask):
    t = np.arange(len(mask))
    ax.fill_between(t, 0, 1, where=mask, transform=ax.get_xaxis_transform(), color=THEME.aqua,
                    alpha=0.10, linewidth=0, step="mid", zorder=0)


# ── figures ────────────────────────────────────────────────────────────────

def fig_calibration(path, plt, S, dpi):
    th = THEME
    d_cal, d_in, d_out, c = S["d_cal"], S["d_in"], S["d_out"], S["c"]
    pos = np.concatenate([x[x > 0] for x in (d_cal, d_in, d_out) if len(x)])
    lo_b, hi_b = max(pos.min() * 0.8, 1e-5), max(pos.max() * 1.2, c * 20)
    bins = np.geomspace(lo_b, hi_b, 45)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9.2, 6.4), sharex=True,
                                 gridspec_kw=dict(height_ratios=[1.5, 1], hspace=0.12))
    share = lambda x: np.full(len(x), 1.0 / max(len(x), 1))
    a1.hist(np.clip(d_cal, lo_b, None), bins=bins, weights=share(d_cal), histtype="stepfilled", color=th.muted,
            alpha=0.35, lw=0, label=f"calibration: held-out {S['label']} trajectories ({len(d_cal)} steps)")
    a1.hist(np.clip(d_in, lo_b, None), bins=bins, weights=share(d_in), histtype="step", color=th.muted, lw=1.6,
            label=f"evaluation steps, in-support ({len(d_in)})")
    if len(d_out):
        a1.hist(np.clip(d_out, lo_b, None), bins=bins, weights=share(d_out), histtype="stepfilled",
                color=th.aqua, alpha=0.45, lw=0, label=f"evaluation steps, out-of-support ({len(d_out)})")
    _vline(a1, c, f"c = {c:.3f}\n{S['c_source']}")
    a1.set_xscale("log")
    a1.set_ylim(0, a1.get_ylim()[1] * 1.5)
    a1.set_ylabel("share of the group's steps per bin")
    a1.set_title("Fitting c: the innovation norm ||y$_t$ − ŷ$_t$|| of the unweighted KalmanNet")
    a1.legend(loc="upper left")

    d = np.geomspace(lo_b, hi_b, 400)
    w2 = S["weight_curve"](d)
    a2.plot(d, w2, color=th.blue, lw=2.0, label="weight $W^2$ (exponent on the likelihood)")
    _vline(a2, c, "")
    for q in (0.5, 0.9, 0.99):
        dq = float(np.quantile(d_cal, q))
        wq = float(S["weight_curve"](np.array([dq]))[0])
        a2.plot([dq], [wq], "o", ms=6, color=th.blue, mec=th.surface, mew=1.5, zorder=4)
        right = dq > c
        a2.annotate(f"calibration q{int(q * 100)}: $W^2$={wq:.2f}", (dq, wq), xytext=(9, 3) if right else (-9, -5),
                    textcoords="offset points", ha="left" if right else "right",
                    va="bottom" if right else "top", fontsize=8, color=th.ink2)
    a2.set_ylim(-0.02, 1.08)
    a2.set_ylabel("$W^2$")
    a2.set_xlabel("innovation norm ||y$_t$ − ŷ$_t$|| (normalised units)")
    a2.text(0.01, 0.30, f"steps with $W^2$ < 0.5 in the WoLF run:  in-support {100 * S['frac_in']:.1f}%   "
            f"out-of-support " + (f"{100 * S['frac_out']:.1f}%" if len(d_out) else "n/a"),
            transform=a2.transAxes, ha="left", va="center", color=th.ink2, fontsize=8.5)
    a2.legend(loc="lower left")
    _caption(fig, f"c = {S['quantile_txt']} (no evaluation data used).  Weight = {S['weight']}.  Units: x / "
                  f"{X_HALF} m and (sin θ, cos θ); a pure-x innovation of c is {c * X_HALF:.3f} m.  "
                  "Evaluation steps (the unweighted filter's innovations) are drawn for display only.")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def fig_mechanism(path, plt, S, dpi):
    th = THEME
    K, H, v, c = S["K"], S["H"], S["v"], S["c"]
    u = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)        # innovation direction of each step
    d_grid = np.geomspace(c / 100, max(S["d_max"], c * 30), 60)
    kn = K.flatten(1).norm(dim=-1)
    ratio = {"exact": [], "simple": []}
    upd_w, upd_kn = [], []
    Ku = (K @ u.unsqueeze(-1)).squeeze(-1).norm(dim=-1)            # ||K u||
    for dg in d_grid:
        w2 = wolf_weight_sq(torch.full((len(K), 1), float(dg), dtype=K.dtype), c, S["weight"])
        for m in ratio:
            Kw = wolf_gain(K, w2, H, m)
            ratio[m].append((Kw.flatten(1).norm(dim=-1) / kn.clamp_min(1e-12)).numpy())
        Kw = wolf_gain(K, w2, H, S["gain_mode"])
        upd_w.append(((Kw @ u.unsqueeze(-1)).squeeze(-1).norm(dim=-1) * dg).numpy())
        upd_kn.append((Ku * dg).numpy())
    q = lambda arr, p: np.quantile(np.stack(arr), p, axis=1)

    fig, (a, b, cc) = plt.subplots(1, 3, figsize=(14.5, 4.4), gridspec_kw=dict(wspace=0.28))
    a.fill_between(d_grid, q(ratio["exact"], 0.05), q(ratio["exact"], 0.95), color=th.blue, alpha=0.15, lw=0,
                   label="exact, 5–95% of learned gains")
    a.plot(d_grid, q(ratio["exact"], 0.5), color=th.blue, lw=1.9, label="exact, median")
    a.plot(d_grid, q(ratio["simple"], 0.5), color=th.muted, lw=1.4, ls=(0, (4, 3)), label="shortcut: $W^2$")
    _vline(a, c, "c")
    a.set_xscale("log")
    a.set_xlabel("innovation norm ||y − ŷ||")
    a.set_ylabel("||$K_w$|| / ||$K$||   (share of the gain kept)")
    a.set_title("(a) Weight → gain")
    a.legend(loc="lower left")

    pk, pw = q(upd_kn, 0.5), q(upd_w, 0.5)
    b.plot(d_grid, pk, color=th.orange, lw=1.9, label=f"{LABEL_KN}: ||K u||·d  (unbounded)")
    b.plot(d_grid, pw, color=th.blue, lw=1.9, label=f"{LABEL_WOLF}: ||$K_w$ u||·d  (bounded)")
    _vline(b, c, "c", y=0.06)
    i = int(np.argmax(pw))
    b.plot([d_grid[i]], [pw[i]], "o", ms=6, color=th.blue, mec=th.surface, mew=1.5, zorder=4)
    b.annotate(f"WoLF's largest update: {pw[i]:.3f}\n(at an innovation of {d_grid[i]:.3f})", (0.97, 0.05),
               xycoords="axes fraction", ha="right", va="bottom", fontsize=8, color=th.ink2)
    b.set_xscale("log"); b.set_yscale("log")
    b.set_xlabel("innovation norm d = ||y − ŷ||")
    b.set_ylabel("state update applied (normalised state units)")
    b.set_title("(b) Influence of one measurement (median over steps)")
    b.legend(loc="upper left")

    ev = torch.linalg.eigvals(H @ K)                                 # (n, 3) complex
    rho = ev.abs().amax(-1).numpy()
    nonzero = ev.abs() > 1e-6                                        # G has rank <= 2: skip the zero eigenvalue
    bad = ((ev.imag.abs() > 1e-6) | (ev.real < -1e-6) | (ev.real >= 1)) & nonzero
    frac_bad = float(bad.any(-1).float().mean())
    hi_r = max(1.2, float(np.quantile(rho, 0.995)) * 1.05)
    cc.hist(np.clip(rho, 0, hi_r), bins=np.linspace(0, hi_r, 50), histtype="stepfilled", color=th.orange,
            alpha=0.45, lw=0)
    for x in (0.0, 1.0):
        cc.axvline(x, color=th.ink2, lw=1.0)
    cc.annotate("Kalman-gain range:\neigenvalues of G real, in [0, 1)", (0.97, 0.97),
                xycoords="axes fraction", ha="right", va="top", fontsize=8, color=th.ink2)
    cc.annotate(f"{100 * float(np.mean(rho >= 1)):.1f}% of steps: ρ(G) ≥ 1\n"
                f"{100 * frac_bad:.1f}%: some eigenvalue complex, < 0 or ≥ 1", (0.97, 0.80),
                xycoords="axes fraction", ha="right", va="top", fontsize=8, color=th.ink2)
    cc.set_xlabel("spectral radius ρ(G), G = H·K of the trained network")
    cc.set_ylabel("steps")
    cc.set_title("(c) What the exact reweighting assumes")
    _caption(fig, f"gain mode = {S['gain_mode']}, weight = {S['weight']}, c = {c:.3f}.  K_w = W² K [I − (1 − W²) G]⁻¹ "
                  "is exact if the learned K is the Kalman gain of some (Σ, R) for the linearised h; ρ(G) is "
                  f"capped at 0.999 inside the solve.  Learned gains from {len(K)} held-out steps.")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return dict(rho_ge_1=float(np.mean(rho >= 1)), eig_outside_kalman_range=frac_bad,
                rho_q05=float(np.quantile(rho, .05)), rho_median=float(np.median(rho)),
                rho_q95=float(np.quantile(rho, .95)))


def fig_trajectory(path, plt, S, dpi):
    th = THEME
    r, c = S["traj"], S["c"]
    gt = r["gt"]
    T = len(gt)
    t = np.arange(T)
    out = ~r["in_support"]
    valid = t > 0
    nan0 = lambda x: np.where(valid, x, np.nan)
    fig, axs = plt.subplots(7, 1, figsize=(10.5, 14), sharex=True,
                            gridspec_kw=dict(height_ratios=[1.8, 1.8, 1, 1, 1, 0.8, 1], hspace=0.14))
    fig.subplots_adjust(top=0.97, bottom=0.04)
    for ax in axs:
        _shade(ax, out)
    a = axs[0]
    a.plot(t, r["y_x"], "o", ms=2.5, color=th.muted, alpha=0.7, label="encoder measurement", zorder=2)
    a.plot(t, gt[:, 0], color=th.ink, lw=1.9, label="ground truth", zorder=3)
    a.plot(t, r["est_kn"][:, 0], color=th.orange, label=LABEL_KN, zorder=4)
    a.plot(t, r["est_wolf"][:, 0], color=th.blue, label=LABEL_WOLF, zorder=5)
    a.set_ylabel("x (m)")
    a.set_title(f"{r['name']}: the evaluation trajectory with the most out-of-support steps "
                f"({int(out.sum())} of {T}; shaded)")
    a.legend(loc="best", ncol=2, columnspacing=1.4, handlelength=1.4)
    a = axs[1]
    a.plot(t, r["y_theta"], "o", ms=2.5, color=th.muted, alpha=0.7, zorder=2)
    a.plot(t, _wrap(gt[:, 2]), color=th.ink, lw=1.9, zorder=3)
    a.plot(t, _wrap(r["est_kn"][:, 2]), color=th.orange, zorder=4)
    a.plot(t, _wrap(r["est_wolf"][:, 2]), color=th.blue, zorder=5)
    a.set_ylabel("θ (rad)")
    a = axs[2]
    a.plot(t, np.abs(r["est_kn"][:, 0] - gt[:, 0]), color=th.orange, label=LABEL_KN)
    a.plot(t, np.abs(r["est_wolf"][:, 0] - gt[:, 0]), color=th.blue, label=LABEL_WOLF)
    a.set_ylabel("|x error| (m)")
    a = axs[3]
    a.plot(t, np.abs(_wrap(r["est_kn"][:, 2] - gt[:, 2])), color=th.orange)
    a.plot(t, np.abs(_wrap(r["est_wolf"][:, 2] - gt[:, 2])), color=th.blue)
    a.set_ylabel("|θ error| (rad)")
    a = axs[4]
    a.plot(t, np.clip(nan0(r["innov"]), 1e-4, None), color=th.blue)
    a.axhline(c, color=th.ink2, lw=1.0)
    a.text(0.0, c, " c", transform=a.get_yaxis_transform(), color=th.ink2, fontsize=8, va="bottom")
    a.set_yscale("log")
    a.set_ylabel("||y − ŷ||\n(WoLF run)")
    a = axs[5]
    a.fill_between(t, 0, nan0(r["w2"]), color=th.blue, alpha=0.10, lw=0)
    a.plot(t, nan0(r["w2"]), color=th.blue)
    a.set_ylim(-0.03, 1.05)
    a.set_ylabel("weight $W^2$")
    a = axs[6]
    a.plot(t, nan0(r["g_raw"]), color=th.orange, label="gain the network proposes, ||K||")
    a.plot(t, nan0(r["g"]), color=th.blue, label="gain WoLF applies, ||$K_w$||")
    a.set_ylabel("gain (Frobenius)")
    a.set_xlabel("time step")
    a.legend(loc="best")
    a.set_xlim(0, T - 1)
    _caption(fig, f"WoLF run: weight = {S['weight']}, c = {c:.3f}.  Shaded: out-of-support steps (ground-truth pose "
                  "outside the in-support region: the state-KDE HDR by default, see plot_error_vs_state.py --support).  Gains are those along the WoLF "
                  "filter's own trajectory.")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def fig_summary(path, plt, S, dpi):
    th = THEME
    fig, axs = plt.subplots(1, 4, figsize=(18.5, 4.4), gridspec_kw=dict(wspace=0.32, width_ratios=[1, 1, 1, 1.25]))
    groups = ("in", "out", "all")
    for ax, (q, unit) in zip(axs[:2], (("x", "m"), ("theta", "rad"))):
        for key, col, lab, off in (("kn", th.orange, LABEL_KN, -0.12), ("wolf", th.blue, LABEL_WOLF, 0.12)):
            st = S["stats"][key]
            xs = [k + off for k in range(3)]
            ys = [st[g][f"rmse_{q}"] for g in groups]
            lo = [st[g][f"rmse_{q}"] - st[g][f"rmse_{q}_lo"] for g in groups]
            hi = [st[g][f"rmse_{q}_hi"] - st[g][f"rmse_{q}"] for g in groups]
            ax.errorbar(xs, ys, yerr=[np.nan_to_num(lo), np.nan_to_num(hi)], fmt="o", ms=7, color=col,
                        mec=th.surface, mew=1.5, elinewidth=1.7, capsize=0, label=lab, zorder=3)
            ax.annotate(f"{ys[1]:.3f}", (xs[1], ys[1]), xytext=(10 if off > 0 else -10, 0), textcoords="offset points",
                        ha="left" if off > 0 else "right", va="center", fontsize=8, color=th.ink2)
        ax.set_xticks(range(3)); ax.set_xticklabels([G_NAMES[g] for g in groups])
        ax.set_xlim(-0.6, 2.6)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
        ax.set_ylabel(f"{'x' if q == 'x' else 'θ'} RMSE ({unit})")
        ax.set_title(f"({'a' if q == 'x' else 'b'}) {'Position' if q == 'x' else 'Angle'} error, 95% CI")
        ax.legend(loc="upper left")

    b = axs[2]
    for key, col, lab in (("w2_in", th.muted, "in-support steps"), ("w2_out", th.aqua, "out-of-support steps")):
        w = np.sort(S[key])
        if len(w):
            b.plot(np.concatenate([[0], w, [1]]), np.concatenate([[0], np.arange(1, len(w) + 1) / len(w), [1]]),
                   color=col, lw=1.9, drawstyle="steps-post", label=f"{lab} ({len(w)})")
    b.set_xlabel("weight $W^2$"); b.set_ylabel("share of steps with weight ≤ $W^2$")
    b.set_xlim(0, 1.0); b.set_ylim(0, 1.02)
    b.set_title("(c) Does the weight pick out out-of-support steps?")
    b.legend(loc="upper left")

    c = axs[3]
    sw = S["sweep"]
    if sw:
        cs = np.array([x["c"] for x in sw])
        order = np.argsort(cs)
        for g, col in (("in", th.muted), ("out", th.aqua)):
            y = np.array([x[g] for x in sw])[order]
            lo = np.array([x[g + "_lo"] for x in sw])[order]
            hi = np.array([x[g + "_hi"] for x in sw])[order]
            c.plot(cs[order], y, "-o", ms=4, color=col, lw=1.9, label=f"{LABEL_WOLF}, {G_NAMES[g]}")
            c.fill_between(cs[order], lo, hi, color=col, alpha=0.15, lw=0)
            c.axhline(S["stats"]["kn"][g]["rmse_pose"], color=col, lw=1.1, ls=(0, (4, 3)),
                      label=f"{LABEL_KN} (c = ∞), {G_NAMES[g]}")
        _vline(c, S["c"], "plotted c", y=0.72)
        c.set_xscale("log")
        c.set_xlabel("c (normalised innovation units)")
        c.set_ylabel("pose RMSE")
        c.set_ylim(0, c.get_ylim()[1] * 1.12)
        c.set_title("(d) RMSE vs c  (evaluation data: diagnostic only)")
        c.legend(loc="lower left", fontsize=7.5)
    else:
        c.axis("off")
    _caption(fig, f"{S['n_traj']} evaluation trajectories; in-support = ground-truth pose inside the in-support "
                  "region (state-KDE HDR by default; plot_error_vs_state.py --support).  c is fitted on held-out training-policy data only; panel (d) must not be "
                  "used to choose it.")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# ── driver ─────────────────────────────────────────────────────────────────

def make_figures(out_dir, base, wolf, batches, support, calib: dict, c_source: str, quantile_txt: str,
                 stats_kn: dict, stats_wolf: dict, sweep: list, label: str, device, dpi: int = 150) -> dict:
    """
    Draw the four WoLF figures into out_dir and write summary.json.  stats_* are
    plot_error_vs_state.error_stats outputs; sweep = [{c, in, in_lo, in_hi, out, ...}] pose RMSE per c.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = eval_pass(base, wolf, batches, support, device)
    cat = lambda k, m=None: np.concatenate([r[k][1:] if m is None else r[k][1:][m(r)] for r in runs])
    ins = lambda r: r["in_support"][1:]
    outs = lambda r: ~r["in_support"][1:]
    w2_in, w2_out = cat("w2", ins), cat("w2", outs)
    frac = lambda w: float((w < 0.5).mean()) if len(w) else float("nan")
    c = float(wolf.c)
    S = dict(c=c, c_source=c_source, quantile_txt=quantile_txt, weight=wolf.weight, gain_mode=wolf.gain_mode,
             label=label, d_cal=calib["d"], d_in=cat("innov_kn", ins), d_out=cat("innov_kn", outs),
             frac_in=frac(w2_in), frac_out=frac(w2_out), d_max=float(cat("innov_kn").max()),
             weight_curve=lambda d: wolf_weight_sq(torch.tensor(np.asarray(d), dtype=torch.float64)[:, None],
                                                   c, wolf.weight).numpy(),
             K=calib["K"], H=calib["H"], v=calib["v"],
             traj=max(runs, key=lambda r: int((~r["in_support"]).sum())),
             stats=dict(kn=stats_kn, wolf=stats_wolf), w2_in=w2_in, w2_out=w2_out, sweep=sweep,
             n_traj=len(runs))
    with _style(plt):
        fig_calibration(out_dir / "wolf_1_calibration.png", plt, S, dpi)
        mech = fig_mechanism(out_dir / "wolf_2_mechanism.png", plt, S, dpi)
        fig_trajectory(out_dir / "wolf_3_trajectory.png", plt, S, dpi)
        fig_summary(out_dir / "wolf_4_summary.png", plt, S, dpi)
    strip = lambda st: {g: {k: v for k, v in st[g].items() if not k.startswith("boot_")} for g in st}
    summary = dict(c=c, c_x_metres=c * X_HALF, c_source=quantile_txt, weight=wolf.weight,
                   gain_mode=wolf.gain_mode, sigma_path=wolf.sigma_path,
                   n_calibration_steps=int(len(calib["d"])), n_calibration_files=calib["n_files"],
                   n_eval_trajectories=len(runs), learned_gain=mech,
                   errors={"KalmanNet": strip(stats_kn), "WoLF-KalmanNet": strip(stats_wolf)},
                   share_w2_below_half=dict(in_support=S["frac_in"], out_of_support=S["frac_out"]),
                   mean_w2=dict(in_support=float(w2_in.mean()) if len(w2_in) else None,
                                out_of_support=float(w2_out.mean()) if len(w2_out) else None),
                   sweep=sweep, trajectory_shown=S["traj"]["name"])
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(f"WoLF figures: share of steps with W^2 < 0.5 -- in-support {100 * S['frac_in']:.1f}%, "
          f"out-of-support {100 * S['frac_out']:.1f}%  -> {out_dir}")
    return summary
