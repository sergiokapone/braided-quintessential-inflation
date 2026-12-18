"""
Stage 4: Publication-Quality Figures for arXiv Manuscript (PRD / JCAP Style).

Generates 5 clean, high-resolution vector PDF (+ PNG preview) figures in figures/:
  fig1_inflation_act_gw.pdf    : (n_s, r) plane + Delta N_eff^GW vs T_reh (Model I tanh vs Model II alg)
  fig2_unbroken_transition.pdf : Unbroken smooth k(phi): +1 -> -1 transition, Gs, Fs, cs^2, w_phi(z)
  fig3_wz_and_bao.pdf          : MCMC w_DE(z) posterior bands + DESI DR2 BAO residuals vs LCDM
  fig4_vainshtein_screening.pdf: Exact Solar System Vainshtein profile Delta Phi'/Phi_N' + cosmological mu_QS(z)
  fig5_mcmc_posteriors.pdf     : 2D posterior contours (Pantheon+ vs DES-Dovekie, derived w0-w(1) & Vainshtein r_V)
"""

import json
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.ndimage import gaussian_filter

from stage1_kgb_verify_and_scan import kgb_k_quantities
from stage3_likelihoods_check import CosmologyDatasets, E_w0wa, C_KMS, r_drag_camb_accurate
from stage3_mcmc_fit import solve_kgb_background_fast

# Publication matplotlib aesthetics (clean PRD/JCAP look)
mpl.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "axes.linewidth": 0.9,
    "lines.linewidth": 1.6,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "mathtext.fontset": "cm",
})

# Colorblind-safe scientific palette
COL_BLUE = "#0072B2"
COL_RED = "#D55E00"
COL_GREEN = "#009E73"
COL_PURPLE = "#CC79A7"
COL_ORANGE = "#E69F00"
COL_GRAY = "#555555"


def plot_2d_contour(ax, x, y, color, label=None, bins=36, smooth=1.2, fill=True, ls="-"):
    """Draw clean 68% and 95% credible contours from MCMC samples."""
    H, xedges, yedges = np.histogram2d(x, y, bins=bins)
    H = gaussian_filter(H.T, sigma=smooth)
    xc = 0.5 * (xedges[:-1] + xedges[1:])
    yc = 0.5 * (yedges[:-1] + yedges[1:])
    flat = np.sort(H.ravel())[::-1]
    cdf = np.cumsum(flat) / np.sum(flat)
    lvl68 = flat[np.searchsorted(cdf, 0.6827)]
    lvl95 = flat[np.searchsorted(cdf, 0.9545)]
    if fill:
        ax.contourf(xc, yc, H, levels=[lvl95, lvl68, H.max() * 1.1],
                    colors=[color, color], alpha=[0.18, 0.38])
    ax.contour(xc, yc, H, levels=[lvl95, lvl68], colors=[color, color],
               linewidths=[1.1, 1.7], linestyles=[ls, ls])
    if label is not None:
        ax.plot([], [], color=color, lw=1.8, ls=ls, label=label)


def make_fig1_inflation():
    d = np.load("data/stage2_inflation_results.npz")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3))

    # --- Panel A: (n_s, r) plane ---
    # ACT DR6 P-ACT-LB band: n_s = 0.974 +/- 0.003
    ax1.axvspan(0.974 - 0.006, 0.974 + 0.006, color=COL_BLUE, alpha=0.10, label=r"ACT DR6 P-ACT-LB ($1\sigma, 2\sigma$)")
    ax1.axvspan(0.974 - 0.003, 0.974 + 0.003, color=COL_BLUE, alpha=0.20)
    ax1.axvline(0.974, color=COL_BLUE, lw=0.8, ls=":")
    # Planck 2018 band for reference: 0.9649 +/- 0.0042
    ax1.axvspan(0.9649 - 0.0042, 0.9649 + 0.0042, color=COL_GRAY, alpha=0.12, label=r"Planck 2018 ($1\sigma$)")
    # BK18 upper bound r < 0.036
    ax1.axhspan(0.036, 0.08, color=COL_RED, alpha=0.12)
    ax1.axhline(0.036, color=COL_RED, lw=1.2, ls="--", label=r"BK18 ($r_{0.05} < 0.036$)")
    ax1.axhline(0.002, color=COL_GRAY, lw=0.9, ls="-.", alpha=0.7)
    ax1.text(0.9782, 0.00145, "LiteBIRD target", fontsize=8, color=COL_GRAY, ha="center")

    # Model I: tanh alpha-attractor (dashed)
    for alpha, col in [(0.05, "#888888"), (0.5, "#666666"), (1.0, "#333333")]:
        arr = d[f"tanh_alpha_{alpha}"]
        ns, r, gw = arr[:, 2], arr[:, 3], arr[:, 4]
        ok = gw < 0.17
        ax1.plot(ns, r, ls="--", color=col, lw=1.3,
                 label=rf"$\tanh$ $\alpha$-attr. ($\alpha={alpha}$)" if alpha in [0.05, 1.0] else None)
        ax1.scatter(ns[ok][::4], r[ok][::4], s=14, color=col, zorder=4)
        ax1.scatter(ns[~ok][::2], r[~ok][::2], s=18, facecolors="none", edgecolors=COL_RED, lw=1.0, zorder=5)

    # Model II: Algebraic-sigmoid (p=3 pole) quintessential attractor (solid colored)
    for phi0, col in [(0.02, COL_GREEN), (0.10, COL_BLUE), (0.40, COL_ORANGE), (1.00, COL_RED)]:
        arr = d[f"alg_phi0_{phi0}"]
        ns, r, gw = arr[:, 2], arr[:, 3], arr[:, 4]
        ok = gw < 0.17
        ax1.plot(ns[ok], r[ok], ls="-", color=col, lw=2.2,
                 label=rf"Alg.-sigmoid ($\phi_0={phi0}\,M_{{\rm Pl}}$)")
        ax1.plot(ns[~ok], r[~ok], ls=":", color=col, lw=1.5)
        ax1.scatter(ns[~ok][::2], r[~ok][::2], s=22, facecolors="none", edgecolors=COL_RED, lw=1.0, zorder=5)

    ax1.set_yscale("log")
    ax1.set_xlim(0.959, 0.981)
    ax1.set_ylim(1.5e-4, 0.06)
    ax1.set_xlabel(r"Scalar spectral index $n_s$")
    ax1.set_ylabel(r"Tensor-to-scalar ratio $r_{0.05}$")
    ax1.set_title(r"(a) Inflationary predictions vs. ACT DR6 & BK18")
    ax1.legend(loc="lower left", fontsize=7.5, ncol=1, frameon=True, framealpha=0.9)

    # --- Panel B: Delta N_eff^GW vs T_reh ---
    ax2.axhspan(0.17, 1e3, color=COL_RED, alpha=0.12)
    ax2.axhline(0.17, color=COL_RED, lw=1.3, ls="--", label=r"BBN+CMB bound ($\Delta N_{\rm eff}^{\rm GW} < 0.17$)")
    for alpha, col in [(0.05, "#777777"), (1.0, "#222222")]:
        arr = d[f"tanh_alpha_{alpha}"]
        ax2.plot(arr[:, 0], arr[:, 4], ls="--", color=col, lw=1.4,
                 label=rf"$\tanh$ $\alpha$-attr. ($\alpha={alpha}$)")
    for phi0, col in [(0.02, COL_GREEN), (0.10, COL_BLUE), (0.40, COL_ORANGE), (1.00, COL_RED)]:
        arr = d[f"alg_phi0_{phi0}"]
        ax2.plot(arr[:, 0], arr[:, 4], ls="-", color=col, lw=2.0,
                 label=rf"Alg.-sigmoid ($\phi_0={phi0}\,M_{{\rm Pl}}$)")

    ax2.axvspan(1e7, 1e13, color=COL_GREEN, alpha=0.08)
    ax2.text(1.5e11, 4e-4, "Viable ACT DR6 +\nGW corridor\n" + r"($10^7$–$10^{13}\,$GeV)",
             fontsize=8.5, color=COL_GREEN, ha="center",
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=COL_GREEN, alpha=0.85))
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(3e5, 3e13)
    ax2.set_ylim(1e-8, 30.0)
    ax2.set_xlabel(r"Reheating temperature $T_{\rm reh}$ [GeV]")
    ax2.set_ylabel(r"Primordial GW $\Delta N_{\rm eff}^{\rm GW}$")
    ax2.set_title(r"(b) Kination GW bound ($\Delta N_{\rm eff}^{\rm GW}$ vs. $T_{\rm reh}$)")
    ax2.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.9)

    fig.tight_layout()
    fig.savefig("figures/fig1_inflation_act_gw.pdf")
    fig.savefig("figures/fig1_inflation_act_gw.png")
    plt.close(fig)
    print("Saved figures/fig1_inflation_act_gw.pdf")


def make_fig2_transition():
    # Exact unbroken trajectory across k(phi): +1 -> -1 from z = 20 to z = 0
    Om0, Or0, lam, c3, mu = 0.31, 9.2e-5, 0.8, 0.25, 1.0
    z_s = 20.0
    N_s = -np.log(1.0 + z_s)
    phi_i, phi_c, d_c, phip_i = -0.015, -0.005, 0.003, 0.02

    def k_fn(phi):
        th = np.tanh((phi - phi_c) / d_c)
        return -th, -(1.0 - th**2) / d_c

    def g_fn(phi):
        gv = c3 * np.exp(mu * phi)
        return gv, mu * gv, mu * mu * gv

    def run_v(V0, dense=False):
        def V_fn(phi):
            v = V0 * np.exp(-lam * phi)
            return v, -lam * v
        rho_m_i = 3.0 * Om0 * np.exp(-3.0 * N_s)
        rho_r_i = 3.0 * Or0 * np.exp(-4.0 * N_s)
        V_i, _ = V_fn(phi_i)
        H_i = np.sqrt((rho_m_i + rho_r_i + V_i) / 3.0)
        k_i, _ = k_fn(phi_i)
        g_i, gp_i, _ = g_fn(phi_i)
        for _ in range(5):
            phid_i = H_i * phip_i
            rp = 0.5*k_i*phid_i**2 + V_i + 3*H_i*phid_i**3*g_i - 0.5*phid_i**4*gp_i
            H_i = np.sqrt((rho_m_i + rho_r_i + rp) / 3.0)
        def rhs(N, y):
            phi, phip, H = y
            rho_m = 3.0 * Om0 * np.exp(-3.0 * N)
            rho_r = 3.0 * Or0 * np.exp(-4.0 * N)
            V, Vp = V_fn(phi)
            kv, kp = k_fn(phi)
            gv, gp, gpp = g_fn(phi)
            q = kgb_k_quantities(phi, phip, H, kv, kp, V, Vp, gv, gp, gpp, rho_m + rho_r, rho_r/3.0)
            return [phip, q['phipp'], -H * q['epsH']]
        t_eval = np.linspace(N_s, 0.0, 900) if dense else None
        return solve_ivp(rhs, (N_s, 0.0), [phi_i, phip_i, H_i], method='Radau', t_eval=t_eval, rtol=1e-9, atol=1e-11)

    V0_star = brentq(lambda v: run_v(v).y[2, -1] - 1.0, 0.5, 6.0, xtol=1e-8)
    sol = run_v(V0_star, dense=True)
    z = np.exp(-sol.t) - 1.0
    ks, Ops, Gs, Fs, cs2, ws = [], [], [], [], [], []
    for i, N in enumerate(sol.t):
        phi, phip, H = sol.y[:, i]
        rho_m = 3.0 * Om0 * np.exp(-3.0 * N)
        rho_r = 3.0 * Or0 * np.exp(-4.0 * N)
        V = V0_star * np.exp(-lam * phi)
        kv, kp = k_fn(phi)
        gv, gp, gpp = g_fn(phi)
        q = kgb_k_quantities(phi, phip, H, kv, kp, V, -lam*V, gv, gp, gpp, rho_m + rho_r, rho_r/3.0)
        ks.append(kv); Ops.append(q['rho_phi']/(3*H**2))
        Gs.append(q['Gs_tilde']); Fs.append(q['Fs_tilde']); cs2.append(q['cs2']); ws.append(q['w_phi'])
    ks, Ops, Gs, Fs, cs2, ws = map(np.array, (ks, Ops, Gs, Fs, cs2, ws))
    zp1 = 1.0 + z

    fig, axes = plt.subplots(3, 1, figsize=(7.2, 7.6), sharex=True)

    # Panel 1: k(phi) and Omega_phi
    ax = axes[0]
    ax.plot(zp1, ks, color=COL_BLUE, lw=2.0, label=r"Kinetic function $k(\phi)$")
    ax.axhline(0.0, color=COL_GRAY, lw=0.8, ls=":")
    ax.set_ylabel(r"$k(\phi)$", color=COL_BLUE)
    ax.set_ylim(-1.18, 1.18)
    ax2 = ax.twinx()
    ax2.plot(zp1, Ops, color=COL_RED, lw=1.8, ls="--", label=r"$\Omega_\phi(z)$")
    ax2.set_ylabel(r"$\Omega_\phi(z)$", color=COL_RED)
    ax2.set_ylim(0.0, 0.80)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper center", frameon=True, framealpha=0.92)
    ax.set_title(r"Ghost-Free Smooth Kinetic Transition ($k: +1 \to -1$) & Late-Time Phantom Crossing")

    # Panel 2: Stability Gs, Fs, cs^2
    ax = axes[1]
    ax.plot(zp1, Gs, color=COL_BLUE, lw=1.9, label=r"$\tilde{G}_S(z)$ (no-ghost)")
    ax.plot(zp1, Fs, color=COL_GREEN, lw=1.9, ls="--", label=r"$\tilde{F}_S(z)$ (gradient)")
    ax.plot(zp1, cs2, color=COL_RED, lw=1.8, ls="-.", label=r"$c_s^2(z) = \tilde{F}_S / \tilde{G}_S$")
    ax.axhline(0.0, color="black", lw=0.8, ls=":")
    ax.set_yscale("log")
    ax.set_ylim(0.2, 130.0)
    ax.set_ylabel(r"Stability functions")
    ax.legend(loc="upper left", frameon=True)

    # Panel 3: w_phi(z)
    ax = axes[2]
    ax.plot(zp1, ws, color=COL_PURPLE, lw=2.2, label=r"$w_\phi(z)$ (Braided KGB)")
    ax.axhline(-1.0, color="black", lw=1.0, ls="--", label=r"Phantom divide ($w = -1$)")
    ax.fill_between(zp1, ws, -1.0, where=(ws < -1.0), color=COL_PURPLE, alpha=0.20, label=r"Stable phantom regime")
    ax.set_ylim(-1.18, 0.35)
    ax.set_ylabel(r"$w_\phi(z)$")
    ax.set_xlabel(r"$1 + z$")
    ax.set_xscale("log")
    ax.set_xlim(1.0, 21.0)
    ax.set_xticks([1, 1.5, 2, 3, 5, 10, 20])
    ax.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    fig.savefig("figures/fig2_unbroken_transition.pdf")
    fig.savefig("figures/fig2_unbroken_transition.png")
    plt.close(fig)
    print("Saved figures/fig2_unbroken_transition.pdf")


def make_fig3_wz_and_bao(summary, ds):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.4))

    z_eval = np.linspace(0.0, 2.2, 220)
    # --- Panel A: w_DE(z) posterior bands ---
    for sn_name, col, lbl in [("des", COL_RED, "KGB-min (CMB+DESI+DES-Dovekie)"),
                              ("pantheon", COL_BLUE, "KGB-min (CMB+DESI+Pantheon+)")]:
        ch = np.load(f"data/mcmc_chains_{sn_name}.npz")
        samples = ch["kgb_min"]
        idx_sub = np.linspace(0, len(samples) - 1, 180, dtype=int)
        w_curves = []
        for idx in idx_sub:
            p = samples[idx]
            out = solve_kgb_background_fast(p[0], p[1], p[3], 10.0**p[4], 1.0, return_diagnostics=True)
            if out is not None:
                _, d = out
                w_curves.append(np.interp(z_eval, d['z'], d['w']))
        w_curves = np.array(w_curves)
        lo2, lo1, med, hi1, hi2 = np.percentile(w_curves, [2.5, 16, 50, 84, 97.5], axis=0)
        ax1.fill_between(z_eval, lo1, hi1, color=col, alpha=0.25)
        if sn_name == "des":
            ax1.fill_between(z_eval, lo2, hi2, color=col, alpha=0.10)
        # Plot best-fit curve
        bp = summary[sn_name]["KGB_min"]["best_p"]
        _, db = solve_kgb_background_fast(bp[0], bp[1], bp[3], 10.0**bp[4], 1.0, return_diagnostics=True)
        ax1.plot(db['z'], db['w'], color=col, lw=2.1, label=lbl)

    # Overlay DES-Dovekie w0waCDM best fit
    bc = summary["des"]["w0waCDM"]["best_p"]
    w_cpl = bc[3] + bc[4] * z_eval / (1.0 + z_eval)
    ax1.plot(z_eval, w_cpl, color=COL_GRAY, lw=1.6, ls="--",
             label=rf"$w_0w_a$CDM best fit ($w_0={bc[3]:.2f}, w_a={bc[4]:.2f}$)")
    ax1.axhline(-1.0, color="black", lw=1.0, ls=":", label=r"$\Lambda$CDM ($w=-1$)")
    ax1.set_xlim(0.0, 2.2)
    ax1.set_ylim(-1.35, -0.60)
    ax1.set_xlabel(r"Redshift $z$")
    ax1.set_ylabel(r"Dark energy equation of state $w_\phi(z)$")
    ax1.set_title(r"(a) Reconstructed $w_\phi(z)$ ($68\%$ & $95\%$ CL)")
    ax1.legend(loc="lower left", fontsize=7.8, frameon=True, framealpha=0.92)

    # --- Panel B: DESI DR2 BAO distances relative to best-fit LCDM (DES-Dovekie) ---
    bl = summary["des"]["LCDM"]["best_p"]
    bk = summary["des"]["KGB_min"]["best_p"]
    bc = summary["des"]["w0waCDM"]["best_p"]

    E_l = lambda z: E_w0wa(z, bl[0], bl[1], -1.0, 0.0)
    E_c = lambda z: E_w0wa(z, bc[0], bc[1], bc[3], bc[4])
    E_k = solve_kgb_background_fast(bk[0], bk[1], bk[3], 10.0**bk[4], 1.0)

    rd_l = r_drag_camb_accurate(bl[1], bl[0], bl[2])
    rd_c = r_drag_camb_accurate(bc[1], bc[0], bc[2])
    rd_k = r_drag_camb_accurate(bk[1], bk[0], bk[2])

    from scipy.integrate import cumulative_trapezoid
    zg = np.linspace(0.0, 2.5, 600)
    def get_dm_dh(E_fn, H0, rd):
        DM = np.concatenate([[0.0], cumulative_trapezoid(1.0 / E_fn(zg), zg)]) * (C_KMS / H0)
        DH = (C_KMS / H0) / E_fn(zg)
        return DM / rd, DH / rd

    DM_l, DH_l = get_dm_dh(E_l, bl[1], rd_l)
    DM_c, DH_c = get_dm_dh(E_c, bc[1], rd_c)
    DM_k, DH_k = get_dm_dh(E_k, bk[1], rd_k)

    ax2.axhline(1.0, color="black", lw=1.0, ls=":")
    ax2.plot(zg[1:], DM_k[1:] / DM_l[1:], color=COL_RED, lw=2.0, label=r"$D_M/r_d$ (KGB-min / $\Lambda$CDM)")
    ax2.plot(zg[1:], DH_k[1:] / DH_l[1:], color=COL_BLUE, lw=2.0, ls="-.", label=r"$D_H/r_d$ (KGB-min / $\Lambda$CDM)")
    ax2.plot(zg[1:], DM_c[1:] / DM_l[1:], color=COL_RED, lw=1.1, ls="--", alpha=0.65, label=r"$D_M/r_d$ ($w_0w_a$CDM / $\Lambda$CDM)")
    ax2.plot(zg[1:], DH_c[1:] / DH_l[1:], color=COL_BLUE, lw=1.1, ls="--", alpha=0.65)

    # Plot official DESI DR2 data points normalized to LCDM
    sig_desi = np.sqrt(np.diag(ds.desi_cov))
    for i, (zi, val, sig, qty) in enumerate(zip(ds.desi_z, ds.desi_val, sig_desi, ds.desi_qty)):
        dm_i = np.interp(zi, zg, DM_l)
        dh_i = np.interp(zi, zg, DH_l)
        dv_i = (zi * dm_i**2 * dh_i)**(1.0 / 3.0)
        if qty == "DM_over_rs":
            ax2.errorbar(zi - 0.015, val / dm_i, yerr=sig / dm_i, fmt="o", ms=5, color=COL_RED,
                         capsize=2.5, label="DESI DR2 $D_M/r_d$" if i == 1 else None)
        elif qty == "DH_over_rs":
            ax2.errorbar(zi + 0.015, val / dh_i, yerr=sig / dh_i, fmt="s", ms=4.5, color=COL_BLUE,
                         capsize=2.5, label="DESI DR2 $D_H/r_d$" if i == 2 else None)
        elif qty == "DV_over_rs":
            ax2.errorbar(zi, val / dv_i, yerr=sig / dv_i, fmt="^", ms=5.5, color=COL_GREEN,
                         capsize=2.5, label="DESI DR2 $D_V/r_d$ (BGS)")

    ax2.set_xlim(0.15, 2.48)
    ax2.set_ylim(0.935, 1.055)
    ax2.set_xlabel(r"Effective redshift $z_{\rm eff}$")
    ax2.set_ylabel(r"BAO distance ratio relative to $\Lambda$CDM")
    ax2.set_title(r"(b) DESI DR2 BAO measurements vs. best-fit models")
    ax2.legend(loc="lower right", fontsize=7.5, ncol=2, frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig("figures/fig3_wz_and_bao.pdf")
    fig.savefig("figures/fig3_wz_and_bao.png")
    plt.close(fig)
    print("Saved figures/fig3_wz_and_bao.pdf")


def make_fig4_vainshtein(summary):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3))

    # --- Panel A: Exact nonlinear Vainshtein profile around the Sun ---
    # Exact analytical solution from Stage 1:
    #   Delta Phi'/Phi_N' = (mu_QS - 1) * [ 2 / (1 + sqrt(1 + (r_t / r)^3)) ]
    # Wait: check exact relation!
    #   y_phi = -4 X g y_N / (Fs + sqrt(Fs^2 + 16 X g^2 y_N))
    #   (y_Phi - y_N)/y_N = -(X g / Mpl^2) (y_phi / y_N)
    #                     = (4 X^2 g^2 / Mpl^2) / (Fs + sqrt(Fs^2 + 16 X g^2 y_N))
    #                     = (2 X^2 g^2 / (Mpl^2 Fs)) * [ 2 / (1 + sqrt(1 + 16 X g^2 y_N / Fs^2)) ]
    #   Note: 2 X^2 g^2 / (Mpl^2 Fs) = mu_QS - 1 !
    #   And 16 X g^2 y_N / Fs^2 = (r_tr / r)^3, where in r << r_tr:
    #     (mu_QS - 1) * 2 * (r / r_tr)^(3/2) = (r / r_V^(Phi))^(3/2)
    #     => r_tr = r_V^(Phi) * [ 2 * (mu_QS - 1) ]^(2/3) !!
    #   Verify! At r >> r_tr: Delta Phi'/Phi_N' -> mu_QS - 1.
    #   At r << r_tr: Delta Phi'/Phi_N' -> (mu_QS - 1) * 2 * (r / (r_V * (2(mu-1))^(2/3)))^(3/2) = (r / r_V)^(3/2) ! EXACT!

    r_AU = np.geomspace(0.3, 3e9, 500)      # 0.3 AU to ~15 kpc
    r_pc = r_AU / 206264.806

    for sn_name, col, lbl in [("des", COL_RED, "DES-Dovekie best fit"),
                              ("pantheon", COL_BLUE, "Pantheon+ best fit")]:
        bd = summary[sn_name]["KGB_min"]["best_diag"]
        mu0 = bd["mu_qs0"]
        rV = bd["rV_pc"]
        r_tr = rV * (2.0 * (mu0 - 1.0))**(2.0 / 3.0)
        dF_F = (mu0 - 1.0) * 2.0 / (1.0 + np.sqrt(1.0 + (r_tr / r_pc)**3))
        ax1.plot(r_pc, dF_F, color=col, lw=2.1,
                 label=rf"{lbl} ($r_V^{{(\Phi)}}={rV:.0f}\,$pc)")

    # Cassini bound at Saturn (~10 AU = 4.85e-5 pc)
    r_saturn = 10.0 / 206264.806
    r_earth = 1.0 / 206264.806
    ax1.axvline(r_earth, color=COL_GRAY, lw=0.9, ls=":")
    ax1.text(r_earth * 1.4, 2e-13, "1 AU", fontsize=8, color=COL_GRAY, rotation=90)
    ax1.axvline(r_saturn, color=COL_ORANGE, lw=1.1, ls="--")
    ax1.scatter([r_saturn], [2.3e-5], marker="v", s=55, color=COL_ORANGE, zorder=6,
                label=r"Cassini bound ($|\gamma-1|<2.3\times 10^{-5}$)")
    ax1.axhspan(2.3e-5, 1.0, xmin=0.0, xmax=0.35, color=COL_ORANGE, alpha=0.10)
    ax1.text(2e-6, 7e-5, "Cassini excluded\n(unscreened)", fontsize=7.8, color="#A05000")

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(1.5e-6, 1.5e4)
    ax1.set_ylim(1e-14, 1.0)
    ax1.set_xlabel(r"Distance from the Sun $r$ [pc]")
    ax1.set_ylabel(r"Fractional fifth force $\Delta\Phi'(r) / \Phi_N'(r)$")
    ax1.set_title(r"(a) Exact Solar System Vainshtein screening profile")
    ax1.legend(loc="lower right", fontsize=7.8, frameon=True, framealpha=0.92)

    # --- Panel B: Cosmological mu_QS(z) = G_eff / G_N and |alpha_B(z)| ---
    z_eval = np.linspace(0.0, 2.2, 200)
    for sn_name, col, lbl in [("des", COL_RED, "DES-Dovekie"),
                              ("pantheon", COL_BLUE, "Pantheon+")]:
        ch = np.load(f"data/mcmc_chains_{sn_name}.npz")
        samples = ch["kgb_min"]
        idx_sub = np.linspace(0, len(samples) - 1, 150, dtype=int)
        mu_curves, aB_curves = [], []
        for idx in idx_sub:
            p = samples[idx]
            out = solve_kgb_background_fast(p[0], p[1], p[3], 10.0**p[4], 1.0, return_diagnostics=True)
            if out is not None:
                _, d = out
                mu_curves.append(np.interp(z_eval, d['z'], d['mu_qs']))
                aB_curves.append(np.interp(z_eval, d['z'], np.abs(d['alpha_B'])))
        mu_curves = np.array(mu_curves)
        lo1, med, hi1 = np.percentile(mu_curves, [16, 50, 84], axis=0)
        ax2.fill_between(z_eval, lo1, hi1, color=col, alpha=0.22)
        bp = summary[sn_name]["KGB_min"]["best_p"]
        _, db = solve_kgb_background_fast(bp[0], bp[1], bp[3], 10.0**bp[4], 1.0, return_diagnostics=True)
        ax2.plot(db['z'], db['mu_qs'], color=col, lw=2.0, label=rf"$\mu_{{\rm QS}}(z) = G_{{\rm eff}}/G_N$ ({lbl})")
        ax2.plot(db['z'], 1.0 + np.abs(db['alpha_B']), color=col, lw=1.4, ls="--", alpha=0.8,
                 label=rf"$1 + |\alpha_B(z)|$ ({lbl})")

    ax2.axhline(1.0, color="black", lw=1.0, ls=":", label=r"GR ($\mu_{\rm QS} = 1, \alpha_B = 0$)")
    ax2.set_xlim(0.0, 2.2)
    ax2.set_ylim(0.95, 2.15)
    ax2.set_xlabel(r"Redshift $z$")
    ax2.set_ylabel(r"Effective linear coupling")
    ax2.set_title(r"(b) Unscreened linear-scale coupling $\mu_{\rm QS}(z)$ & $|\alpha_B(z)|$")
    ax2.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig("figures/fig4_vainshtein_screening.pdf")
    fig.savefig("figures/fig4_vainshtein_screening.png")
    plt.close(fig)
    print("Saved figures/fig4_vainshtein_screening.pdf")


def make_fig5_posteriors(summary):
    ch_pp = np.load("data/mcmc_chains_pantheon.npz")
    ch_des = np.load("data/mcmc_chains_des.npz")

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 8.2))

    # (a) (Om, H0) comparison on DES-Dovekie
    ax = axes[0, 0]
    plot_2d_contour(ax, ch_des["lcdm"][:, 0], ch_des["lcdm"][:, 1], COL_GRAY, r"$\Lambda$CDM (DES-Dovekie)")
    plot_2d_contour(ax, ch_des["cpl"][:, 0], ch_des["cpl"][:, 1], COL_BLUE, r"$w_0w_a$CDM (DES-Dovekie)", ls="--")
    plot_2d_contour(ax, ch_des["kgb_min"][:, 0], ch_des["kgb_min"][:, 1], COL_RED, r"KGB-min (DES-Dovekie)")
    ax.set_xlabel(r"$\Omega_m$")
    ax.set_ylabel(r"$H_0$ [km s$^{-1}$ Mpc$^{-1}$]")
    ax.set_title(r"(a) Background parameters ($\Omega_m, H_0$)")
    ax.legend(loc="upper right", fontsize=8, frameon=True)

    # (b) (lam, log10 c3) Pantheon+ vs DES-Dovekie
    ax = axes[0, 1]
    plot_2d_contour(ax, ch_pp["kgb_min"][:, 3], ch_pp["kgb_min"][:, 4], COL_BLUE, "CMB + DESI DR2 + Pantheon+")
    plot_2d_contour(ax, ch_des["kgb_min"][:, 3], ch_des["kgb_min"][:, 4], COL_RED, "CMB + DESI DR2 + DES-Dovekie")
    ax.set_xlabel(r"Potential slope $\lambda$")
    ax.set_ylabel(r"Braiding coupling $\log_{10} c_3$")
    ax.set_title(r"(b) KGB-min physical parameter posterior")
    ax.legend(loc="upper right", fontsize=8, frameon=True)

    # (c) Derived (w0, w(z=1)) showing phantom-crossing quadrant!
    ax = axes[1, 0]
    ax.fill_between([-1.0, -0.55], -1.35, -1.0, color=COL_GREEN, alpha=0.07)
    ax.axvline(-1.0, color="black", lw=0.9, ls=":")
    ax.axhline(-1.0, color="black", lw=0.9, ls=":")
    # CPL w(1) = w0 + 0.5*wa
    cpl_w0 = ch_des["cpl"][:, 3]
    cpl_w1 = ch_des["cpl"][:, 3] + 0.5 * ch_des["cpl"][:, 4]
    plot_2d_contour(ax, cpl_w0, cpl_w1, COL_GRAY, r"$w_0w_a$CDM (DES-Dovekie)", ls="--", fill=False)
    plot_2d_contour(ax, ch_pp["kgb_min_der"][:, 0], ch_pp["kgb_min_der"][:, 2], COL_BLUE, "KGB-min (Pantheon+)", bins=18, smooth=1.4)
    plot_2d_contour(ax, ch_des["kgb_min_der"][:, 0], ch_des["kgb_min_der"][:, 2], COL_RED, "KGB-min (DES-Dovekie)", bins=18, smooth=1.4)
    ax.scatter([-1.0], [-1.0], marker="*", s=95, color="black", zorder=7, label=r"$\Lambda$CDM")
    ax.text(-0.635, -1.18, "Phantom-crossing\nquadrant", fontsize=8, color=COL_GREEN, ha="center")
    ax.set_xlabel(r"$w_\phi(z=0)$")
    ax.set_ylabel(r"$w_\phi(z=1)$")
    ax.set_xlim(-1.05, -0.55)
    ax.set_ylim(-1.32, -0.82)
    ax.set_title(r"(c) Derived phantom-crossing plane $(w_0,\, w(z=1))$")
    ax.legend(loc="upper right", fontsize=7.6, frameon=True)

    # (d) Derived (|alpha_B(0)|, r_V^(Phi) [pc]) — exact scaling r_V ~ |alpha_B|^{-2/3} on log-y!
    ax = axes[1, 1]
    ax.scatter(np.abs(ch_pp["kgb_min_der"][:, 4]), ch_pp["kgb_min_der"][:, 6],
               s=16, alpha=0.45, color=COL_BLUE, edgecolors="none", label="KGB-min posterior (Pantheon+)")
    ax.scatter(np.abs(ch_des["kgb_min_der"][:, 4]), ch_des["kgb_min_der"][:, 6],
               s=16, alpha=0.55, color=COL_RED, edgecolors="none", label="KGB-min posterior (DES-Dovekie)")
    aB_line = np.linspace(0.05, 1.35, 200)
    rS_km = 2.95325
    cH0_km = (C_KMS / 67.7) * 3.08567758e19
    rV_line = (4.0 * rS_km * cH0_km**2 / (aB_line**2))**(1.0 / 3.0) / 3.08567758e13
    ax.plot(aB_line, rV_line, color="black", lw=1.2, ls="--", label=r"Analytical $r_V^{(\Phi)} \propto |\alpha_B(0)|^{-2/3}$")
    ax.axhline(100.0, color=COL_GREEN, lw=1.0, ls=":", alpha=0.85)
    ax.text(0.65, 112.0, r"$r_V^{(\Phi)} \gg r_{\rm Solar} \sim 5\times 10^{-5}\,$pc", fontsize=8, color=COL_GREEN, ha="center")
    ax.set_yscale("log")
    ax.set_xlim(0.0, 1.35)
    ax.set_ylim(80.0, 3500.0)
    ax.set_xlabel(r"Present braiding amplitude $|\alpha_B(0)|$")
    ax.set_ylabel(r"Solar Vainshtein radius $r_V^{(\Phi)}$ [pc]")
    ax.set_title(r"(d) Posterior Solar System Vainshtein radius")
    ax.legend(loc="upper right", fontsize=7.8, frameon=True)

    fig.tight_layout()
    fig.savefig("figures/fig5_mcmc_posteriors.pdf")
    fig.savefig("figures/fig5_mcmc_posteriors.png")
    plt.close(fig)
    print("Saved figures/fig5_mcmc_posteriors.pdf")


def main():
    with open("data/stage3_mcmc_summary.json") as f:
        summary = json.load(f)
    ds = CosmologyDatasets("data")
    make_fig1_inflation()
    make_fig2_transition()
    make_fig3_wz_and_bao(summary, ds)
    make_fig4_vainshtein(summary)
    make_fig5_posteriors(summary)
    print("ALL 5 PUBLICATION FIGURES GENERATED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
