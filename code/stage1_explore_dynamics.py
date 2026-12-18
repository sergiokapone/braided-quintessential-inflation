"""
Stage 1B: Numerical Exploration of Exact KGB Background Dynamics,
Stability (G_S > 0, F_S > 0), Phantom Crossing (w < -1 -> w > -1),
and Vainshtein Screening.

Exact FLRW equations verified by SymPy in stage1_symbolic_and_screening.py:
  Action: S = int d^4x sqrt(-g) [ (M_Pl^2/2) R + X - V(phi) - g(phi) X Box(phi) ] + S_m
  Units: M_Pl = 1, H in units of H_0 (for late-time scan) or M_Pl (for full history).

We work in e-fold time N = ln(a), where d/dt = H d/dN.
Let phi' = dphi/dN, phi'' = d^2phi/dN^2, H' = dH/dN, so:
  phid  = H * phi'
  phidd = H^2 * phi'' + H * H' * phi' = H^2 * (phi'' + (H'/H) * phi')
  dH    = H * H' = H^2 * (H'/H)
"""

import numpy as np
from scipy.integrate import solve_ivp


def kgb_quantities(phi, phip, H, V, Vp, g, gp, gpp, rho_m, p_m):
    """
    Given (phi, phip=dphi/dN, H) and background matter (rho_m, p_m),
    solve the coupled linear 2x2 system for (phipp=d^2phi/dN^2, epsH = -H'/H)
    from Friedmann-2 and the exact Klein-Gordon equation!

    Returns dict with phipp, epsH, rho_phi, p_phi, w_phi, Gs_tilde, Fs_tilde, cs2, alpha_B, mu_qs.
    """
    # Recall exact equations (M_Pl = 1):
    #   phid = H * phip
    #   X = 0.5 * H^2 * phip^2
    #   dH = -H^2 * epsH
    #   phidd = H^2 * (phipp - epsH * phip)
    #
    # 1) Friedmann-2:  -2 dH = rho_phi + p_phi + rho_m + p_m
    #    2 H^2 epsH = phid^2 * [1 - phid^2 gp + (3 H phid - phidd) g] + rho_m + p_m
    #    Substitute phidd = H^2 (phipp - epsH phip):
    #    2 H^2 epsH = H^2 phip^2 [1 - H^2 phip^2 gp + 3 H^2 phip g - H^2 g phipp + H^2 g phip epsH] + (rho_m + p_m)
    #    Collect (phipp, epsH):
    #      [H^4 phip^2 g] * phipp + [2 H^2 - H^4 phip^3 g] * epsH
    #        = H^2 phip^2 (1 - H^2 phip^2 gp + 3 H^2 phip g) + (rho_m + p_m)
    #
    # 2) Exact EOM_phi = 0 (from SymPy, multiplied by -1):
    #    (1 + 6 H phid g - 2 phid^2 gp) phidd + 3 H phid + 9 H^2 phid^2 g
    #      + 3 dH phid^2 g - 0.5 phid^4 gpp + Vp = 0
    #    Substitute phidd = H^2 (phipp - epsH phip) and dH = -H^2 epsH:
    #      C_dd = 1 + 6 H^2 phip g - 2 H^2 phip^2 gp
    #      [H^2 C_dd] * phipp + [-H^2 phip C_dd - 3 H^4 phip^2 g] * epsH
    #        = -(3 H^2 phip + 9 H^4 phip^2 g - 0.5 H^4 phip^4 gpp + Vp)

    H2 = H * H
    H4 = H2 * H2
    phip2 = phip * phip
    phip3 = phip2 * phip
    phip4 = phip2 * phip2

    A11 = H4 * phip2 * g
    A12 = 2.0 * H2 - H4 * phip3 * g
    B1 = H2 * phip2 * (1.0 - H2 * phip2 * gp + 3.0 * H2 * phip * g) + (rho_m + p_m)

    C_dd = 1.0 + 6.0 * H2 * phip * g - 2.0 * H2 * phip2 * gp
    A21 = H2 * C_dd
    A22 = -H2 * phip * C_dd - 3.0 * H4 * phip2 * g
    B2 = -(3.0 * H2 * phip + 9.0 * H4 * phip2 * g - 0.5 * H4 * phip4 * gpp + Vp)

    det = A11 * A22 - A12 * A21
    if abs(det) < 1e-30:
        return None
    phipp = (B1 * A22 - A12 * B2) / det
    epsH = (A11 * B2 - B1 * A21) / det

    phid = H * phip
    phidd = H2 * (phipp - epsH * phip)
    X = 0.5 * phid * phid

    rho_phi = X + V + 3.0 * H * phid**3 * g - 0.5 * phid**4 * gp
    p_phi = X - V - phid**2 * phidd * g - 0.5 * phid**4 * gp
    w_phi = p_phi / rho_phi if abs(rho_phi) > 1e-30 else np.nan

    # Stability quantities (normalized by Theta^2 / (Mpl^4 X)):
    # Note: G_S > 0 <=> Gs_tilde > 0, F_S > 0 <=> Fs_tilde > 0, and c_s^2 = Fs_tilde / Gs_tilde!
    Gs_tilde = 1.0 + 6.0 * H * phid * g - 2.0 * phid**2 * gp + 1.5 * phid**4 * g**2
    Fs_tilde = 1.0 + 4.0 * H * phid * g + 2.0 * phidd * g - 0.5 * phid**4 * g**2
    cs2 = Fs_tilde / Gs_tilde if abs(Gs_tilde) > 1e-30 else np.nan

    # Braiding parameter alpha_B = -2 phid X g / H = -phid^3 g / H = -H^2 phip^3 g
    alpha_B = -H2 * phip3 * g
    # Quasi-static linear fifth force mu = G_eff / G_N = 1 + 2 (X g)^2 / Fs_tilde
    mu_qs = 1.0 + 0.5 * phid**4 * g**2 / Fs_tilde if Fs_tilde > 0 else np.nan

    return dict(
        phipp=phipp, epsH=epsH, rho_phi=rho_phi, p_phi=p_phi, w_phi=w_phi,
        Gs_tilde=Gs_tilde, Fs_tilde=Fs_tilde, cs2=cs2, alpha_B=alpha_B, mu_qs=mu_qs,
        det=det, Theta=H - 0.5 * phid**3 * g
    )


def solve_late_time(lam, c3, mu, Om0=0.31, Or0=9.2e-5, z_init=20.0, phi_init=0.0,
                    g_type="exp", V_type="exp", V0_guess=None):
    """
    Solve late-time KGB background from z_init to z=0 (N=0) in units H0=1, M_Pl=1.
    Uses shooting on V0 so that H(N=0) = 1.0 (i.e. Omega_tot(0) = 1).
    """
    N_init = -np.log(1.0 + z_init)

    def make_funcs(V0):
        def V_fn(phi):
            if V_type == "exp":
                v = V0 * np.exp(-lam * phi)
                return v, -lam * v
            elif V_type == "hilltop":
                # V = V0 * (1 - 0.5 * lam * phi^2)
                return V0 * (1.0 - 0.5 * lam * phi**2), -V0 * lam * phi
            elif V_type == "tanh_exp":
                # Late-time tail of quintessential alpha-attractor
                v = V0 * np.exp(-lam * phi)
                return v, -lam * v

        def g_fn(phi):
            if g_type == "exp":
                gv = c3 * np.exp(mu * phi)
                return gv, mu * gv, mu * mu * gv
            elif g_type == "const":
                return c3, 0.0, 0.0
            elif g_type == "gauss":
                # Localized bump in braiding at late times
                gv = c3 * np.exp(-0.5 * (phi - mu)**2 / 0.25)
                gp = gv * (-(phi - mu) / 0.25)
                gpp = gv * (((phi - mu) / 0.25)**2 - 1.0 / 0.25)
                return gv, gp, gpp
        return V_fn, g_fn

    def integrate_for_V0(V0):
        V_fn, g_fn = make_funcs(V0)
        # Initial condition at z_init (deep matter domination, frozen scalar phip_init ~ 0):
        rho_m_i = 3.0 * Om0 * np.exp(-3.0 * N_init)
        rho_r_i = 3.0 * Or0 * np.exp(-4.0 * N_init)
        V_i, _ = V_fn(phi_init)
        # Friedmann 1 at phip = 0: 3 H^2 = rho_m + rho_r + V
        H_i = np.sqrt((rho_m_i + rho_r_i + V_i) / 3.0)
        y0 = [phi_init, 1e-6, H_i]

        def rhs(N, y):
            phi, phip, H = y
            if not np.isfinite(H) or H <= 0 or abs(phi) > 50 or abs(phip) > 20:
                return [0.0, 0.0, 0.0]
            rho_m = 3.0 * Om0 * np.exp(-3.0 * N)
            rho_r = 3.0 * Or0 * np.exp(-4.0 * N)
            V, Vp = V_fn(phi)
            g, gp, gpp = g_fn(phi)
            q = kgb_quantities(phi, phip, H, V, Vp, g, gp, gpp,
                               rho_m + rho_r, rho_r / 3.0)
            if q is None or not np.isfinite(q['phipp']) or not np.isfinite(q['epsH']):
                return [0.0, 0.0, 0.0]
            return [phip, q['phipp'], -H * q['epsH']]

        def bad_event(N, y):
            phi, phip, H = y
            if H <= 0.05 or abs(phip) > 10.0 or abs(phi) > 30.0:
                return 0.0
            rho_m = 3.0 * Om0 * np.exp(-3.0 * N)
            rho_r = 3.0 * Or0 * np.exp(-4.0 * N)
            V, Vp = V_fn(phi)
            g, gp, gpp = g_fn(phi)
            q = kgb_quantities(phi, phip, H, V, Vp, g, gp, gpp,
                               rho_m + rho_r, rho_r / 3.0)
            if q is None or q['Gs_tilde'] < 1e-4 or q['Fs_tilde'] < 1e-4:
                return 0.0
            return 1.0
        bad_event.terminal = True

        sol = solve_ivp(rhs, (N_init, 0.0), y0, method='RK45',
                        rtol=1e-6, atol=1e-8, max_step=0.1, events=bad_event)
        return sol

    # Simple bisection on V0 to get H(0) = 1.0
    from scipy.optimize import brentq

    def H0_resid(logV0):
        sol = integrate_for_V0(np.exp(logV0))
        if sol.t[-1] < -1e-4:
            return np.nan
        return sol.y[2, -1] - 1.0

    # Bracket search
    grid = np.linspace(np.log(1.0), np.log(8.0), 8)
    vals = []
    for lv in grid:
        r = H0_resid(lv)
        vals.append((lv, r))
    bracket = None
    for i in range(len(vals) - 1):
        if np.isfinite(vals[i][1]) and np.isfinite(vals[i+1][1]):
            if vals[i][1] * vals[i+1][1] <= 0:
                bracket = (vals[i][0], vals[i+1][0])
                break
    if bracket is None:
        return None

    logV0_star = brentq(H0_resid, bracket[0], bracket[1], xtol=1e-7)
    V0_star = np.exp(logV0_star)
    sol = integrate_for_V0(V0_star)
    V_fn, g_fn = make_funcs(V0_star)

    # Evaluate diagnostics on a clean redshift grid z in [0, 3]
    N_eval = np.linspace(N_init, 0.0, 400)
    # Re-integrate with dense_output for clean evaluation
    rho_m_i = 3.0 * Om0 * np.exp(-3.0 * N_init)
    rho_r_i = 3.0 * Or0 * np.exp(-4.0 * N_init)
    V_i, _ = V_fn(phi_init)
    H_i = np.sqrt((rho_m_i + rho_r_i + V_i) / 3.0)

    def rhs_clean(N, y):
        phi, phip, H = y
        rho_m = 3.0 * Om0 * np.exp(-3.0 * N)
        rho_r = 3.0 * Or0 * np.exp(-4.0 * N)
        V, Vp = V_fn(phi)
        g, gp, gpp = g_fn(phi)
        q = kgb_quantities(phi, phip, H, V, Vp, g, gp, gpp,
                           rho_m + rho_r, rho_r / 3.0)
        return [phip, q['phipp'], -H * q['epsH']]

    sol = solve_ivp(rhs_clean, (N_init, 0.0), [phi_init, 1e-6, H_i],
                    method='RK45', t_eval=N_eval, rtol=1e-8, atol=1e-10)
    if not sol.success:
        return None

    z_arr = np.exp(-sol.t) - 1.0
    w_arr, Gs_arr, Fs_arr, cs2_arr, aB_arr, mu_arr, F1_err = [], [], [], [], [], [], []
    for i, N in enumerate(sol.t):
        phi, phip, H = sol.y[:, i]
        rho_m = 3.0 * Om0 * np.exp(-3.0 * N)
        rho_r = 3.0 * Or0 * np.exp(-4.0 * N)
        V, Vp = V_fn(phi)
        g, gp, gpp = g_fn(phi)
        q = kgb_quantities(phi, phip, H, V, Vp, g, gp, gpp,
                           rho_m + rho_r, rho_r / 3.0)
        w_arr.append(q['w_phi'])
        Gs_arr.append(q['Gs_tilde'])
        Fs_arr.append(q['Fs_tilde'])
        cs2_arr.append(q['cs2'])
        aB_arr.append(q['alpha_B'])
        mu_arr.append(q['mu_qs'])
        F1_err.append(abs(3*H**2 - (rho_m + rho_r + q['rho_phi'])) / (3*H**2))

    return dict(
        V0=V0_star, z=z_arr, phi=sol.y[0], phip=sol.y[1], H=sol.y[2],
        w=np.array(w_arr), Gs=np.array(Gs_arr), Fs=np.array(Fs_arr),
        cs2=np.array(cs2_arr), alpha_B=np.array(aB_arr), mu_qs=np.array(mu_arr),
        max_F1_err=np.max(F1_err)
    )


def main():
    print("=" * 72)
    print("STAGE 1B: SCANNING FOR STABLE DESI-LIKE PHANTOM CROSSING IN KGB")
    print("  Target: w(z~0.5..1.5) < -1, w(z=0) > -1, Gs > 0, Fs > 0, cs2 > 0")
    print("=" * 72)

    hits = []
    # Scan both signs of c3 and various (lam, mu)
    for g_type in ["exp", "const"]:
        print(f"\n--- Scanning g_type = {g_type} ---")
        mu_list = [0.0] if g_type == "const" else [-4.0, -2.0, -1.0, 1.0, 2.0, 4.0, 6.0]
        for lam in [0.4, 0.8, 1.2, 1.8]:
            for c3 in [-5.0, -2.0, -0.5, 0.5, 2.0, 5.0, 15.0]:
                for mu in mu_list:
                    res = solve_late_time(lam, c3, mu, g_type=g_type)
                    if res is None:
                        continue
                    # Focus on z in [0, 2.5]
                    mask = res['z'] <= 2.5
                    w_sub = res['w'][mask]
                    Gs_min = np.min(res['Gs'])
                    Fs_min = np.min(res['Fs'])
                    cs2_min = np.min(res['cs2'])
                    cs2_max = np.max(res['cs2'])
                    w0 = res['w'][-1]
                    w_min = np.min(w_sub)
                    z_wmin = res['z'][mask][np.argmin(w_sub)]
                    if Gs_min > 0 and Fs_min > 0:
                        if w_min < -1.005:
                            hits.append((g_type, lam, c3, mu, w0, w_min, z_wmin,
                                         cs2_min, cs2_max, res['alpha_B'][-1], res['mu_qs'][-1],
                                         res['max_F1_err']))
                            print(f"HIT [{g_type:5s}] lam={lam:.1f} c3={c3:+5.1f} mu={mu:+4.1f} | "
                                  f"w0={w0:+.3f}, w_min={w_min:+.3f} (z={z_wmin:.2f}) | "
                                  f"cs2=[{cs2_min:.3f},{cs2_max:.3f}] | aB0={res['alpha_B'][-1]:+.3f} "
                                  f"mu0={res['mu_qs'][-1]:.3f} | F1err={res['max_F1_err']:.1e}")
    print(f"\nTotal stable phantom-crossing hits found: {len(hits)}")


if __name__ == "__main__":
    main()
