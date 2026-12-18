"""
Stage 2: Early-Universe Inflation, Kination, and Primordial GW Analysis.

Compares TWO unified quintessential potentials inside our Braided KGB framework:
  Model I  (Exponential alpha-attractor): V(phi) = M^4 exp[-gamma*(1 + tanh(phi/sqrt(6*alpha)))]
           -> predicts n_s ~ 1 - 2/N_*, squeezed by ACT DR6 (n_s = 0.974 +/- 0.003) + GW Delta N_eff!
  Model II (Algebraic-sigmoid / p=3 pole quintessential attractor):
           V(phi) = M^4 exp[-gamma*(1 + phi/sqrt(phi^2 + phi_0^2)) - (lam/2)*(phi + sqrt(phi^2 + phi_0^2))]
           -> predicts n_s ~ 1 - 3/(2 N_*) ~ 0.974 at N_* ~ 58-62, hitting ACT DR6 dead center
              while keeping T_reh ~ 10^7-10^11 GeV and Delta N_eff^GW << 0.17!

Outputs exact numerical (n_s, r, N_*, N_kin, H_end, Delta N_eff^GW) tables and saves
data/stage2_inflation_results.npz for publication Figure 1.
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

MPL_GEV = 2.43536e18
T0_GEV = 2.7255 * 8.617333e-14
K_PIVOT_GEV = 0.05 * 6.396e-39
G_STAR_REH = 106.75
G_STAR_S0 = 3.938
A_S_OBS = 2.10e-9


def V_tanh(phi, M4, alpha, gamma):
    s = np.sqrt(6.0 * alpha)
    th = np.tanh(phi / s)
    sech2 = 1.0 - th * th
    V = M4 * np.exp(-gamma * (1.0 + th))
    Vp = V * (-gamma * sech2 / s)
    return V, Vp


def V_alg(phi, M4, phi0, gamma, lam=0.8):
    """
    Algebraic-sigmoid (p=3 pole) quintessential potential (M_Pl = 1):
      V(phi) = M^4 * exp[ -gamma*(1 + phi/sqrt(phi^2 + phi0^2))
                          - (lam/2)*(phi + sqrt(phi^2 + phi0^2)) ]
    """
    r = np.sqrt(phi * phi + phi0 * phi0)
    sig = 1.0 + phi / r
    dsig = phi0 * phi0 / (r**3)
    tail = 0.5 * (phi + r)
    dtail = 0.5 * (1.0 + phi / r)
    expo = -gamma * sig - lam * tail
    V = M4 * np.exp(expo)
    Vp = V * (-gamma * dsig - lam * dtail)
    return V, Vp


def solve_inflation(pot_type, param, N_star_target, gamma=125.0, lam=0.8):
    """Exact numerical integration of inflationary ODEs (M_Pl = 1)."""
    if pot_type == "tanh":
        alpha = param
        s = np.sqrt(6.0 * alpha)
        phi_start = -0.5 * s * np.log((N_star_target + 30.0) * 4.0 * gamma / (3.0 * alpha))
        V_fn = lambda ph: V_tanh(ph, 1.0, alpha, gamma)
    elif pot_type == "alg":
        phi0 = param
        # Asymptotic N ~ phi^4 / (4 * gamma * phi0^2) (plus small correction from lam tail)
        phi_start = -((4.0 * gamma * phi0 * phi0 * (N_star_target + 35.0))**0.25) * 1.15
        V_fn = lambda ph: V_alg(ph, 1.0, phi0, gamma, lam=lam)
    else:
        raise ValueError(pot_type)

    def rhs(N, y):
        phi, phip = y
        V, Vp = V_fn(phi)
        epsH = 0.5 * phip * phip
        phipp = -(3.0 - epsH) * (phip + Vp / V)
        return [phip, phipp]

    def end_inf(N, y):
        return 0.5 * y[1]**2 - 1.0
    end_inf.terminal = True
    end_inf.direction = 1

    V0, Vp0 = V_fn(phi_start)
    phip_start = -Vp0 / V0

    sol = solve_ivp(rhs, (0.0, 400.0), [phi_start, phip_start], method='RK45',
                    events=end_inf, rtol=1e-10, atol=1e-12, dense_output=True)
    if len(sol.t_events[0]) == 0:
        raise RuntimeError(f"Inflation did not end for {pot_type} param={param}")

    N_end = sol.t_events[0][0]
    phi_end, _ = sol.y_events[0][0]
    N_eval = N_end - N_star_target
    if N_eval < 0.0:
        raise RuntimeError(f"N_end={N_end:.2f} < N_star={N_star_target:.2f}")

    phi_star, phip_star = sol.sol(N_eval)
    V_s, Vp_s = V_fn(phi_star)
    eps1 = 0.5 * phip_star**2
    phipp_star = -(3.0 - eps1) * (phip_star + Vp_s / V_s)
    eps2 = 2.0 * phipp_star / phip_star
    n_s = 1.0 - 2.0 * eps1 - eps2
    r = 16.0 * eps1

    H_star_u = np.sqrt(V_s / (3.0 * (1.0 - eps1 / 3.0)))
    M4 = A_S_OBS * 8.0 * np.pi**2 * eps1 / (H_star_u**2)
    H_star = np.sqrt(M4) * H_star_u

    V_end_u, _ = V_fn(phi_end)
    H_end = np.sqrt(0.5 * M4 * V_end_u)
    rho_end = 3.0 * H_end**2

    return dict(
        pot_type=pot_type, param=param, gamma=gamma, N_star=N_star_target,
        phi_star=phi_star, phi_end=phi_end, eps1=eps1, eps2=eps2,
        n_s=n_s, r=r, M_GeV=(M4**0.25)*MPL_GEV,
        H_star_GeV=H_star*MPL_GEV, H_end_GeV=H_end*MPL_GEV,
        H_end_Mpl=H_end, rho_end_Mpl4=rho_end
    )


def solve_reheating_consistent(pot_type, param, T_reh_GeV, gamma=125.0, lam=0.8):
    rho_reh_GeV4 = (np.pi**2 / 30.0) * G_STAR_REH * (T_reh_GeV**4)
    rho_reh_Mpl4 = rho_reh_GeV4 / (MPL_GEV**4)

    def resid(N_s):
        inf = solve_inflation(pot_type, param, N_s, gamma=gamma, lam=lam)
        N_calc = (np.log(inf['H_star_GeV'] / K_PIVOT_GEV)
                  + (1.0 / 6.0) * np.log(rho_reh_Mpl4 / inf['rho_end_Mpl4'])
                  + np.log(T0_GEV / T_reh_GeV)
                  + (1.0 / 3.0) * np.log(G_STAR_S0 / G_STAR_REH))
        return N_s - N_calc

    N_star = brentq(resid, 45.0, 82.0, xtol=1e-6)
    inf = solve_inflation(pot_type, param, N_star, gamma=gamma, lam=lam)
    ratio_rho = inf['rho_end_Mpl4'] / rho_reh_Mpl4
    N_kin = (1.0 / 6.0) * np.log(ratio_rho)

    # Figueroa & Tanin (2019) kination-enhanced primordial GW Delta N_eff:
    g_factor = (10.75 / G_STAR_REH)**(1.0 / 3.0)
    rho_gw_over_r = (1.0 / (3.0 * np.pi**3)) * g_factor * (inf['H_end_Mpl']**2) * (ratio_rho**(1.0 / 3.0))
    dNeff_GW = (8.0 / 7.0) * (11.0 / 4.0)**(4.0 / 3.0) * (1.0 + 0.2271 * 3.044) * rho_gw_over_r

    inf['T_reh_GeV'] = T_reh_GeV
    inf['N_kin'] = N_kin
    inf['dNeff_GW'] = dNeff_GW
    return inf


def main():
    print("=" * 88)
    print("MODEL II: ALGEBRAIC-SIGMOID (p=3 POLE) QUINTESSENTIAL INFLATION vs ACT DR6 + BK18 + GW")
    print("  ACT DR6 (P-ACT-LB): n_s = 0.974 +/- 0.003  |  BK18: r < 0.036  |  dN_eff^GW < 0.17")
    print("=" * 88)
    print(f"{'phi_0':>6s} {'log10(Treh)':>11s} {'N_*':>6s} {'N_kin':>6s} {'n_s':>8s} {'r':>9s} "
          f"{'M[GeV]':>10s} {'dNeff_GW':>10s} {'Status':>12s}")
    print("-" * 88)

    alg_rows = []
    for phi0 in [0.02, 0.05, 0.15, 0.40, 1.00]:
        for logT in [6.0, 7.0, 8.0, 9.0, 11.0, 13.0]:
            res = solve_reheating_consistent("alg", phi0, 10.0**logT, gamma=125.0, lam=0.8)
            ns_1s = abs(res['n_s'] - 0.974) <= 0.003
            ns_2s = abs(res['n_s'] - 0.974) <= 0.006
            gw_ok = res['dNeff_GW'] < 0.17
            r_ok = res['r'] < 0.036
            status = "1s+GW OK!" if (ns_1s and gw_ok and r_ok) else (
                     "2s+GW OK" if (ns_2s and gw_ok and r_ok) else (
                     "GW FAIL" if not gw_ok else ("r FAIL" if not r_ok else "ns OUT")))
            print(f"{phi0:6.2f} {logT:11.1f} {res['N_star']:6.2f} {res['N_kin']:6.2f} "
                  f"{res['n_s']:8.5f} {res['r']:9.5f} {res['M_GeV']:10.2e} "
                  f"{res['dNeff_GW']:10.4f} {status:>12s}")
            alg_rows.append((phi0, logT, res['N_star'], res['N_kin'], res['n_s'], res['r'], res['dNeff_GW']))

    # Also compute clean curves for plotting (Model I tanh vs Model II alg)
    logT_grid = np.linspace(5.5, 13.5, 25)
    tanh_curves = {}
    for alpha in [0.05, 0.5, 1.0]:
        pts = [solve_reheating_consistent("tanh", alpha, 10.0**lt) for lt in logT_grid]
        tanh_curves[f"alpha_{alpha}"] = np.array([[p['T_reh_GeV'], p['N_star'], p['n_s'], p['r'], p['dNeff_GW']] for p in pts])

    alg_curves = {}
    for phi0 in [0.02, 0.10, 0.40, 1.00]:
        pts = [solve_reheating_consistent("alg", phi0, 10.0**lt) for lt in logT_grid]
        alg_curves[f"phi0_{phi0}"] = np.array([[p['T_reh_GeV'], p['N_star'], p['n_s'], p['r'], p['dNeff_GW']] for p in pts])

    np.savez("data/stage2_inflation_results.npz",
             **{f"tanh_{k}": v for k, v in tanh_curves.items()},
             **{f"alg_{k}": v for k, v in alg_curves.items()})
    print("\nSaved inflation curves to data/stage2_inflation_results.npz")


if __name__ == "__main__":
    main()
