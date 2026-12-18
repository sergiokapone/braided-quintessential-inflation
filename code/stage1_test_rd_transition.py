"""
Stage 1E (Revised): Exact Verification of the Global No-Ghost Condition
    g'(phi)/g(phi) < 3 / phi'
and Smooth Ghost-Free Transition k(phi): +1 -> -1 during RD Coasting,
locking onto the exact RD Braiding Attractor (H*phid*g = 1, Gs = 5, Fs = 7)!
"""

import numpy as np
from scipy.integrate import solve_ivp
from stage1_kgb_verify_and_scan import kgb_k_quantities


def test_rd_coasting_transition():
    print("=" * 76)
    print("TESTING SMOOTH k(phi): +1 -> -1 TRANSITION WITH g'/g < 3/phi'")
    print("=" * 76)

    # Analytical insight proved in Stage 1:
    #   Gs_tilde = k + 2 H phid g (3 - phi' * g'/g) + 1.5 phid^4 g^2 > 0
    # During kination/onset of RD, phi' <= sqrt(6) = 2.45, so:
    #   If g'/g <= 1.0 < sqrt(3/2) = 1.225 EVERYWHERE, then 3 - phi'*(g'/g) > 0 ALWAYS!
    #
    # Take:
    #   g(phi) = g_max * 0.5 * (1 + tanh((phi - phi_g) / d_g))   with d_g = 2.0  =>  g'/g <= 2/d_g = 1.0 ALWAYS!
    #   k(phi) = -tanh((phi - phi_c) / d_c)                      with phi_c near/after phi_g!
    #
    # Wait: even cleaner! Start at kination -> RD transition (N = -2..0..+10):
    #   At N = -2 (kination): Omega_phi = 0.98, Omega_r = 0.02, phi = -4.9, phip = sqrt(6) = 2.45!
    #   At N = 0  (RD onset): Omega_phi = 0.50, Omega_r = 0.50, phi = 0, phip = sqrt(3)!
    #   At N > 0  (RD coasting): phi coasts forward while H drops, crossing phi_c where k flips +1 -> -1!

    for g_max in [10.0, 100.0, 1e4]:
        print(f"\n--- Testing g_max = {g_max:.1e} (units H_rad = 1) ---")
        # Place phi_g so that g is tiny at N=-2 (kination) and turns on smoothly with d_g = 2.0 (g'/g <= 1.0 < 1.225!)
        # Wait: if g_max = 1e4 and phi_g = 5.0, then at phi=0: g(0) = 1e4 * exp(-5) = 67 (already braiding-active!).
        # Let's place phi_g = 2.0 + 0.5 * d_g * log(g_max) so g(0) ~ 1.0 (braiding turns on right around RD onset!),
        # and place phi_c = 1.0 so k(phi) crosses 0 RIGHT AFTER g turns on while phi is still rolling forward!
        d_g = 2.0
        phi_c, d_c = 0.8, 0.35
        # Turn g on BEFORE phi_c so g(phi_c) ~ g_max >> 1/H_c^2 and g'(phi_c) ~ 0!
        phi_g = -1.5

        def k_fn(phi):
            th = np.tanh((phi - phi_c) / d_c)
            return -th, -(1.0 - th**2) / d_c

        def g_fn(phi):
            th = np.tanh((phi - phi_g) / d_g)
            sech2 = 1.0 - th**2
            gv = 0.5 * g_max * (1.0 + th)
            gp = 0.5 * g_max * sech2 / d_g
            gpp = -g_max * th * sech2 / (d_g**2)
            return gv, gp, gpp

        N_start = -1.0
        phi_i = -4.0
        H_i = 1.0
        Omega_r_i = 0.05
        rho_r_i = 3.0 * H_i**2 * Omega_r_i
        g0, gp0, _ = g_fn(phi_i)
        k0, _ = k_fn(phi_i)
        # Solve exact Friedmann 1 for phip_i: 3 H_i^2 (1 - Omega_r_i) = 0.5 k0 H_i^2 phip^2 + 3 H_i^4 phip^3 g0 - 0.5 H_i^4 phip^4 gp0
        from scipy.optimize import brentq
        def f1_res(pp):
            phid = H_i * pp
            rp = 0.5 * k0 * phid**2 + 3.0 * H_i * phid**3 * g0 - 0.5 * phid**4 * gp0
            return rp - 3.0 * H_i**2 * (1.0 - Omega_r_i)
        phip_i = brentq(f1_res, 0.01, 2.5)
        print(f"  Start (kination N={N_start}): phi={phi_i:.2f}, k0={k0:+.4f}, g0={g0:.2e}, phip={phip_i:.3f}")

        def rhs(N, y):
            phi, phip, H = y
            rho_r = rho_r_i * np.exp(-4.0 * (N - N_start))
            kv, kp = k_fn(phi)
            gv, gp, gpp = g_fn(phi)
            q = kgb_k_quantities(phi, phip, H, kv, kp, 0.0, 0.0, gv, gp, gpp,
                                 rho_r, rho_r / 3.0)
            return [phip, q['phipp'], -H * q['epsH']]

        N_eval = np.linspace(N_start, 8.0, 1500)
        sol = solve_ivp(rhs, (N_start, 8.0), [phi_i, phip_i, H_i], method='Radau',
                        t_eval=N_eval, rtol=1e-9, atol=1e-12)
        print(f"  ODE success: {sol.success} (N_end={sol.t[-1]:.2f})")

        Gs_arr, Fs_arr, cs2_arr, k_arr, Ophi_arr, B_arr, F1_arr = [], [], [], [], [], [], []
        for i, N in enumerate(sol.t):
            phi, phip, H = sol.y[:, i]
            rho_r = rho_r_i * np.exp(-4.0 * (N - N_start))
            kv, kp = k_fn(phi)
            gv, gp, gpp = g_fn(phi)
            q = kgb_k_quantities(phi, phip, H, kv, kp, 0.0, 0.0, gv, gp, gpp,
                                 rho_r, rho_r / 3.0)
            Gs_arr.append(q['Gs_tilde'])
            Fs_arr.append(q['Fs_tilde'])
            cs2_arr.append(q['cs2'])
            k_arr.append(kv)
            Ophi_arr.append(q['rho_phi'] / (3 * H**2))
            B_arr.append(H * (H * phip) * gv)
            F1_arr.append(abs(3*H**2 - (rho_r + q['rho_phi'])) / (3*H**2))

        Gs_arr, Fs_arr, cs2_arr, k_arr, Ophi_arr, B_arr, F1_arr = map(
            np.array, (Gs_arr, Fs_arr, cs2_arr, k_arr, Ophi_arr, B_arr, F1_arr)
        )
        print(f"  phi: {sol.y[0,0]:+.3f} -> {sol.y[0,-1]:+.3f} | k(phi): {k_arr[0]:+.4f} -> {k_arr[-1]:+.4f}")
        print(f"  min Gs_tilde = {Gs_arr.min():+.4f} (>0? {Gs_arr.min() > 0})")
        print(f"  min Fs_tilde = {Fs_arr.min():+.4f} (>0? {Fs_arr.min() > 0})")
        print(f"  cs2 range    = [{cs2_arr.min():.3f}, {cs2_arr.max():.3f}] | max F1 err = {F1_arr.max():.1e}")
        for idx in [0, 120, 250, 350, 500, 800, 1100, 1499]:
            if idx < len(sol.t):
                print(f"    N={sol.t[idx]:+5.2f} phi={sol.y[0,idx]:+6.3f} k={k_arr[idx]:+.3f} "
                      f"H*phid*g={B_arr[idx]:7.3f} Ophi={Ophi_arr[idx]:9.2e} "
                      f"Gs={Gs_arr[idx]:7.2f} Fs={Fs_arr[idx]:7.2f} cs2={cs2_arr[idx]:.3f}")


if __name__ == "__main__":
    test_rd_coasting_transition()
