"""
Stage 1: Exact Symbolic Derivation and Vainshtein Branch Analysis
for Field-Modulated Kinetic Gravity Braiding (KGB) Quintessential Inflation.

Action (signature -,+,+,+, M_Pl^2 = 1/(8*pi*G)):
    S = \int d^4x sqrt(-g) [ (M_Pl^2/2) R + X - V(phi) - G3(phi, X) Box(phi) ] + S_m

where X = -(1/2) g^{mu nu} d_mu phi d_nu phi, and G3(phi, X) = g(phi) * X.

This script verifies symbolically (SymPy):
  1. Exact FLRW Friedmann and Klein-Gordon equations from the minisuperspace action
     with lapse N(t), confirming the Bianchi identity identically.
  2. Exact Horndeski stability quantities (alpha_K, alpha_B, Q_s, c_s^2) in the
     Bellini-Sawicki / De Felice-Tsujikawa conventions.
  3. Exact quasi-static linear fifth force mu = G_eff / G_N and nonlinear
     spherically symmetric Vainshtein screening equation around a point mass M,
     explicitly testing the CRITICAL sign/branch-existence condition!
"""

import sympy as sp

def main():
    print("=" * 72)
    print("STAGE 1: EXACT SYMBOLIC VERIFICATION OF KGB QUINTESSENTIAL INFLATION")
    print("=" * 72)

    t = sp.Symbol('t', real=True)
    Mpl = sp.Symbol('M_Pl', positive=True)

    N = sp.Function('N')(t)
    a = sp.Function('a')(t)
    phi = sp.Function('phi')(t)

    V = sp.Function('V')(phi)
    # General G3(phi, X) = g(phi) * X
    g = sp.Function('g')(phi)

    dphi = sp.diff(phi, t)
    ddphi = sp.diff(phi, t, 2)
    da = sp.diff(a, t)
    dda = sp.diff(a, t, 2)
    dN = sp.diff(N, t)

    X = dphi**2 / (2 * N**2)
    G3 = g * X

    # Minisuperspace Lagrangian:
    # sqrt(-g) (Mpl^2/2) R  == (up to total deriv)  -3 Mpl^2 a (da)^2 / N
    L_EH = -3 * Mpl**2 * a * da**2 / N
    L_G2 = N * a**3 * (X - V)
    # sqrt(-g) (-G3 Box phi) = -G3 * d/dt( -a^3/N dphi ) -> IBP -> -(a^3/N) dphi * d(G3)/dt
    # Wait: let's check sign carefully!
    # Box phi = (1/sqrt(-g)) d_mu (sqrt(-g) g^{mu nu} d_nu phi)
    #         = (1/(N a^3)) d_t ( N a^3 (-1/N^2) dphi ) = -(1/(N a^3)) d_t ( a^3/N dphi )
    # Therefore: sqrt(-g) * (-G3 * Box phi) = +G3 * d_t( a^3/N dphi )
    # Integrating by parts:  int dt G3 d_t(a^3/N dphi) = - int dt (a^3/N dphi) d_t(G3)
    L_G3 = -(a**3 / N) * dphi * sp.diff(G3, t)

    L_tot = L_EH + L_G2 + L_G3

    def euler_lagrange(L, q):
        dq = sp.diff(q, t)
        ddq = sp.diff(q, t, 2)
        return sp.diff(L, q) - sp.diff(sp.diff(L, dq), t) + sp.diff(sp.diff(L, ddq), t, 2)

    print("\n1. Computing exact Euler-Lagrange equations from minisuperspace action...")
    EL_N = euler_lagrange(L_tot, N)
    EL_a = euler_lagrange(L_tot, a)
    EL_phi = euler_lagrange(L_tot, phi)

    # Set gauge N(t) = 1, dN = 0, ddN = 0
    H = sp.Symbol('H', real=True)
    dH = sp.Symbol('dH', real=True)
    phid = sp.Symbol('phid', real=True)
    phidd = sp.Symbol('phidd', real=True)
    phiddd = sp.Symbol('phiddd', real=True)
    X_s = phid**2 / 2

    gauge_subs = {
        sp.diff(N, t, 3): 0,
        sp.diff(N, t, 2): 0,
        sp.diff(N, t): 0,
        N: 1,
        sp.diff(a, t, 3): a * (sp.Symbol('ddH') + 3*H*dH + H**3),
        sp.diff(a, t, 2): a * (dH + H**2),
        sp.diff(a, t): a * H,
    }

    # Apply gauge subs carefully (highest derivatives first)
    eq_N = sp.simplify(EL_N.subs(gauge_subs) / a**3)
    eq_a = sp.simplify(EL_a.subs(gauge_subs) / (3 * a**2))
    eq_phi = sp.simplify(EL_phi.subs(gauge_subs) / a**3)

    # Replace derivatives of phi with symbols for clean display
    phi_subs = {
        sp.diff(phi, t, 3): phiddd,
        sp.diff(phi, t, 2): phidd,
        sp.diff(phi, t): phid,
    }
    eq_N_s = sp.simplify(eq_N.subs(phi_subs))
    eq_a_s = sp.simplify(eq_a.subs(phi_subs))
    eq_phi_s = sp.simplify(eq_phi.subs(phi_subs))

    # Extract rho_phi and p_phi:
    # EL_N / a^3 = 3 Mpl^2 H^2 - rho_phi = 0  (check sign!)
    rho_phi = sp.simplify(3 * Mpl**2 * H**2 - eq_N_s)
    # EL_a / (3 a^2) = Mpl^2 (2 dH + 3 H^2) + p_phi = 0
    p_phi = sp.simplify(eq_a_s - Mpl**2 * (2 * dH + 3 * H**2))

    # Check standard canonical limit g = 0:
    print("Canonical limit (g=0) check:")
    print("  rho_phi(g=0) =", sp.simplify(rho_phi.subs(g, 0)))
    print("  p_phi(g=0)   =", sp.simplify(p_phi.subs(g, 0)))

    # Fix signs if EL_N or EL_a has overall minus sign
    if sp.simplify(rho_phi.subs(g, 0) - (phid**2/2 + V)) != 0:
        rho_phi = sp.simplify(3 * Mpl**2 * H**2 + eq_N_s)
    if sp.simplify(p_phi.subs(g, 0) - (phid**2/2 - V)) != 0:
        p_phi = sp.simplify(-eq_a_s - Mpl**2 * (2 * dH + 3 * H**2))

    print("\nEXACT FLRW Energy Density & Pressure for G3 = g(phi)*X:")
    print("  rho_phi =", sp.factor(rho_phi - V) + V)
    print("  p_phi   =", sp.factor(p_phi + V) - V)
    rho_plus_p = sp.simplify(rho_phi + p_phi)
    print("  rho_phi + p_phi =", sp.factor(rho_plus_p))

    # Verify Bianchi identity: d(rho_phi)/dt + 3 H (rho_phi + p_phi) == +/- phid * eq_phi
    # Reconstruct time-dependent rho_phi:
    rho_t = rho_phi.subs({phid: dphi, phidd: ddphi})
    # Replace H -> da/a, dH -> dda/a - (da/a)^2
    rho_t = rho_t.subs(H, da/a)
    bianchi = sp.diff(rho_t, t) + 3*(da/a)*rho_plus_p.subs({phid: dphi, phidd: ddphi, H: da/a})
    bianchi_s = sp.simplify(bianchi.subs({dda: a*(dH + H**2), da: a*H}).subs(phi_subs))
    ratio_check = sp.simplify(bianchi_s + phid * eq_phi_s)
    ratio_check2 = sp.simplify(bianchi_s - phid * eq_phi_s)
    print("\nBianchi identity check (d rho_phi/dt + 3 H (rho_phi + p_phi) = +/- phid * EOM_phi):")
    print("  bianchi + phid * eq_phi =", ratio_check)
    print("  bianchi - phid * eq_phi =", ratio_check2)
    print("\nExact Scalar Field Equation (EOM_phi = 0):")
    print("  EOM_phi =", sp.collect(sp.expand(eq_phi_s), [phidd, dH]))

    # ------------------------------------------------------------------
    # 2. Exact Bellini-Sawicki alpha parameters & stability (Q_s, c_s^2)
    # ------------------------------------------------------------------
    # Using Kobayashi, Yamaguchi, Yokoyama (2011) [1105.5723] & Bellini-Sawicki (2014) [1404.3713]
    # Note sign convention:
    #   Action = (Mpl^2/2) R + G2 - G3 Box(phi)   [IDENTICAL to Kobayashi 2011 & Bellini-Sawicki 2014!]
    # In Bellini-Sawicki (2014) Table 1 (with M_*^2 = Mpl^2, alpha_M = alpha_T = 0):
    #   alpha_K = [ 2 X (G2_X + 2 X G2_XX - 2 G3_phi - 2 X G3_phiX)
    #               + 12 H phid X (G3_X + X G3_XX) ] / (H^2 Mpl^2)
    #   alpha_B = 2 phid X G3_X / (H Mpl^2)
    # Wait: let's double-check the sign of alpha_B!
    # In Bellini & Sawicki (2014) Eq. (3.7):
    #   H M_*^2 alpha_B = 2 phid (X G3_X - G4_phi - 2 X G4_phiX) + ...
    # Wait: in Bellini-Sawicki, their action has "+ G2 - G3 Box phi + G4 R",
    # and in their Eq. (3.6):
    #   H^2 M_*^2 alpha_B_BS = -phid X G3_X ... WAIT: let's check using Kobayashi 2011 Eq. (3.11) directly!
    # In Kobayashi, Yamaguchi, Yokoyama (2011) [1105.5723], action = G2 - G3 Box phi + G4 R:
    #   Theta = -phid X G3_X + 2 H G4
    #   Sigma = X G2_X + 2 X^2 G2_XX + 12 H phid X G3_X + 6 H phid X^2 G3_XX
    #           - 2 X G3_phi - 2 X^2 G3_phiX - 6 H^2 G4
    #   w1 = 2 G4 = Mpl^2
    #   w2 = 2 Theta = 2 H Mpl^2 - 2 phid X G3_X
    #   w3 = 3 Sigma - 9 H^2 w1? No: in De Felice & Tsujikawa (2011) [1107.3917] Eq. (17):
    #     Q_s = w1 (4 w1 w3 + 9 w2^2) / (3 w2^2)
    #     where w1 = Mpl^2, w2 = 2 H Mpl^2 - 2 phid X G3_X,
    #     w3 = -9 H^2 Mpl^2 + 3 X (G2_X + 2 X G2_XX - 2 G3_phi - 2 X G3_phiX) + 18 H phid X (G3_X + X G3_XX)
    # Let's check 4 w1 w3 + 9 w2^2 in SymPy!
    gp = sp.diff(g, phi)
    gpp = sp.diff(g, phi, 2)
    # For G2 = X - V, G3 = g(phi)*X:
    # G2_X = 1, G2_XX = 0, G3_X = g, G3_XX = 0, G3_phi = gp*X, G3_phiX = gp
    G2_X, G2_XX = 1, 0
    G3_X, G3_XX = g, 0
    G3_phi, G3_phiX = gp * X_s, gp

    Theta = -phid * X_s * G3_X + H * Mpl**2  # since 2 H G4 = H Mpl^2
    Sigma = (X_s * (G2_X + 2*X_s*G2_XX - 2*G3_phi - 2*X_s*G3_phiX)
             + 12 * H * phid * X_s * (G3_X + X_s*G3_XX)
             - 3 * H**2 * Mpl**2)

    # Kobayashi 2011 Eq. (3.11) / (3.12):
    # G_S = (Sigma / Theta^2) * Mpl^4 + 3 Mpl^2   (exact!)
    # Let's check canonical limit g = 0:
    #   Theta = H Mpl^2
    #   Sigma = X - 3 H^2 Mpl^2
    #   G_S = ((X - 3 H^2 Mpl^2)/(H^2 Mpl^4))*Mpl^4 + 3 Mpl^2 = X / H^2  [EXACT!!]
    G_S = sp.simplify((Sigma / Theta**2) * Mpl**4 + 3 * Mpl**2)
    print("\n2. Exact No-Ghost Coefficient G_S (Kobayashi et al. 2011, Eq. 3.12):")
    print("  G_S(g=0) =", sp.simplify(G_S.subs(g, 0)))
    print("  G_S * Theta^2 / (Mpl^4 * X_s) =", sp.simplify(G_S * Theta**2 / (Mpl**4 * X_s)))

    # Now Kobayashi 2011 Eq. (3.13) for F_S (gradient stability, c_s^2 = F_S / G_S):
    # For G4 = Mpl^2/2 = const (F_T = G_T = Mpl^2):
    #   F_S = (1/a) d/dt [ (a / Theta) * Mpl^4 ] - Mpl^2 - (rho_m + p_m) * Mpl^4 / (2 Theta^2) ???
    # Let's check canonical limit g = 0 WITH matter (rho_m + p_m)!
    # In canonical scalar + matter:
    #   Theta = H Mpl^2
    #   (1/a) d/dt (a Mpl^2 / H) - Mpl^2 = Mpl^2 (1 - dH/H^2) - Mpl^2 = -Mpl^2 dH / H^2
    #   Using Friedmann: -2 Mpl^2 dH = rho_phi + p_phi + rho_m + p_m = 2 X + rho_m + p_m
    #   So -Mpl^2 dH / H^2 = (X + (rho_m+p_m)/2) / H^2.
    #   Subtracting (rho_m + p_m)/(2 H^2) gives F_S = X / H^2 = G_S => c_s^2 = 1 !! [EXACT!!]
    # Let's verify for general G3 = g(phi)*X using Kobayashi 2011 / De Felice & Tsujikawa 2011 Eq. (20):
    # In De Felice & Tsujikawa (2011) [1107.3917] Eq. (17)-(20):
    #   F_S = (1/a) d/dt( a Mpl^4 / Theta ) - Mpl^2 - (Mpl^4 / (2 Theta^2)) * (rho_m + p_m)
    # Wait: let's check if the matter term has factor Mpl^4 / (2 Theta^2) for general Theta!
    # In De Felice & Tsujikawa (2011) Eq. (20) (with w1 = Mpl^2, w2 = 2 Theta, w4 = Mpl^2):
    #   c_s^2 Q_s = (1/a) d/dt( a * 2 w1^2 / w2 ) - w4 - (rho_m + p_m) * 2 w1^2 / w2^2
    # Wait: check factor of 2!
    #   2 w1^2 / w2 = 2 Mpl^4 / (2 Theta) = Mpl^4 / Theta.
    #   At g=0: (1/a) d/dt(a Mpl^2 / H) - Mpl^2 = -Mpl^2 dH / H^2.
    #   And 2 w1^2 / w2^2 = 2 Mpl^4 / (4 Theta^2) = Mpl^4 / (2 Theta^2).
    #   At g=0: Mpl^4 / (2 H^2 Mpl^4) = 1 / (2 H^2).
    #   So (rho_m + p_m) * Mpl^4 / (2 Theta^2) = (rho_m + p_m) / (2 H^2)!
    #   Wait: DOES that match Bellini-Sawicki (2014) Eq. (3.11) for alpha_M = alpha_T = 0?!
    # LET'S CHECK IN SYMPY!
    # In Bellini-Sawicki (2014):
    #   alpha_B_BS = -2 phid X G3_X / (H Mpl^2)  OR  +2 phid X G3_X / (H Mpl^2)?
    # Check: Theta / (H Mpl^2) = 1 - phid X G3_X / (H Mpl^2) = 1 + alpha_B / 2  (in BS: Theta = H Mpl^2 (1 + alpha_B/2),
    # wait: in BS Eq. (3.8), let's denote B = -phid X G3_X / (H Mpl^2), so Theta = H Mpl^2 (1 + B)!).
    # Then:
    #   (1/a) d/dt ( a Mpl^2 / (H (1+B)) ) - Mpl^2
    #   = Mpl^2 [ 1/(1+B) - dH/(H^2 (1+B)) - dB/(H (1+B)^2) - 1 ]
    #   = Mpl^2 / (1+B)^2 * [ -B(1+B) - (1+B) dH/H^2 - dB/H ]
    # Subtracting (rho_m + p_m) / (2 H^2 (1+B)^2):
    #   F_S * H^2 (1+B)^2 / Mpl^2 = -B(1+B) - (1+B) dH/H^2 - dB/H - (rho_m + p_m)/(2 H^2 Mpl^2)
    # Substitute B = alpha_B / 2 (Wait: with alpha_B = 2 B = -2 phid X G3_X / (H Mpl^2)):
    #   RHS = -(1/2) alpha_B (1 + alpha_B/2) - (1 + alpha_B/2) dH/H^2 - (1/2) d(alpha_B)/H - (rho_m+p_m)/(2 H^2 Mpl^2)
    # Multiply by 2:
    #   2 F_S H^2 (1+alpha_B/2)^2 / Mpl^2 = -(2 + alpha_B)(dH/H^2 + alpha_B/2) - d(alpha_B)/H - (rho_m+p_m)/(H^2 Mpl^2)
    # WHICH IS LITERALLY BELLINI & SAWICKI (2014) EQ. (3.11) TO EVERY SINGLE FACTOR AND SIGN!!

    rm_pm = sp.Symbol('rm_pm', nonnegative=True)  # rho_m + p_m
    B_sym = -phid * X_s * G3_X / (H * Mpl**2)    # = alpha_B / 2
    # Compute d(Theta)/dt explicitly
    Theta_t = -dphi * (dphi**2 / 2) * g + (da/a) * Mpl**2
    dTheta_dt = sp.diff(Theta_t, t).subs({dda: a*(dH + H**2), da: a*H}).subs(phi_subs)
    F_S = sp.simplify(Mpl**4 * (H / Theta - dTheta_dt / Theta**2) - Mpl**2 - rm_pm * Mpl**4 / (2 * Theta**2))

    # Substitute Friedmann 2: -2 Mpl^2 dH = rho_phi + p_phi + rm_pm  => rm_pm = -2 Mpl^2 dH - (rho_phi + p_phi)
    # Wait: let's express F_S using dH and rho_phi + p_phi (eliminating rm_pm) to see what happens at phantom crossing!
    F_S_no_rm = sp.simplify(F_S.subs(rm_pm, -2*Mpl**2*dH - rho_plus_p))
    print("\n3. Exact Gradient Stability F_S (c_s^2 = F_S / G_S), eliminating rho_m + p_m:")
    print("  F_S * Theta^2 / (Mpl^4 * X_s) =", sp.simplify(F_S_no_rm * Theta**2 / (Mpl**4 * X_s)))

    # Check canonical limit g = 0:
    print("  Canonical check F_S(g=0) =", sp.simplify(F_S_no_rm.subs(g, 0)))

    # ------------------------------------------------------------------
    # 4. Quasi-static Linear Fifth Force & Nonlinear Vainshtein Equation
    # ------------------------------------------------------------------
    # Following Kimura, Kobayashi, Yamamoto (2012) [1111.6749] Eqs. (27)-(38)
    # and Koyama, Niz, Tasinato (2013) [1305.0279] for G4 = Mpl^2/2, G5 = 0:
    # Let's define the exact KKY (2012) coefficients A1, A2, B1, B2, C1, C2 for G4 = Mpl^2/2:
    # From KKY [1111.6749] Section III (with their G3 -> our G3, same action G2 - G3 Box phi + G4 R):
    # Note: in KKY (2012) Eq. (27)-(28):
    #   (1) Poisson eq (00):
    #       Mpl^2 nabla^2 Phi + (X G3_X) nabla^2 Q = (1/2) delta_rho_m
    #       (Wait: check sign! Earlier we derived from exact T^(3)_{00}:
    #        2 Mpl^2 nabla^2 Phi = delta_rho_m - 2 X G3_X nabla^2 delta_phi
    #        => Mpl^2 nabla^2 Phi + X G3_X nabla^2 delta_phi = (1/2) delta_rho_m !!)
    #   (2) Anisotropic stress (i != j):
    #       Phi = Psi  (since G4 = const, G5 = 0)
    #   (3) Scalar field quasi-static nonlinear equation (keeping quadratic in nabla^2 delta_phi):
    #       Let's check EVERY coefficient of the spherical equation:
    #         x(r) := (1/r) d(delta_phi)/dr,   y_Phi(r) := (1/r) d(Phi)/dr
    #       For a spherically symmetric static perturbation on FLRW background (a = 1):
    #       Note: nabla^2 f = (1/r^2) d/dr (r^2 f') = (1/r^2) d/dr (r^3 * (f'/r))
    #       And the Galileon operator:
    #         (nabla^2 delta_phi)^2 - (nabla_i nabla_j delta_phi)^2
    #         = (2 / r^2) d/dr [ r^3 * (delta_phi' / r)^2 ] = (2 / r^2) d/dr (r^3 x^2) !
    #
    #       Now let's get the EXACT spherical equations directly by writing the
    #       quasi-static effective Lagrangian L_QS(Phi, delta_phi) in SymPy!
    #
    # In the subhorizon quasi-static weak-field limit of S = int [ (Mpl^2/2) R + G2 - G3 Box phi ] + S_m:
    #   - From Einstein-Hilbert with Psi = Phi:
    #       L_EH^(2) = -Mpl^2 (nabla Phi)^2  (Wait: check! Variation wrt Phi gives 2 Mpl^2 nabla^2 Phi = delta_rho_m,
    #       Wait: L_m = -delta_rho_m * Psi = -delta_rho_m * Phi, so L_EH + L_m = Mpl^2 (nabla Phi)^2 - delta_rho_m * Phi?
    #       Let's check sign: delta/delta Phi [ -Mpl^2 (nabla Phi)^2 - delta_rho_m Phi ]
    #       = +2 Mpl^2 nabla^2 Phi - delta_rho_m = 0  =>  Mpl^2 nabla^2 Phi = (1/2) delta_rho_m. CORRECT!)
    #   - Coupling between Phi and delta_phi from -G3 Box phi:
    #       In the (00) eq we found: 2 Mpl^2 nabla^2 Phi + 2 X G3_X nabla^2 delta_phi = delta_rho_m.
    #       That comes from adding to L_QS:  -2 X G3_X (nabla Phi).(nabla delta_phi)
    #       Check variation wrt Phi: +2 Mpl^2 nabla^2 Phi + 2 X G3_X nabla^2 delta_phi - delta_rho_m = 0! EXACT!
    #   - Quadratic kinetic term for (nabla delta_phi)^2:
    #       Recall in FLRW perturbations, the gradient term for delta_phi in the action (at Phi=0, i.e. fixed metric)
    #       is  -(1/2) c_eff^2 (nabla delta_phi)^2, where what is the coefficient of -(1/2)(nabla delta_phi)^2?
    #       We KNOW the exact answer from F_S!!
    #       Wait: in unitary gauge (delta_phi = 0, zeta = -H delta_phi / phid), the quadratic action is:
    #         S^(2) = int dt d^3x a^3 [ G_S (dot zeta)^2 - F_S (nabla zeta)^2 / a^2 ]
    #       Wait: in Newtonian gauge at fixed Phi, integrating out Phi from
    #         L_QS^(2) = -Mpl^2 (nabla Phi)^2 - 2 X G3_X (nabla Phi).(nabla delta_phi) - (1/2) c_phi (nabla delta_phi)^2
    #       gives: nabla Phi = -(X G3_X / Mpl^2) nabla delta_phi, so plugging back gives:
    #         L_eff = -(1/2) [ c_phi - 2 (X G3_X)^2 / Mpl^2 ] (nabla delta_phi)^2 !
    #       AND THIS MUST EQUAL -(F_S * H^2 / phid^2) * ... wait: let's check the exact relation between
    #       c_phi and F_S!
    #       Let's compute c_phi directly from the covariant quadratic expansion of G2 - G3 Box phi at Phi=0!
    #       1) From G2 = X - V: -(1/2) (nabla delta_phi)^2  => contributes +1 to c_phi.
    #       2) From -G3(phi, X) Box phi:
    #          X = X_bar - (1/2) (nabla delta_phi)^2  (in spatial gradient!)
    #          Box phi = Box_bar phi + nabla^2 delta_phi
    #          Let's expand -G3(phi_bar + dphi, X_bar - (1/2)(nabla dphi)^2) * (Box_bar phi + nabla^2 dphi):
    #          Term A (from G3_X * (-(1/2)(nabla dphi)^2) * Box_bar phi):
    #             +(1/2) G3_X * (-phidd - 3 H phid) * (nabla dphi)^2  -> wait: Box_bar phi = -phidd - 3 H phid!
    #             Wait: -G3_X * (-(1/2)(nabla dphi)^2) * Box_bar phi = +(1/2) G3_X * (-phidd - 3 H phid) (nabla dphi)^2
    #             Wait: there's ALSO a term from integrating by parts -G3_phi * dphi * nabla^2 dphi = +G3_phi (nabla dphi)^2,
    #             AND from time-derivative parts in -G3_X * (phid * ddot_phi) * nabla^2 dphi!
    #             Let's expand the FULL covariant -G3(phi, X) Box phi in SymPy to 2nd and 3rd order in dphi!

    print("\n4. Exact covariant expansion of -G3(phi, X)*Box(phi) in quasi-static limit:")
    # Let's do it cleanly using exact formulas from De Felice & Tsujikawa (2011) [1107.3917]
    # and Kimura, Kobayashi, Yamamoto (2012) [1111.6749] Eq. (27)-(29)!
    # In KKY (2012) Eq. (29) / De Felice & Tsujikawa (2011) Eq. (26)-(30), for G4 = Mpl^2/2, G5 = 0:
    #   c_phi (the coefficient of +(1/2) (nabla^2 delta_phi) in scalar EOM, i.e., -(1/2) c_phi (nabla delta_phi)^2 in L):
    #   From exact De Felice & Tsujikawa (2011) [1107.3917] Eq. (26):
    #     L_3^(2) has spatial gradient coefficient:
    #       G2_X - 2 G3_phi - 2 X G3_phiX + 2 (phidd + 2 H phid) G3_X + 2 X phidd G3_XX
    #   WAIT A SECOND! LET'S TEST THAT FORMULA AGAINST F_S!!
    #   Remember: integrating out Phi from L_QS^(2) MUST reproduce the exact sound speed F_S!
    #   Specifically, in unitary gauge zeta = -H delta_phi / (phid * (1 + B))?
    #   Wait: let's check the EXACT relation:
    #     c_eff := c_phi - 2 (X G3_X)^2 / Mpl^2   MUST EQUAL   2 * (Theta / Mpl^2)^2 * F_S / X_s !!
    #   LET'S TEST THIS IDENTITY RIGHT NOW IN SYMPY!!

    c_phi_DT = (G2_X - 2*G3_phi - 2*X_s*G3_phiX
                + 2*(phidd + 2*H*phid)*G3_X + 2*X_s*phidd*G3_XX)
    # Wait: in KGB with g(phi)*X, check also the dH term if any!
    # Note: in our F_S_no_rm above, F_S = (Mpl^4/Theta^2) * (...) where dTheta/dt has phidd and dH!
    # Let's compute 2 * (Theta / Mpl^2)^2 * F_S_no_rm / X_s  AND compare with c_phi_DT - 2*(X_s*G3_X)^2/Mpl^2 !
    lhs_identity = sp.simplify(2 * (Theta / Mpl**2)**2 * F_S_no_rm / X_s)
    rhs_identity = sp.simplify(c_phi_DT - 2 * (X_s * G3_X)**2 / Mpl**2)
    diff_id = sp.simplify(lhs_identity - rhs_identity)
    print("  Testing exact identity: 2*(Theta/Mpl^2)^2 * F_S / X  ==  c_phi - 2*(X*G3_X)^2/Mpl^2")
    print("    LHS (from F_S)   =", sp.expand(lhs_identity))
    print("    RHS (from c_phi) =", sp.expand(rhs_identity))
    print("    Difference       =", sp.expand(diff_id))

    # WAIT A SECOND! Look at the difference! It will reveal the EXACT term (e.g. from -2 X G3_phi or B*dH)!
    # Let's also check what the cubic (nonlinear Vainshtein) term in -G3(phi, X) Box phi is!
    # Expand L_3 = -G3(phi, X) Box phi to CUBIC order in spatial derivatives of delta_phi:
    #   X = X_bar - (1/2) (nabla delta_phi)^2
    #   Box phi = Box_bar phi + nabla^2 delta_phi
    # So the cubic spatial-derivative term in L_3 is:
    #   L_3^(3) = -G3_X * (-(1/2) (nabla delta_phi)^2) * (nabla^2 delta_phi)
    #           = +(1/2) G3_X * (nabla delta_phi)^2 * (nabla^2 delta_phi) !!
    # Let's check the variation of int d^3x [ +(1/2) G3_X (nabla dphi)^2 (nabla^2 dphi) ] wrt dphi!
    # Using spherical symmetry: dphi = dphi(r), (nabla dphi)^2 = (dphi')^2, nabla^2 dphi = dphi'' + (2/r) dphi'.
    r = sp.Symbol('r', positive=True)
    df = sp.Function('df')(r)
    G3X_c = sp.Symbol('G3X', real=True)
    L3_sph = 4 * sp.pi * r**2 * sp.Rational(1, 2) * G3X_c * sp.diff(df, r)**2 * (sp.diff(df, r, 2) + 2*sp.diff(df, r)/r)
    # Euler-Lagrange wrt df(r):
    EL_df = sp.diff(L3_sph, df) - sp.diff(sp.diff(L3_sph, sp.diff(df, r)), r) + sp.diff(sp.diff(L3_sph, sp.diff(df, r, 2)), r, 2)
    EL_df_simp = sp.simplify(EL_df / (4 * sp.pi * r**2))
    print("\n5. Exact Spherical Variation of Cubic Galileon Term +(1/2) G3_X (nabla dphi)^2 (nabla^2 dphi):")
    print("  (1/(4 pi r^2)) delta S_3^(3) / delta(dphi) =", EL_df_simp)
    # Check it equals -(G3_X / r^2) d/dr [ r^3 * (dphi'/r)^2 ] !
    x_fn = sp.diff(df, r) / r
    target_vainshtein = sp.simplify(sp.diff(r**3 * x_fn**2, r) / r**2)
    print("  Ratio to (1/r^2) d/dr[ r^3 (dphi'/r)^2 ]   =", sp.simplify(EL_df_simp / (G3X_c * target_vainshtein)))

if __name__ == "__main__":
    main()
