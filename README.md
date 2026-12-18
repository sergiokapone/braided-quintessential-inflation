# Braided Quintessential Inflation

Reproducible symbolic derivations, early-universe inflationary & gravitational-wave solver, late-time DESI DR2 + Pantheon+ / DES-Dovekie MCMC pipeline, and LaTeX source for the paper:

> **Braided Quintessential Inflation: Reconciling ACT DR6, DESI DR2 Phantom Crossing, and Solar System Vainshtein Screening**
>
> *Sergii Ponomarenko* (Igor Sikorsky Kyiv Polytechnic Institute, Kyiv, Ukraine; `s.ponomarenko@kpi.ua`) — `astro-ph.CO`

## Repository Structure

```text
├── code/
│   ├── stage1_symbolic_and_screening.py  # SymPy derivation of FLRW EOM, Bianchi identity, & Vainshtein screening
│   ├── stage1_kgb_verify_and_scan.py     # Exact k(phi)X - V(phi) - g(phi)X Box(phi) symbolic check & scan
│   ├── stage1_unified_check.py           # Late-time DESI DR2 phantom-crossing sweet-spot scan
│   ├── stage2_early_universe.py          # Exact inflation + kination + Delta N_eff^GW (Model I vs Model II)
│   ├── stage3_likelihoods_check.py       # Planck 2018 CMB + DESI DR2 BAO + Pantheon+ + DES-Dovekie likelihoods
│   ├── stage3_mcmc_fit.py                # RK4 KGB solver + Goodman-Weare ensemble MCMC (LCDM, w0waCDM, KGB)
│   └── stage4_make_figures.py            # Generates all 5 publication PDF/PNG figures
├── data/                                 # Official DESI DR2 / SNe data (downloaded automatically) & MCMC summaries
├── figures/                              # Publication-ready PDF figures
├── paper/
│   ├── main.tex                          # REVTeX 4.2 (PRD/arXiv) manuscript
│   └── references.bib                    # Verified BibTeX bibliography
└── requirements.txt
```

## Quick Start

```bash
pip install -r requirements.txt

# 1. Symbolic verification (SymPy)
python code/stage1_kgb_verify_and_scan.py

# 2. Early-universe inflation + kination GW analysis (Table I & Fig. 1 data)
python code/stage2_early_universe.py

# 3. Full MCMC background fit (Tables II-III & MCMC chains)
python code/stage3_mcmc_fit.py

# 4. Generate all publication figures
python code/stage4_make_figures.py
```

## Data Sources

- **DESI DR2 BAO:** `CobayaSampler/bao_data` (`desi_bao_dr2`, arXiv:2503.14738)
- **Pantheon+ SNe Ia:** `PantheonPlusSH0ES/DataRelease` (arXiv:2202.04077)
- **DES-SN5YR Dovekie:** `des-science/DES-SN5YR` (arXiv:2511.07517)
- **Planck 2018 CMB compressed priors:** Chen, Huang & Wang (arXiv:1808.05724)
