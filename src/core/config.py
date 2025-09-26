# config.py
"""Central configuration file for semantic scheduler simulation."""

from pathlib import Path
import numpy as np

# ─── File paths ────────────────────────────────────────────────────────────────
INPUT_CSV = Path("data/synthetic_vib_data.csv")  # Synthetic VIB data with full frame coverage
SCHED_CSV = Path("data/schedule.csv")
Q_TABLES_FILE = Path("data/q_tables.pkl")
TRANSITION_PROBS_FILE = Path("data/transition_probs.pkl")

# ─── Simulation parameters ─────────────────────────────────────────────────────
SEED = 42                # fixed RNG seed
SIM_LENGTH = 100        # slots to simulate (reduced for faster execution)
MAX_AOI = 10             # AoI cap Δ ≤ 10 (reduced from 20 for performance)
L_MAX = 6               # maximum symbols per transmission (reduced from 20)
B_MAX = 0.6                # channel budget Bmax = 0.6 symbols/slot (based on actual bit costs)
POWER_BUDGET = 1.0       # power budget P for latent vectors (Eq. 13)

# ─── NGM (dual‐descent) parameters ─────────────────────────────────────────────
LAM_INIT = 0.1       # initial Lagrange multiplier λ₀ (start small, let algorithm find optimal)
GAMMA_INIT = 0.05       # initial step size γ₀ in λ‐update (increased for more effective updates)
STEP_SIZE_FACTOR = 0.01   # factor for step size decay: γ_i = γ₀/(STEP_SIZE_FACTOR·i)
NUM_SEEDS = 1            # number of seeds to average over for stable estimates
TOL_FRAC = 0.05          # absolute gap tolerance |g(λ)–Bmax| < TOL_FRAC (tightened for better convergence)
MAX_ITER = 100          # maximum iterations for NGM optimization (increased for convergence)

# ─── RVI algorithm parameters ────────────────────────────────────────────────────
RVI_EPS = 1e-3           # convergence tolerance for RVI algorithm (relaxed)
RVI_MAX_ITER = 500       # maximum iterations for RVI algorithm (reduced)

# ─── Loss matrix for L‐mutual information ─────────────────────────────────────────
# Row i, col j is the loss L(i,j) for predicting state j when true state is i
# Corrected loss matrix with balanced penalties:
# States are ordered as {safe, cautious, dangerous}
LOSS_MATRIX = [
    [0.0, 1.0, 500.0],       # True state: Safe (S) → predict [S, C, D]
    [5.0, 0.0, 100.0],       # True state: Caution (C) → predict [S, C, D]  
    [5.0, 10.0, 0.0],        # True state: Danger (D) → predict [S, C, D]
]

# ─── Channel simulation parameters ────────────────────────────────────────────────
NOISE_VARIANCE = 0.001   # channel noise variance σ²