"""
estimate_duration_model.py
==========================
Estimates the discrete-time duration model.
BFGS is retained only as an independent cross-check.

USAGE:
  python3 estimate_duration_model.py                       # cohort_2010 (default)
  python3 estimate_duration_model.py --input cohort_2005
  python3 estimate_duration_model.py --input multi_cohort

CONVERGENCE FIX (2026-06)
-------------------------
Newton-Raphson previously stalled because FuncGradHess returned an
AVERAGED gradient (divided by N) but a SUMMED Hessian (not divided by N).
The Newton step H^{-1} g was therefore a factor of 1/N too small, so with
N = 30,046 every step moved ~1/30000 of a true Newton step and the
gradient norm never fell. BFGS was unaffected because it builds its own
inverse-Hessian approximation and never uses FuncGradHess's Hessian -- which
is exactly why BFGS converged and NR did not.

The fix makes the gradient and Hessian use the same (averaged) scale, and
replaces the incorrect cost (which used 1 - h) with the correct mean
cross-entropy log(1+exp(z)) - y*z, computed with logaddexp/expit for
numerical stability. The observed-information matrix used for standard
errors is the SUM-form Hessian = N * (averaged Hessian); SECTION 5 rescales
accordingly, so reported standard errors are identical to before.

OUTPUT:
  Data/Processed/duration_model_results_{INPUT}.csv
  Data/Processed/duration_model_summary_{INPUT}.txt
"""

import argparse
import numpy as np
import pandas as pd
import time
import math
from pathlib import Path
from scipy import stats as scipy_stats, optimize
from scipy.special import expit

# -- Argument parsing ---------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--input", type=str, default="cohort_2010",
                    help="Input file stem, e.g. cohort_2010, cohort_2005, "
                         "multi_cohort. Loads "
                         "Data/Processed/{input}_person_year.csv")
args = parser.parse_args()

PROCESSED_DIR = Path("Data/Processed")
INPUT_STEM    = args.input
INPUT_FILE    = PROCESSED_DIR / f"{INPUT_STEM}_person_year.csv"

print("=" * 60)
print(f"Discrete-Time Duration Model")
print(f"Input: {INPUT_FILE}")
print(f"Paarsch Listings 8.3-8.4")
print("=" * 60)

# =============================================================================
# SECTION 1: Load design matrix
# =============================================================================

print(f"\n[1] Loading {INPUT_FILE}...")
py = pd.read_csv(INPUT_FILE, low_memory=False)
print(f"    Loaded: {len(py)} rows, {len(py.columns)} cols")

# Clean boolean strings left by pd.concat fill ('False'/'True' as strings)
for col in py.select_dtypes(include='object').columns:
    try:
        py[col] = py[col].replace({'False': 0, 'True': 1, 'false': 0,
                                    'true': 1, '': 0}).fillna(0)
        py[col] = pd.to_numeric(py[col], errors='coerce').fillna(0)
    except Exception:
        pass

u_cols    = [f"u{j:02d}" for j in range(1, 16)]
pos_cols  = sorted([c for c in py.columns if c.startswith("pos_")
                    and c not in ["pos_group", "pos_OL"]])
conf_cols = sorted([c for c in py.columns if c.startswith("conf_")
                    and c not in ["conf_group", "conf_Other_G5"]])

# v_n continuous -- prefer pick_pct over log_pick_std
v_prefer  = ["pick_pct_std", "forty_std", "bench_std",
             "bmi_std", "wt_forty_inter", "cap_rookie_std"]
v_fallback = ["log_pick_std", "forty_std", "wt_std", "ht_std", "bench_std"]
v_cont    = [c for c in v_prefer if c in py.columns]
if not v_cont or "pick_pct_std" not in py.columns:
    v_cont = [c for c in v_fallback if c in py.columns]
    print("    [INFO] pick_pct_std not found -- using old format covariates")

# w_nt time-varying -- include cap_pct_std if available
w_prefer  = ["weeks_missed_std", "snap_pct_std", "cap_pct_std", "team_winpct_std"]
w_cols    = [c for c in w_prefer if c in py.columns]
if not w_cols:
    w_cols = [c for c in ["weeks_missed_std", "team_winpct_std"] if c in py.columns]

# NOTE: snap_missing intentionally excluded -- perfect multicollinearity
for drop in ["snap_missing"]:
    if drop in v_cont: v_cont.remove(drop)
    if drop in w_cols: w_cols.remove(drop)
prod_cols = sorted([c for c in py.columns if c.startswith("prod_")])
w_cols = w_cols + prod_cols
x_cols = u_cols + pos_cols + conf_cols + v_cont + w_cols

missing_x = [c for c in x_cols if c not in py.columns]
if missing_x:
    print(f"    [WARN] Missing design matrix columns: {missing_x}")
    x_cols = [c for c in x_cols if c in py.columns]

X  = py[x_cols].fillna(0).values.astype(float)
y  = py["y"].values.astype(float).reshape(-1, 1)
N, k = X.shape

print(f"\n    Rows T = {N}  |  Columns k = {k}")
print(f"    y=1 (exits): {int(y.sum())}  |  y=0: {int((y == 0).sum())}")
print(f"    Baseline exit rate: {y.mean():.4f}")

# Rank check: separation / collinearity will stop NR (and the MLE) from
# converging regardless of optimizer. Warn if the design is rank-deficient.
rank = np.linalg.matrix_rank(X)
if rank < k:
    print(f"    [WARN] Design rank {rank} < k={k}: collinear or separated "
          f"columns. Expect non-convergence of the affected coefficients.")

print(f"\n    Column groups:")
print(f"      u_nt (year dummies):       {len(u_cols)}")
print(f"      v_n  (position):           {len(pos_cols)}")
print(f"      v_n  (conference):         {len(conf_cols)}")
print(f"      v_n  (continuous):         {len(v_cont)}  {v_cont}")
print(f"      w_nt (time-varying):       {len(w_cols)}  {w_cols}")

# =============================================================================
# SECTION 2: FuncGradHess -- Paarsch Listing 8.3
# =============================================================================

def FuncGradHess(theta, y, designX, N, p):
    """
    Mean cross-entropy cost, gradient, and Hessian -- ALL averaged over N rows.
    Paarsch textbook Listing 8.3.

    cost     f(theta) = (1/N) sum [ log(1+exp(z)) - y*z ],   z = X theta
    gradient g(theta) = (1/N) X^T (h - y),                   h = sigma(z)
    Hessian  H(theta) = (1/N) X^T diag(h(1-h)) X

    FIX: the Hessian is divided by N to match the averaged gradient, so the
    Newton step H^{-1} g has the correct magnitude. The cost uses logaddexp
    (softplus) rather than 1 - h, and the sigmoid uses expit for stability.
    """
    xTheta         = np.dot(designX, theta)
    hXTheta        = expit(xTheta)                                  # h = sigma(x'theta)
    function       = float(np.sum(np.logaddexp(0.0, xTheta) - y * xTheta)) / N
    gradientVector = np.dot(designX.T, (hXTheta - y)) / N
    wXTheta        = hXTheta * (1.0 - hXTheta)
    hessianMatrix  = np.dot(designX.T, wXTheta * designX) / N       # FIX: divide by N
    return function, gradientVector, hessianMatrix

# =============================================================================
# SECTION 3: Newton-Raphson 
# =============================================================================

print(f"\n[2] Newton-Raphson...")

epsilon_nr = 1e-8
start_nr   = time.time()

theta = np.zeros((k, 1))
f0, g0, _ = FuncGradHess(theta, y, X, N, k)
print(f"    Initial cost:          {f0:.6f}")
print(f"    Initial gradient norm: {math.sqrt(float(g0.flatten() @ g0.flatten())):.6f}")
print(f"\n    {'Iter':>6}  {'Cost f':>18}  {'Norm(g)':>14}")
print(f"    {'----':>6}  {'------':>18}  {'-------':>14}")

itern = 0
norm  = np.inf
for itern in range(1, 201):
    f, g, H = FuncGradHess(theta, y, X, N, k)
    norm    = math.sqrt(float(g.flatten() @ g.flatten()))

    if itern <= 8 or itern % 25 == 0 or norm < epsilon_nr:
        print(f"    {itern:>6}  {f:>18.8f}  {norm:>14.3e}")

    if norm < epsilon_nr:
        break

    # Newton direction; fall back to least squares if H is singular
    try:
        dTheta = np.linalg.solve(H, g)
    except np.linalg.LinAlgError:
        dTheta = np.linalg.lstsq(H, g, rcond=None)[0]

    # Backtracking line search on the (now correct) cost
    step = 1.0
    for _ in range(20):
        f_trial, _, _ = FuncGradHess(theta - step * dTheta, y, X, N, k)
        if f_trial < f:
            break
        step *= 0.5

    theta = theta - step * dTheta

end_nr   = time.time()
theta_nr = theta.copy()
nr_converged = norm < epsilon_nr
print(f"\n    NR {'converged' if nr_converged else 'STOPPED (not converged)'} "
      f"at iter {itern}, norm={norm:.3e}, time {end_nr - start_nr:.3f}s")

# =============================================================================
# SECTION 4: BFGS cross-check (independent, from zero)
# =============================================================================

print(f"\n[3] BFGS cross-check (independent start)...")

def neg_loglik_grad(theta_flat):
    t = theta_flat.reshape(-1, 1)
    z = np.dot(X, t)
    h = expit(z)
    f = float(np.sum(np.logaddexp(0.0, z) - y * z)) / N
    g = (np.dot(X.T, h - y) / N).flatten()
    return f, g

start_bfgs = time.time()
result = optimize.minimize(
    neg_loglik_grad, np.zeros(k), jac=True, method="BFGS",
    options={"maxiter": 10000, "gtol": 1e-8})
end_bfgs = time.time()

bfgs_diff = float(np.max(np.abs(theta_nr.flatten() - result.x)))
print(f"    BFGS converged: {result.success}, iters={result.nit}, "
      f"time {end_bfgs - start_bfgs:.3f}s")
print(f"    NR vs BFGS  max|delta theta| = {bfgs_diff:.2e}")

# Use the Newton-Raphson estimate as the reported solution
theta_hat = theta_nr.reshape(-1, 1)

# =============================================================================
# SECTION 5: Standard errors
# =============================================================================

print("\n[4] Computing standard errors...")

_, g_final, H_final = FuncGradHess(theta_hat, y, X, N, k)
norm_final = math.sqrt(float(g_final.flatten() @ g_final.flatten()))

# Observed information = SUM-form Hessian = N * (averaged Hessian).
# FuncGradHess now returns the averaged Hessian, so multiply by N before
# inverting. This reproduces the standard errors of the previous version.
information = H_final * N
try:
    infMat = np.linalg.inv(information)
    stErr  = np.sqrt(np.abs(np.diagonal(infMat)))
    print(f"    Standard errors from observed information (grad norm={norm_final:.2e})")
except np.linalg.LinAlgError:
    infMat = np.linalg.pinv(information)
    stErr  = np.sqrt(np.abs(np.diagonal(infMat)))
    print(f"    [WARN] Used pseudo-inverse (singular information matrix)")

# =============================================================================
# SECTION 6: Results table
# =============================================================================

print("\n[5] Results (Paarsch Listing 8.5 format):")
print(f"\n    {'Variable':<26}  {'Estimate':>10}  {'Std.Err':>9}  "
      f"{'z-stat':>8}  {'p-value':>8}  {'OR':>8}")
print(f"    {'-'*26}  {'-'*10}  {'-'*9}  {'-'*8}  {'-'*8}  {'-'*8}")

results = []
for i, name in enumerate(x_cols):
    est  = float(theta_hat.flatten()[i])
    se   = float(stErr[i])
    z    = est / se if se > 0 else np.nan
    pval = float(2 * scipy_stats.norm.sf(abs(z))) if not np.isnan(z) else np.nan
    OR   = np.exp(est)
    results.append({
        "variable":   name,
        "estimate":   round(est, 6),
        "std_err":    round(se, 6),
        "z_stat":     round(z, 4) if not np.isnan(z) else np.nan,
        "p_value":    round(pval, 4) if not np.isnan(pval) else np.nan,
        "odds_ratio": round(OR, 4),
        "gradient":   round(float(g_final.flatten()[i]), 10),
    })
    if not name.startswith("u"):
        print(f"    {name:<26}  {est:>10.4f}  {se:>9.4f}  "
              f"{z:>8.3f}  {pval:>8.4f}  {OR:>8.4f}")

results_df = pd.DataFrame(results)

# =============================================================================
# SECTION 7: Key findings summary
# =============================================================================

print("\n" + "=" * 60)
print("KEY FINDINGS")
print("=" * 60)

print("\n--- Baseline exit probability theta_t by year (reference player) ---")
print(f"    {'t':>4}  {'theta_t':>8}  {'S(t)':>8}")
S = 1.0
for j in range(1, 16):
    col = f"u{j:02d}"
    if col in x_cols:
        lo   = float(theta_hat.flatten()[x_cols.index(col)])
        th_t = expit(lo)
        S   *= (1 - th_t)
        note = " <-- spike" if th_t > 0.25 else ""
        print(f"    {j:>4}  {th_t:>8.4f}  {S:>8.4f}{note}")

print("\n--- Pre-draft covariate effects (v_n) ---")
print(f"    {'Variable':<26}  {'OR':>8}  {'p':>8}  {'sig':>5}")
for r in results_df[results_df["variable"].isin(
        v_cont + pos_cols + conf_cols)].itertuples():
    sig = ("***" if r.p_value < 0.001 else "**" if r.p_value < 0.01 else
           "*"   if r.p_value < 0.05  else "."  if r.p_value < 0.10 else "")
    print(f"    {r.variable:<26}  {r.odds_ratio:>8.4f}  {r.p_value:>8.4f}  {sig}")

print("\n--- Time-varying covariate effects (w_nt) ---")
for r in results_df[results_df["variable"].isin(w_cols)].itertuples():
    sig = ("***" if r.p_value < 0.001 else "**" if r.p_value < 0.01 else
           "*"   if r.p_value < 0.05  else "."  if r.p_value < 0.10 else "")
    print(f"    {r.variable:<26}  {r.odds_ratio:>8.4f}  {r.p_value:>8.4f}  {sig}")

# =============================================================================
# SECTION 8: Save
# =============================================================================

out_csv = PROCESSED_DIR / f"duration_model_results_{INPUT_STEM}.csv"
results_df.to_csv(out_csv, index=False)

summary_txt = f"""
Discrete-Time Duration Model: {INPUT_STEM}
{'='*50}
Paarsch textbook Section 8.2, Listings 8.3-8.4

ESTIMATION
----------
Newton-Raphson: {itern} iterations, converged={nr_converged}, gradient norm {norm:.2e}
BFGS cross-check: {result.nit} iterations, NR vs BFGS max|dtheta| = {bfgs_diff:.2e}
Reported estimates: Newton-Raphson

SAMPLE
------
T rows:       {N}
y=1 exits:    {int(y.sum())}
k parameters: {k}
design rank:  {rank}

DESIGN MATRIX
-------------
u_nt year dummies:  {len(u_cols)}
pos dummies:        {len(pos_cols)}
conf dummies:       {len(conf_cols)}
v_n continuous:     {len(v_cont)}  {v_cont}
w_nt time-varying:  {len(w_cols)}  {w_cols}

CONVERGENCE FIX
---------------
FuncGradHess Hessian now divided by N to match the averaged gradient.
Previously the 1/N mismatch made every Newton step a factor 1/N too small,
which is why NR stalled and only BFGS (which does not use the Hessian)
converged. Cost corrected to mean cross-entropy via logaddexp.
Standard errors use the observed information = N * averaged Hessian, so
reported SEs are unchanged.
"""

out_txt = PROCESSED_DIR / f"duration_model_summary_{INPUT_STEM}.txt"
with open(out_txt, "w") as f:
    f.write(summary_txt)

print(f"\n    Saved: {out_csv}")
print(f"    Saved: {out_txt}")
print(f"\n{'='*60}")
print(f"ESTIMATION COMPLETE -- {INPUT_STEM}")
print(f"  NR: {itern} iters (converged={nr_converged})  |  BFGS check: {result.nit} iters")
print(f"  Norm(g): {norm:.2e}  |  NR vs BFGS: {bfgs_diff:.2e}")
print(f"{'='*60}")
