"""
MAGI Inference for Organoid Biological Simulation
==================================================
Observed:    ATP_p (MRS peak data, normalized)
Unobserved:  M (nutrients), OXY (oxygen), W (waste)
Parameters:  myu_m, myu_o, Km_m_bio, Km_o_bio, myu_w,
             yield_aerobic, myu_fixed_cost, myu_activity_cost

References:
  - Wong, Yang, Kou (2023), J. Phys. Chem. B
  - MAGI Python package: https://github.com/wongswk/magi
"""

import numpy as np
import matplotlib.pyplot as plt
import magi  # pip install magi-python

# =============================================================================
# 1. LOAD YOUR EXPERIMENTAL DATA
# =============================================================================

atp_raw       = np.load('./processed_data/beta_atp.npy')
atp_normed    = atp_raw / atp_raw[0]           # normalize to 1 at t=0

# Your experimental time axis (minutes)
# First point at 60 min, then every 8 min
time_exp = 60 + np.arange(len(atp_normed)) * 8

print(f"Number of ATP observations : {len(atp_normed)}")
print(f"Time range                 : {time_exp[0]:.0f} – {time_exp[-1]:.0f} min")

# =============================================================================
# 2. ODE SYSTEM  —  f(x, t, theta) returns dx/dt
#
#   State vector  x      = [ATP_p, M, OXY, W]
#   Parameter vec theta  = [myu_m, myu_o, Km_m_bio, Km_o_bio,
#                           myu_w, yield_aerobic,
#                           myu_fixed_cost, myu_activity_cost]
#
#   Original simulation dATP line was:
#       prod = aerobic * yield_aerobic
#       cost = myu_fixed_cost + myu_activity_cost * W[t-1]
#       dATP = prod - cost
#   We keep the same structure here but make the cost coefficients
#   free parameters so MAGI can infer them from data.
# =============================================================================

def ode_system(x, t, theta):
    ATP_p, M, OXY, W = x[0], x[1], x[2], x[3]

    (myu_m, myu_o, Km_m_bio, Km_o_bio,
     myu_w, yield_aerobic,
     myu_fixed_cost, myu_activity_cost) = theta

    # Michaelis-Menten saturation terms
    M_ratio   = M   / (Km_m_bio + M   + 1e-12)
    OXY_ratio = OXY / (Km_o_bio + OXY + 1e-12)

    # Inhibition terms  (Ki = 0.2 as in your original code)
    Ki = 0.2
    inh_W   = W     / (Ki + W     + 1e-12)
    inh_ATP = ATP_p / (Ki + ATP_p + 1e-12)

    # Aerobic metabolic activity  (0 → 1 scale)
    aerobic = M_ratio * OXY_ratio * (1.0 - inh_W) * (1.0 - inh_ATP)

    # ATP: produced by aerobic metabolism, consumed by fixed + waste-scaled cost
    dATP = aerobic * yield_aerobic - (myu_fixed_cost + myu_activity_cost * W)

    # Nutrients consumed by aerobic activity
    dM   = -myu_m * aerobic

    # Oxygen consumed by aerobic activity
    dOXY = -myu_o * aerobic

    # Waste produced by aerobic activity (myu_w = 26 * myu_m in your simulation)
    dW   =  myu_w * aerobic

    return np.array([dATP, dM, dOXY, dW])

# =============================================================================
# 3. OBSERVATION MATRIX
#
#   Shape: (n_timepoints, n_components)
#   NaN   = unobserved at that timepoint
#   Cols  = [ATP_p, M, OXY, W]
# =============================================================================

n_obs      = len(time_exp)
n_states   = 4
Y          = np.full((n_obs, n_states), np.nan)
Y[:, 0]   = atp_normed          # only ATP_p is observed

component_names = ['ATP_p (obs)', 'M – nutrients', 'OXY – oxygen', 'W – waste']

# =============================================================================
# 4. INITIAL CONDITIONS
#
#   We know these from the experimental setup, so we pin them as the first
#   row of Y.  MAGI treats observed values as constraints.
#
#   ATP_p[0] = 1.0  (normalized)
#   M[0]     = 20   mM
#   OXY[0]   = 0.2  mM
#   W[0]     = 0.0
#
#   NOTE: The first experimental time point is 60 min, not 0. We therefore
#   prepend a t=0 row with known initial conditions and NaN for later
#   time points of unobserved states.
# =============================================================================

t0_row   = np.array([[1.0, 20.0, 0.2, 0.0]])   # known ICs at t=0
Y_full   = np.vstack([t0_row, Y])
tvec     = np.concatenate([[0.0], time_exp])    # prepend t=0

# =============================================================================
# 5. PARAMETER BOUNDS
#
#   Order: [myu_m, myu_o, Km_m_bio, Km_o_bio,
#           myu_w, yield_aerobic,
#           myu_fixed_cost, myu_activity_cost]
#
#   Set bounds generously around your simulation values so MAGI can explore.
#   Your simulation used roughly:
#       myu_m  ≈ base_myu_m * (X0/Volume_L) * 60  — unknown without get_rates()
#       Km_m_bio = 0.3 * 20 = 6 mM
#       Km_o_bio = 0.2 * 0.2 = 0.04 mM
#       myu_fixed_cost = 0.07,  myu_activity_cost = 0.07
# =============================================================================

param_names = [
    'myu_m', 'myu_o',
    'Km_m_bio', 'Km_o_bio',
    'myu_w', 'yield_aerobic',
    'myu_fixed_cost', 'myu_activity_cost'
]

param_lower = np.array([1e-4, 1e-4,  0.5,  0.005, 1e-3, 0.1,  0.001, 0.001])
param_upper = np.array([5.0,  5.0,  20.0,  1.0,   5.0,  1.0,  0.5,   0.5  ])

# Starting guess (your simulation values where known)
param_init  = np.array([0.1,  0.05,  6.0,  0.04,  2.6,  0.6,  0.07,  0.07 ])

# =============================================================================
# 6. NOISE LEVEL (sigma)
#
#   MRS peak data is typically 5-15% noisy.
#   We set sigma for ATP_p = 0.05 (5% of normalized scale).
#   For unobserved components MAGI still needs a sigma value;
#   set these loosely — they won't be constrained by data.
#   sigma = None lets MAGI estimate it; we start with a fixed value
#   for stability on a first run.
# =============================================================================

sigma = np.array([0.05,   # ATP_p  — tune this to your MRS noise estimate
                  1.0,    # M      — unobserved, loose
                  0.05,   # OXY    — unobserved, loose
                  0.5 ])  # W      — unobserved, loose

# =============================================================================
# 7. DISCRETIZATION GRID
#
#   MAGI interpolates between observation times using a fine internal grid.
#   Rule of thumb: ~4-5x denser than observation spacing.
#   Your obs spacing = 8 min → use 2 min intervals.
# =============================================================================

disc_step = 2.0   # minutes
tvec_disc = np.arange(0.0, tvec[-1] + disc_step, disc_step)

# =============================================================================
# 8. RUN MAGI
# =============================================================================

print("\nStarting MAGI inference …")
print(f"  States    : {n_states}  (1 observed, 3 unobserved)")
print(f"  Parameters: {len(param_names)}")
print(f"  HMC iters : 20 000  (burnin 5 000)")
print()

result = magi.MagiSolver(
    y               = Y_full,
    odeModel        = ode_system,
    tvec            = tvec,
    tvecFull        = tvec_disc,        # fine discretization grid
    sigma           = sigma,
    lower           = param_lower,
    upper           = param_upper,
    thetaInit       = param_init,
    niter           = 20000,
    burnin          = 5000,
    nThreads        = 4,                # parallelise HMC chains if available
)

# =============================================================================
# 9. PARAMETER SUMMARY
# =============================================================================

print("\n=== Posterior Parameter Estimates ===")
print(f"{'Parameter':<22} {'Post. Mean':>12}  {'95% CI':>22}")
print("-" * 60)

theta_samples = result.theta          # shape: (n_samples, n_params)
post_mean     = theta_samples.mean(axis=0)
post_lo       = np.percentile(theta_samples, 2.5,  axis=0)
post_hi       = np.percentile(theta_samples, 97.5, axis=0)

for name, mu, lo, hi in zip(param_names, post_mean, post_lo, post_hi):
    print(f"  {name:<20} {mu:>12.4f}  [{lo:.4f},  {hi:.4f}]")

# =============================================================================
# 10. PLOT — Inferred Trajectories + Observed ATP
# =============================================================================

# result.xsampled shape: (n_samples, n_disc_timepoints, n_states)
xsamp = result.xsampled
t_plot = tvec_disc

traj_mean = xsamp.mean(axis=0)                          # (n_disc, 4)
traj_lo   = np.percentile(xsamp, 2.5,  axis=0)
traj_hi   = np.percentile(xsamp, 97.5, axis=0)

colors = ['green', 'blue', 'purple', 'red']
fig, axs = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
fig.suptitle("MAGI Inference — Organoid Simulation", fontsize=15, fontweight='bold')

for i, (ax, name, col) in enumerate(zip(axs.flat, component_names, colors)):
    ax.plot(t_plot, traj_mean[:, i], color=col, lw=2, label='MAGI inferred')
    ax.fill_between(t_plot, traj_lo[:, i], traj_hi[:, i],
                    alpha=0.25, color=col, label='95% interval')

    # Overlay real ATP data on the first panel
    if i == 0:
        ax.scatter(tvec[1:], atp_normed, color='black', s=25, zorder=5,
                   label='MRS observations')
        ax.scatter([0], [1.0], color='gray', s=40, marker='s', zorder=5,
                   label='known IC')

    ax.set_title(name, fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.4)
    ax.set_ylabel("Concentration / level")

axs[1, 0].set_xlabel("Time (min)")
axs[1, 1].set_xlabel("Time (min)")
plt.tight_layout()
plt.savefig('./processed_data/magi_organoid_results.png', dpi=150)
plt.show()

# =============================================================================
# 11. SAVE RESULTS
# =============================================================================

np.save('./processed_data/magi_theta_samples.npy', theta_samples)
np.save('./processed_data/magi_traj_mean.npy',     traj_mean)
np.save('./processed_data/magi_traj_lo.npy',       traj_lo)
np.save('./processed_data/magi_traj_hi.npy',       traj_hi)
np.save('./processed_data/magi_tvec_disc.npy',     t_plot)

print("\nSaved: magi_theta_samples.npy, magi_traj_mean.npy, magi_results.png")
print("Done.")