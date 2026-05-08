"""
Bayesian Validation Pipeline
=============================
Goal: Validate literature-based parameter values against observed ATP decay data.

Workflow:
    1. Define prior distributions from literature
    2. Run simulation on Latin Hypercube samples → build training data
    3. Train a Gaussian Process surrogate (parameters → ATP curve summary)
    4. Run MCMC using GP as cheap likelihood evaluator
    5. Compare posterior vs prior for each parameter → validation statement

Active parameters (from Sobol sensitivity analysis):
    yield_aerobic, myu_fixed_costs, k_m_i, k_m_m, k_m_o, myu_waste

Fixed parameters (insensitive):
    medium, oxygen, organoid_volume, celldensity, myu_glucose, myu_oxygen, myu_activity_costs
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import norm, uniform
from scipy.optimize import minimize
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# 1. SIMULATION (paste your actual simulation here)
# =============================================================================

def run_simulation(params_active, params_fixed, steps=700, dt=0.1):
    """
    Wrapper around your simulation.
    params_active: [yield_aerobic, myu_fixed_costs, k_m_i, k_m_m, k_m_o, myu_waste]
    params_fixed:  dict of fixed parameter values
    Returns: ATP_p array of length `steps`
    """
    yield_aerobic   = params_active[0]
    myu_fixed_costs = params_active[1]
    k_m_i           = params_active[2]
    k_m_m           = params_active[3]
    k_m_o           = params_active[4]
    myu_waste       = params_active[5]

    # Fixed parameters
    M_0             = params_fixed['medium']
    OXY_0           = params_fixed['oxygen']
    ORGANOID_VOLUME = params_fixed['organoid_volume']
    CELLDENSITY     = params_fixed['celldensity']
    myu_glucose     = params_fixed['myu_glucose']
    myu_oxygen      = params_fixed['myu_oxygen']
    myu_activity_costs = params_fixed['myu_activity_costs']
    Volume_L        = params_fixed['Volume_L']

    # Rate scaling
    myu_m = myu_glucose * CELLDENSITY * (ORGANOID_VOLUME / Volume_L) * 60
    myu_o = myu_oxygen  * CELLDENSITY * (ORGANOID_VOLUME / Volume_L) * 60
    myu_w = myu_waste * myu_m

    # Michaelis-Menten constants (denormalized)
    Km_m_bio = k_m_m * M_0
    Km_o_bio = k_m_o * OXY_0

    def inhibition(w, Ki=k_m_i):
        return w / (Ki + w)

    # State arrays
    M     = np.zeros(steps); M[0]     = M_0
    W     = np.zeros(steps); W[0]     = 0.0
    OXY   = np.zeros(steps); OXY[0]   = OXY_0
    ATP_p = np.zeros(steps); ATP_p[0] = 0.9

    for t in range(1, steps):
        M_ratio   = M[t-1]   / (Km_m_bio + M[t-1])
        OXY_ratio = OXY[t-1] / (Km_o_bio + OXY[t-1])

        aerobic = M_ratio * OXY_ratio * (1 - inhibition(W[t-1])) * (1 - inhibition(ATP_p[t-1]))

        dATP_p = (aerobic * yield_aerobic) - (myu_fixed_costs + myu_activity_costs * W[t-1])
        dW     =  myu_w * aerobic
        dM     = -myu_m * aerobic
        dOxy   = -myu_o * aerobic

        ATP_p[t] = max(0, ATP_p[t-1] + dATP_p * dt)
        W[t]     = max(0, W[t-1]     + dW     * dt)
        M[t]     = max(0, M[t-1]     + dM     * dt)
        OXY[t]   = max(0, OXY[t-1]  + dOxy   * dt)

    return ATP_p


# =============================================================================
# 2. PARAMETER SETUP
# =============================================================================

# --- Fixed parameters (insensitive from Sobol) ---
PARAMS_FIXED = {
    'medium':           12.5,    # mM (midpoint of literature range)
    'oxygen':           0.21,    # mM
    'organoid_volume':  3.25e-8, # m^3
    'celldensity':      4.5e11,  # cells/m^3
    'myu_glucose':      2e-16,
    'myu_oxygen':       7.5e-16,
    'myu_activity_costs': 0.07,
    'Volume_L':         0.0025,  # 2.5 mL experimental volume
}

# --- Active parameters: [name, literature_mean, literature_std, lower_bound, upper_bound] ---
# Std represents your uncertainty about the literature value
ACTIVE_PARAMS = [
    # name               mean    std     lo      hi
    ('yield_aerobic',    0.55,   0.15,   0.1,    1.0),
    ('myu_fixed_costs',  0.07,   0.02,   0.04,   0.1),
    ('k_m_i',            0.20,   0.05,   0.1,    0.3),
    ('k_m_m',            0.30,   0.05,   0.2,    0.4),
    ('k_m_o',            0.20,   0.05,   0.1,    0.3),
    ('myu_waste',        25.0,   7.5,    10.0,   40.0),
]

PARAM_NAMES = [p[0] for p in ACTIVE_PARAMS]
PARAM_MEANS = np.array([p[1] for p in ACTIVE_PARAMS])
PARAM_STDS  = np.array([p[2] for p in ACTIVE_PARAMS])
PARAM_LO    = np.array([p[3] for p in ACTIVE_PARAMS])
PARAM_HI    = np.array([p[4] for p in ACTIVE_PARAMS])
N_PARAMS    = len(ACTIVE_PARAMS)


# =============================================================================
# 3. SIMULATION SUMMARY STATISTIC
# =============================================================================

def summarize_atp_curve(atp_curve):
    """
    Reduce an ATP curve to a small set of summary statistics.
    These are what the GP will learn to predict.

    ── You can add more statistics that match your data ──
    """
    stats = [
        atp_curve[0],                          # initial value
        atp_curve[-1],                         # final value
        np.mean(atp_curve),                    # mean ATP
        np.std(atp_curve),                     # variability
        np.argmin(atp_curve) / len(atp_curve), # normalized time of minimum
        np.trapz(atp_curve),                   # area under curve
        np.mean(np.diff(atp_curve[:100])),     # early decay rate
        np.mean(np.diff(atp_curve[-100:])),    # late decay rate
    ]
    return np.array(stats)


# =============================================================================
# 4. BUILD GP TRAINING DATA  (Latin Hypercube Sampling)
# =============================================================================

def latin_hypercube_sample(n_samples, lo, hi, seed=42):
    """Simple LHS sampler."""
    rng = np.random.default_rng(seed)
    n_params = len(lo)
    samples = np.zeros((n_samples, n_params))
    for i in range(n_params):
        cuts = np.linspace(0, 1, n_samples + 1)
        u = rng.uniform(cuts[:-1], cuts[1:])
        rng.shuffle(u)
        samples[:, i] = lo[i] + u * (hi[i] - lo[i])
    return samples


def build_training_data(n_samples=300, steps=700, dt=0.1, seed=42):
    """
    Run simulation on LHS grid → collect summary statistics.
    This is the expensive step — run once and cache.
    """
    print(f"Building GP training data ({n_samples} simulations)...")
    X_train = latin_hypercube_sample(n_samples, PARAM_LO, PARAM_HI, seed=seed)
    y_train = []

    for i, params in enumerate(X_train):
        if i % 50 == 0:
            print(f"  [{i}/{n_samples}]")
        try:
            atp = run_simulation(params, PARAMS_FIXED, steps=steps, dt=dt)
            y_train.append(summarize_atp_curve(atp))
        except Exception:
            y_train.append(np.full(8, np.nan))

    X_train = np.array(X_train)
    y_train = np.array(y_train)

    # Remove failed runs
    valid = ~np.any(np.isnan(y_train), axis=1)
    print(f"  Valid runs: {valid.sum()}/{n_samples}")
    return X_train[valid], y_train[valid]


# =============================================================================
# 5. TRAIN GAUSSIAN PROCESS SURROGATE
# =============================================================================

def train_gp_surrogate(X_train, y_train):
    """
    Train one GP per summary statistic.
    Returns list of fitted GPs and scalers.
    """
    print("Training GP surrogate...")
    scaler_X = StandardScaler().fit(X_train)
    X_scaled = scaler_X.transform(X_train)

    gps = []
    scalers_y = []

    for j in range(y_train.shape[1]):
        scaler_y = StandardScaler().fit(y_train[:, j].reshape(-1, 1))
        y_scaled = scaler_y.transform(y_train[:, j].reshape(-1, 1)).ravel()

        kernel = ConstantKernel(1.0) * Matern(nu=2.5) + WhiteKernel(1e-3)
        gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5,
                                       normalize_y=False, random_state=42)
        gp.fit(X_scaled, y_scaled)
        gps.append(gp)
        scalers_y.append(scaler_y)

    print("  GP training complete.")
    return gps, scaler_X, scalers_y


def gp_predict(params, gps, scaler_X, scalers_y):
    """Predict summary statistics for a parameter vector."""
    x = scaler_X.transform(params.reshape(1, -1))
    preds = []
    for gp, sc_y in zip(gps, scalers_y):
        y_scaled, _ = gp.predict(x, return_std=True)
        preds.append(sc_y.inverse_transform(y_scaled.reshape(-1,1)).ravel()[0])
    return np.array(preds)


# =============================================================================
# 6. MCMC — METROPOLIS-HASTINGS
# =============================================================================

def log_prior(params):
    """Log prior: truncated normal from literature values."""
    lp = 0.0
    for i, (name, mean, std, lo, hi) in enumerate(ACTIVE_PARAMS):
        if params[i] < lo or params[i] > hi:
            return -np.inf
        lp += norm.logpdf(params[i], loc=mean, scale=std)
    return lp


def log_likelihood(params, obs_summary, obs_noise, gps, scaler_X, scalers_y):
    """
    Gaussian likelihood: compare GP-predicted summary stats to observed.
    obs_summary: summary statistics of your measured ATP curve
    obs_noise:   estimated measurement noise per statistic
    """
    pred_summary = gp_predict(params, gps, scaler_X, scalers_y)
    residuals = pred_summary - obs_summary
    return -0.5 * np.sum((residuals / obs_noise) ** 2)


def run_mcmc(obs_summary, obs_noise, gps, scaler_X, scalers_y,
             n_samples=10000, n_burnin=2000, seed=42):
    """
    Metropolis-Hastings MCMC sampler.
    Returns posterior samples of shape (n_samples, N_PARAMS).
    """
    print(f"Running MCMC ({n_samples} samples, {n_burnin} burn-in)...")
    rng = np.random.default_rng(seed)

    # Start at literature means
    current = PARAM_MEANS.copy()
    current_lp = log_prior(current)
    current_ll = log_likelihood(current, obs_summary, obs_noise, gps, scaler_X, scalers_y)
    current_lpost = current_lp + current_ll

    # Adaptive step size
    step = PARAM_STDS * 0.3

    samples = []
    n_accept = 0

    for i in range(n_samples + n_burnin):
        proposal = current + rng.normal(0, step)

        prop_lp = log_prior(proposal)
        if prop_lp == -np.inf:
            continue

        prop_ll = log_likelihood(proposal, obs_summary, obs_noise, gps, scaler_X, scalers_y)
        prop_lpost = prop_lp + prop_ll

        log_alpha = prop_lpost - current_lpost
        if np.log(rng.uniform()) < log_alpha:
            current = proposal
            current_lpost = prop_lpost
            n_accept += 1

        if i >= n_burnin:
            samples.append(current.copy())

        if (i + 1) % 2000 == 0:
            rate = n_accept / (i + 1)
            print(f"  Step {i+1}: acceptance rate = {rate:.2f}")

    samples = np.array(samples)
    print(f"  Final acceptance rate: {n_accept/(n_samples+n_burnin):.2f}")
    return samples


# =============================================================================
# 7. VISUALIZATION — Prior vs Posterior
# =============================================================================

def plot_prior_vs_posterior(posterior_samples, save_path="prior_vs_posterior.png"):
    """
    For each active parameter, plot the prior distribution vs posterior.
    This is the core validation plot.
    """
    fig = plt.figure(figsize=(16, 10), facecolor='#0d1117')
    fig.suptitle("Bayesian Validation: Prior vs Posterior\n(Literature values vs Data-informed beliefs)",
                 fontsize=14, color='white', y=0.98)

    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)
    axes = [fig.add_subplot(gs[i // 3, i % 3]) for i in range(N_PARAMS)]

    colors = {
        'prior':     '#4a9eff',
        'posterior': '#ff6b6b',
        'mean_lit':  '#ffd700',
        'mean_post': '#ff9f43',
    }

    for i, (ax, (name, mean, std, lo, hi)) in enumerate(zip(axes, ACTIVE_PARAMS)):
        x = np.linspace(lo, hi, 300)

        # Prior (truncated normal approximated by clipping)
        prior_vals = norm.pdf(x, loc=mean, scale=std)
        prior_vals /= prior_vals.max()

        # Posterior KDE (simple)
        post_samples = posterior_samples[:, i]
        bw = 1.06 * post_samples.std() * len(post_samples) ** (-0.2)
        post_vals = np.array([np.mean(norm.pdf((x_i - post_samples) / bw) / bw)
                              for x_i in x])
        post_vals /= post_vals.max()

        # Plot
        ax.fill_between(x, prior_vals, alpha=0.3, color=colors['prior'],  label='Prior (literature)')
        ax.fill_between(x, post_vals,  alpha=0.3, color=colors['posterior'], label='Posterior (data-informed)')
        ax.plot(x, prior_vals, color=colors['prior'],     lw=1.5)
        ax.plot(x, post_vals,  color=colors['posterior'], lw=1.5)

        # Mark means
        ax.axvline(mean,                  color=colors['mean_lit'],  lw=1.5, ls='--', label=f'Lit. mean: {mean:.3g}')
        ax.axvline(post_samples.mean(),   color=colors['mean_post'], lw=1.5, ls='--', label=f'Post. mean: {post_samples.mean():.3g}')

        # Styling
        ax.set_facecolor('#161b22')
        ax.set_title(name, color='white', fontsize=10, pad=6)
        ax.tick_params(colors='#8b949e', labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor('#30363d')
        ax.set_yticks([])

        # Validation label
        shift = abs(post_samples.mean() - mean) / std
        if shift < 0.5:
            verdict, col = "✓ Consistent", '#3fb950'
        elif shift < 1.5:
            verdict, col = "~ Marginal",   '#d29922'
        else:
            verdict, col = "✗ Inconsistent", '#f85149'

        ax.text(0.97, 0.92, verdict, transform=ax.transAxes,
                ha='right', va='top', color=col, fontsize=8, fontweight='bold')

    # Legend on last axis
    axes[-1].legend(fontsize=7, facecolor='#161b22', labelcolor='white',
                    edgecolor='#30363d', loc='center')

    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='#0d1117')
    print(f"  Saved: {save_path}")
    return fig


def plot_predictive_envelope(posterior_samples, atp_observed,
                              steps=700, dt=0.1, n_draws=200,
                              save_path="predictive_envelope.png"):
    """
    Draw parameter samples from posterior, run simulation,
    plot the envelope vs your observed ATP data.
    """
    print(f"  Drawing {n_draws} posterior predictive samples...")
    rng = np.random.default_rng(0)
    idx = rng.choice(len(posterior_samples), size=n_draws, replace=False)

    curves = []
    for i in idx:
        try:
            atp = run_simulation(posterior_samples[i], PARAMS_FIXED, steps=steps, dt=dt)
            curves.append(atp)
        except Exception:
            pass

    curves = np.array(curves)
    time   = np.arange(steps) * dt

    fig, ax = plt.subplots(figsize=(10, 5), facecolor='#0d1117')
    ax.set_facecolor('#161b22')

    p5, p25, p50, p75, p95 = np.percentile(curves, [5, 25, 50, 75, 95], axis=0)

    ax.fill_between(time, p5,  p95, alpha=0.15, color='#4a9eff', label='90% credible interval')
    ax.fill_between(time, p25, p75, alpha=0.30, color='#4a9eff', label='50% credible interval')
    ax.plot(time, p50, color='#4a9eff', lw=2, label='Posterior median')

    # Observed data
    if atp_observed is not None:
        obs_time = np.linspace(0, steps * dt, len(atp_observed))
        ax.scatter(obs_time, atp_observed, color='#ff6b6b', s=20, zorder=5,
                   label='Observed ATP', alpha=0.8)

    ax.set_xlabel('Time (min)', color='#8b949e')
    ax.set_ylabel('ATP (normalized)', color='#8b949e')
    ax.set_title('Posterior Predictive Check\n(Does the model envelope cover your data?)',
                 color='white', fontsize=12)
    ax.tick_params(colors='#8b949e')
    for spine in ax.spines.values():
        spine.set_edgecolor('#30363d')
    ax.legend(facecolor='#161b22', labelcolor='white', edgecolor='#30363d')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='#0d1117')
    print(f"  Saved: {save_path}")
    return fig


# =============================================================================
# 8. VALIDATION SUMMARY
# =============================================================================

def print_validation_summary(posterior_samples):
    print("\n" + "="*60)
    print("VALIDATION SUMMARY")
    print("="*60)
    print(f"{'Parameter':<22} {'Lit.Mean':>10} {'Post.Mean':>10} {'Post.Std':>10} {'Shift(σ)':>10}  Verdict")
    print("-"*60)
    for i, (name, mean, std, lo, hi) in enumerate(ACTIVE_PARAMS):
        post = posterior_samples[:, i]
        shift = abs(post.mean() - mean) / std
        if shift < 0.5:
            verdict = "✓ Consistent"
        elif shift < 1.5:
            verdict = "~ Marginal"
        else:
            verdict = "✗ Inconsistent"
        print(f"{name:<22} {mean:>10.4g} {post.mean():>10.4g} {post.std():>10.4g} {shift:>10.2f}  {verdict}")
    print("="*60)


# =============================================================================
# 9. MAIN — PUT YOUR OBSERVED ATP DATA HERE
# =============================================================================

if __name__ == "__main__":

    # ── REPLACE THIS with your actual measured ATP values ──────────────────
    # Example: a decaying curve with some noise
    steps = 700
    dt    = 0.1
    t_obs = np.linspace(0, steps * dt, 50)   # 50 timepoints
    # Simulated "observed" data using literature means + noise
    atp_true = run_simulation(PARAM_MEANS, PARAMS_FIXED, steps=steps, dt=dt)
    atp_observed = atp_true[np.linspace(0, steps-1, 50).astype(int)] \
                   + np.random.normal(0, 0.02, 50)
    # ───────────────────────────────────────────────────────────────────────

    # Step 1: Compute observed summary statistics
    # (interpolate your sparse observations to full curve first)
    from scipy.interpolate import interp1d
    f_interp = interp1d(t_obs, atp_observed, kind='linear',
                        fill_value='extrapolate')
    atp_obs_full = f_interp(np.arange(steps) * dt)
    obs_summary  = summarize_atp_curve(atp_obs_full)

    # Noise per statistic (tune to your measurement uncertainty)
    obs_noise = np.abs(obs_summary) * 0.05 + 1e-6   # 5% relative noise

    # Step 2: Build GP training data
    X_train, y_train = build_training_data(n_samples=300, steps=steps, dt=dt)

    # Step 3: Train GP surrogate
    gps, scaler_X, scalers_y = train_gp_surrogate(X_train, y_train)

    # Step 4: Run MCMC
    posterior = run_mcmc(obs_summary, obs_noise, gps, scaler_X, scalers_y,
                         n_samples=8000, n_burnin=2000)

    # Step 5: Visualize
    print("\nGenerating plots...")
    plot_prior_vs_posterior(posterior, save_path="./prior_vs_posterior.png")
    plot_predictive_envelope(posterior, atp_observed, steps=steps, dt=dt,
                             save_path="./predictive_envelope.png")

    # Step 6: Print summary
    print_validation_summary(posterior)

    print("\nDone! Key output files:")
    print("  prior_vs_posterior.png  — did literature values survive the data?")
    print("  predictive_envelope.png — does the model envelope cover your observations?")