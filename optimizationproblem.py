import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap

# ─────────────────────────────────────────────
#  MOCK: replace with your real import
#  from src.connection_to_bio import get_rates
# ─────────────────────────────────────────────
def get_rates():
    """Placeholder – swap in your real get_rates()."""
    base_myu_m = 1.5e-5   # mol/(m^3 * s)
    base_myu_o = 8.0e-6
    return base_myu_m, base_myu_o


# ════════════════════════════════════════════════════════════
#  SIMULATION CORE
# ════════════════════════════════════════════════════════════

def run_sim(number_of_organoids: int,
            total_time: int = 700,
            dt: int = 1) -> dict:
    """
    Run the organoid metabolic simulation for a given organoid count.

    Parameters
    ----------
    number_of_organoids : int
        Number of organoids in the well.
    total_time : int
        Simulation duration in minutes.
    dt : int
        Time-step in minutes.

    Returns
    -------
    dict with keys: time, ATP_p, M, OXY, W
    """
    steps = int(total_time / dt)

    # --- Initial conditions ---
    M    = np.zeros(steps);  M[0]     = 20.0   # mM
    W    = np.zeros(steps);  W[0]     = 0.0
    OXY  = np.zeros(steps);  OXY[0]   = 0.2    # mM
    ATP_p= np.zeros(steps);  ATP_p[0] = 0.9

    volume_organoid    = 4/3 * np.pi * (3/2)**3 * 1e-9  # mm³ → m³
    Volume_L           = 7.0 * 1e-6                       # L (experimental volume)
    X0                 = number_of_organoids * volume_organoid

    base_myu_m, base_myu_o = get_rates()

    myu_m = base_myu_m * (X0 / Volume_L) * 60
    myu_o = base_myu_o * (X0 / Volume_L) * 60
    myu_w = 26 * myu_m

    # Michaelis-Menten half-saturation constants
    Km_m_bio = 0.3 * 20    # mM
    Km_o_bio = 0.2 * 0.2   # mM

    yield_aerobic    = 0.6
    myu_fixed_cost   = 0.07
    myu_activity_cost= 0.07

    def inhibition(w, Ki=0.2):
        return w / (Ki + w)

    # --- Integration loop ---
    for t in range(1, steps):
        M_ratio   = M[t-1]   / (Km_m_bio + M[t-1])
        OXY_ratio = OXY[t-1] / (Km_o_bio + OXY[t-1])

        aerobic = (M_ratio * OXY_ratio
                   * (1 - inhibition(W[t-1]))
                   * (1 - inhibition(ATP_p[t-1])))

        prod  = aerobic * yield_aerobic
        cost  = myu_fixed_cost + myu_activity_cost * W[t-1]

        dATP_p = prod - cost
        dW     =  myu_w * aerobic
        dM     = -myu_m * aerobic
        dOxy   = -myu_o * aerobic

        ATP_p[t] = max(0.0, ATP_p[t-1] + dATP_p * dt)
        W[t]     = max(0.0, W[t-1]     + dW     * dt)
        M[t]     = max(0.0, M[t-1]     + dM     * dt)
        OXY[t]   = max(0.0, OXY[t-1]   + dOxy   * dt)

    return {
        "time":  np.linspace(0, total_time, steps),
        "ATP_p": ATP_p,
        "M":     M,
        "OXY":   OXY,
        "W":     W,
    }


# ════════════════════════════════════════════════════════════
#  OBJECTIVE FUNCTIONS
# ════════════════════════════════════════════════════════════

def objective_auc(result: dict, N: int) -> float:
    """
    Area Under the (scaled) ATP curve, weighted by organoid count.
    Captures both signal amplitude and longevity.

        Score = N * ∫ ATP(t) dt
    """
    return N * np.trapz(result["ATP_p"], result["time"])


def objective_endpoint(result: dict, N: int, T_target: int = 600) -> float:
    """
    Signal strength at a fixed experimental endpoint T_target (minutes).

        Score = N * ATP(T_target)
    """
    idx = np.argmin(np.abs(result["time"] - T_target))
    return N * result["ATP_p"][idx]


def objective_survival_window(result: dict, N: int,
                               threshold: float = 0.5) -> float:
    """
    Organoid count × time (min) ATP stays above `threshold`.

        Score = N * time_above_threshold
    """
    above = result["ATP_p"] >= threshold
    dt    = result["time"][1] - result["time"][0]
    return N * np.sum(above) * dt


# ════════════════════════════════════════════════════════════
#  PARAMETER SWEEP
# ════════════════════════════════════════════════════════════

def sweep(N_values, total_time=700):
    """Run simulation for each N and collect objective scores."""
    results  = {}
    scores   = {"auc": [], "endpoint": [], "survival": []}

    print(f"Running sweep over {len(N_values)} organoid counts …")
    for N in N_values:
        r = run_sim(N, total_time=total_time)
        results[N] = r
        scores["auc"].append(objective_auc(r, N))
        scores["endpoint"].append(objective_endpoint(r, N))
        scores["survival"].append(objective_survival_window(r, N))
        print(f"  N={N:3d}  AUC={scores['auc'][-1]:.2f}  "
              f"EP={scores['endpoint'][-1]:.3f}  "
              f"Surv={scores['survival'][-1]:.1f}")

    # Normalise scores to [0, 1] for comparison
    for key in scores:
        arr = np.array(scores[key], dtype=float)
        scores[key] = arr / (arr.max() + 1e-12)

    return results, scores


# ════════════════════════════════════════════════════════════
#  PLOTTING
# ════════════════════════════════════════════════════════════

def plot_results(N_values, results, scores):
    N_arr = np.array(N_values)

    # Find optima
    opt_auc      = N_arr[np.argmax(scores["auc"])]
    opt_endpoint = N_arr[np.argmax(scores["endpoint"])]
    opt_survival = N_arr[np.argmax(scores["survival"])]
    opt_combined = N_arr[np.argmax(
        scores["auc"] + scores["endpoint"] + scores["survival"])]

    print(f"\nOptimal N  — AUC: {opt_auc} | Endpoint: {opt_endpoint} "
          f"| Survival window: {opt_survival} | Combined: {opt_combined}")

    # ── Colour palette ──────────────────────────────────────
    c_auc      = "#4C9BE8"
    c_endpoint = "#E87C4C"
    c_survival = "#6ECB63"
    c_combined = "#C56EE0"

    fig = plt.figure(figsize=(16, 12), facecolor="#0D1117")
    fig.suptitle("Organoid Count Optimisation", fontsize=20,
                 color="white", fontweight="bold", y=0.98)

    gs = gridspec.GridSpec(2, 3, figure=fig,
                           hspace=0.45, wspace=0.35,
                           left=0.07, right=0.97,
                           top=0.92, bottom=0.07)

    ax_obj  = fig.add_subplot(gs[0, :])   # top: full-width objective scores
    ax_atp  = fig.add_subplot(gs[1, 0])   # bottom-left: ATP traces
    ax_oxy  = fig.add_subplot(gs[1, 1])   # bottom-mid: OXY traces
    ax_waste= fig.add_subplot(gs[1, 2])   # bottom-right: Waste traces

    def style(ax, title):
        ax.set_facecolor("#161B22")
        ax.tick_params(colors="0.7", labelsize=9)
        ax.set_title(title, color="white", fontsize=11, pad=8)
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363D")
        ax.grid(color="#21262D", linewidth=0.6)

    # ── 1. Objective scores vs N ────────────────────────────
    style(ax_obj, "Normalised Objective Scores vs Number of Organoids")
    ax_obj.plot(N_arr, scores["auc"],      color=c_auc,
                lw=2.5, label="AUC  (N · ∫ATP dt)")
    ax_obj.plot(N_arr, scores["endpoint"], color=c_endpoint,
                lw=2.5, label="Endpoint  (N · ATP at t=600 min)")
    ax_obj.plot(N_arr, scores["survival"], color=c_survival,
                lw=2.5, label="Survival window  (N · time ATP ≥ 0.5)")

    combined = (scores["auc"] + scores["endpoint"] + scores["survival"]) / 3
    ax_obj.plot(N_arr, combined, color=c_combined,
                lw=3, linestyle="--", label="Combined (mean)")

    ax_obj.axvline(opt_combined, color=c_combined, lw=1.5,
                   linestyle=":", alpha=0.8)
    ax_obj.text(opt_combined + 0.3, 0.02,
                f"Optimum N={opt_combined}",
                color=c_combined, fontsize=9)

    ax_obj.set_xlabel("Number of organoids", color="0.7", fontsize=10)
    ax_obj.set_ylabel("Normalised score", color="0.7", fontsize=10)
    ax_obj.legend(facecolor="#21262D", edgecolor="#30363D",
                  labelcolor="white", fontsize=9)
    ax_obj.set_ylim(0, 1.12)

    # ── 2. ATP / OXY / Waste traces for selected N values ───
    highlight_N = sorted(set([N_arr[0], N_arr[len(N_arr)//4],
                               opt_combined,
                               N_arr[3*len(N_arr)//4], N_arr[-1]]))
    cmap   = plt.cm.plasma
    colors = [cmap(i / (len(highlight_N) - 1)) for i in range(len(highlight_N))]

    for ax, key, ylabel, title in [
        (ax_atp,   "ATP_p", "ATP (norm.)",     "ATP Levels"),
        (ax_oxy,   "OXY",   "Oxygen (mM)",     "Oxygen"),
        (ax_waste, "W",     "Waste (arb.)",    "Metabolic Waste"),
    ]:
        style(ax, title)
        for N, col in zip(highlight_N, colors):
            lw  = 3.0 if N == opt_combined else 1.5
            ls  = "-" if N == opt_combined else "--"
            lbl = f"N={N}" + (" ★" if N == opt_combined else "")
            ax.plot(results[N]["time"], results[N][key],
                    color=col, lw=lw, linestyle=ls, label=lbl)

        ax.set_xlabel("Time (min)", color="0.7", fontsize=9)
        ax.set_ylabel(ylabel,       color="0.7", fontsize=9)
        ax.legend(facecolor="#21262D", edgecolor="#30363D",
                  labelcolor="white", fontsize=8, loc="upper right")

    plt.savefig("/mnt/user-data/outputs/organoid_optimisation.png",
                dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.show()
    print("Figure saved → organoid_optimisation.png")


# ════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # ── Sweep range: change as needed ──────────────────────
    N_values = list(range(1, 61, 2))   # 1, 3, 5, … 59

    results, scores = sweep(N_values, total_time=700)
    plot_results(N_values, results, scores)