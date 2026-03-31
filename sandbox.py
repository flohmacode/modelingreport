import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
# from src.connection_to_bio import get_rates # Not needed if we are estimating them!

# --- 1. Load Experimental Data ---
# Loading your specific data files
try:
    datapoints = np.load('./processed_data/beta_atp.npy')
    # Normalizing so the first point is 1.0 (matching a relative ATP scale)
    normed_datapoints = datapoints / datapoints[0]
    # Reconstructing the experimental time axis: 8 min intervals starting at 60 min
    time_exp = 60 + np.arange(len(normed_datapoints)) * 8
except FileNotFoundError:
    print("Data files not found. Using dummy data for demonstration.")
    time_exp = np.linspace(60, 700, 80)
    normed_datapoints = np.exp(-0.005 * time_exp)

# --- 2. Simulation Core Function ---
def run_simulation(params, total_time=700, dt=1):
    """
    Runs the organoid simulation with a specific set of parameters.
    params = [base_myu_m, myu_fixed_cost]
    """
    base_myu_m, myu_fixed_cost = params
    
    steps = int(total_time / dt)
    time_axis = np.linspace(0, total_time, steps)
    
    # States
    M = np.zeros(steps);   M[0] = 20.0
    W = np.zeros(steps);   W[0] = 0.0
    OXY = np.zeros(steps); OXY[0] = 0.2
    ATP_p = np.zeros(steps); ATP_p[0] = 1.0 # Start at 1.0 for normalized fitting
    
    # Constants & Setup
    volume_organoid = 4/3 * np.pi * (3/2)**3 * 1e-9 
    X0 = 18 * volume_organoid
    Volume_L = 7.0 * 1e-6
    
    # Scaling rates
    myu_m = base_myu_m * (X0 / Volume_L) * 60
    myu_o = (base_myu_m * 1.2) * (X0 / Volume_L) * 60 # Assuming O2 scales with M
    myu_w = 26 * myu_m
    
    Km_m_bio = 0.3 * 20
    Km_o_bio = 0.2 * 0.2
    yield_aerobic = 0.6
    myu_activity_cost = 0.07 # Keeping this fixed for stability

    def inhibition(w, Ki=0.2):
        return w / (Ki + w)

    for t in range(1, steps):
        # Michaelis-Menten Kinetics
        M_ratio = M[t-1] / (Km_m_bio + M[t-1])
        OXY_ratio = OXY[t-1] / (Km_o_bio + OXY[t-1])
        
        # Combined aerobic rate
        aerobic = M_ratio * OXY_ratio * (1 - inhibition(W[t-1])) * (1 - inhibition(ATP_p[t-1]))

        # Delta calculations
        prod = aerobic * yield_aerobic
        cost = myu_fixed_cost + (myu_activity_cost * W[t-1])
        
        # Update states
        ATP_p[t] = max(0, ATP_p[t-1] + (prod - cost) * dt)
        W[t] = max(0, W[t-1] + (myu_w * aerobic) * dt)
        M[t] = max(0, M[t-1] - (myu_m * aerobic) * dt)
        OXY[t] = max(0, OXY[t-1] - (myu_o * aerobic) * dt)
        
    return time_axis, ATP_p, M, OXY, W

# --- 3. Objective Function for Optimization ---
def objective(params):
    # Run simulation with current guess
    t_sim, atp_sim, _, _, _ = run_simulation(params)
    
    # Interpolate simulation to match experimental time points
    atp_interp = np.interp(time_exp, t_sim, atp_sim)
    
    # Calculate Mean Squared Error
    mse = np.mean((atp_interp - normed_datapoints)**2)
    return mse

# --- 4. Execution & Optimization ---
# Initial guess [base_myu_m, myu_fixed_cost]
initial_guess = [0.001, 0.05] 

# Bounds to prevent negative values (Crucial for biological realism)
# format: (min, max)
bounds = [(1e-6, 1.0), (1e-6, 0.5)]

print("Starting optimization...")
result = minimize(objective, initial_guess, bounds=bounds, method='L-BFGS-B')

if result.success:
    fitted_params = result.x
    print("\n--- Optimization Successful ---")
    print(f"Estimated base_myu_m: {fitted_params[0]:.6f}")
    print(f"Estimated fixed_cost: {fitted_params[1]:.6f}")
else:
    print("Optimization failed:", result.message)
    fitted_params = initial_guess

# --- 5. Final Visualization ---
t_final, atp_final, m_final, o_final, w_final = run_simulation(fitted_params)

fig, axs = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle("Fitted Organoid Model vs. Experimental Data", fontsize=16)

# ATP Fitting
axs[0, 0].plot(t_final, atp_final, label='Fitted Simulation', color='green')
axs[0, 0].scatter(time_exp, normed_datapoints, color='red', s=15, label='Experimental Data', alpha=0.5)
axs[0, 0].set_title("ATP Decay (MRS Normalized)")
axs[0, 0].legend()

# Oxygen
axs[0, 1].plot(t_final, o_final, color='purple')
axs[0, 1].set_title("Oxygen Levels")

# Nutrients
axs[1, 0].plot(t_final, m_final, color='blue')
axs[1, 0].set_title("Nutrient Depletion (M)")

# Waste
axs[1, 1].plot(t_final, w_final, color='orange')
axs[1, 1].set_title("Waste Accumulation")

plt.tight_layout()
plt.show()