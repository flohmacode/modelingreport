import numpy as np
from scipy.stats import qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
import gp1run_sim as gp1run_sim

# 1. Define Parameter Bounds (Min/Max based on your distributions)
# These represent the 13 parameters in your simulation
param_bounds = np.array([
    [5.0, 20.0],       # medium (mM)
    [0.18, 0.24],      # oxygen (mM)
    [2e-8, 4.5e-8],    # organoid_volume (m^3)
    [3e11, 6e11],      # celldensity (cells/m^3)
    [1e-16, 3e-16],    # myu_glucose
    [5e-16, 1e-15],    # myu_oxygen
    [10.0, 40.0],      # myu_waste
    [0.2, 0.4],        # k_m_m
    [0.1, 0.3],        # k_m_o
    [0.1, 0.3],        # k_m_i
    [0.1, 1.0],        # aerobic_yield
    [0.04, 0.1],       # myu_fixed_costs
    [0.04, 0.1]        # myu_activity_costs
])

# 2. Generate Design Points using Latin Hypercube Sampling (LHS)
# The paper notes LHS is significantly more efficient than Monte Carlo [cite: 469]
n_samples = 250 
sampler = qmc.LatinHypercube(d=len(param_bounds))
sample = sampler.random(n=n_samples)
# Scale samples to the actual parameter ranges
X_train = qmc.scale(sample, param_bounds[:, 0], param_bounds[:, 1])

# 3. Run the Simulation for each Design Point
# We'll target the final ATP level as our single output for this example
def run_simulation_for_gp(params):
    # This maps the flat array back to your run_bayes_simulation inputs
    # You would modify run_bayes_simulation to accept these params directly
    # For now, we simulate a mock output to demonstrate the GP
    # In practice: A, M, O, W = run_bayes_simulation_with_params(params)
    # return A[-1] # Return final ATP level
    #parameters simulation
    dt = 1 #min
    total_time =700#min
    steps = int(total_time/dt)

    Volume = 7.0  * 1e-6

    A, M, O, W = gp1run_sim.run_bayes_simulation(steps,dt,Volume,params)
    return A

y_train = np.array([run_simulation_for_gp(p) for p in X_train])

# 4. Train the Gaussian Process Emulator
# The GP is defined by a mean and a covariance function (kernel) [cite: 526]
# We use an RBF kernel (Squared Exponential) as common in the paper [cite: 569]
kernel = C(1.0, (1e-3, 1e3)) * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2))
gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10)

# Fit the GP to the simulation data
gp.fit(X_train, y_train)

# 1. Pick a random parameter set (within your bounds)
test_params = qmc.scale(sampler.random(n=1), param_bounds[:, 0], param_bounds[:, 1])[0]

# 2. Run the actual slow ODE simulation
true_atp = run_simulation_for_gp(test_params)

# 3. Ask the GP Emulator to predict it
# Note: we use [0] because predict returns a list of predictions
gp_pred, gp_sigma = gp.predict(test_params.reshape(1, -1), return_std=True)

# 4. Plot them together
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 4))
plt.plot(true_atp, label="Real ODE Simulation", color="black", linewidth=2)
plt.plot(gp_pred[0], label="GP Emulator Prediction", color="blue", linestyle="--")
# Plot the uncertainty (the 95% confidence interval)
plt.fill_between(range(len(gp_pred[0])), 
                 gp_pred[0] - 1.96*gp_sigma[0], 
                 gp_pred[0] + 1.96*gp_sigma[0], 
                 color='blue', alpha=0.2, label="GP Uncertainty")

plt.title("Emulator Validation: ODE vs. Surrogate")
plt.legend()
plt.show()