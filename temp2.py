import numpy as np
import matplotlib.pyplot as plt
import src.connection_to_bio as ctb
import src.helper as helper
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel

# =====================================================================
# 1. SETUP & SIMULATION AXIS
# =====================================================================
dt = 1 # min
total_time = 700 # min
steps = int(total_time / dt)
Volume = 7.0 * 1e-6
time_sim_1d = np.arange(steps)
time_sim_2d = time_sim_1d[:, None]

# Load parameters (Assumes your loading/conversion block from earlier ran here)

name = 'jojo_april'

# 1. Load the numpy arrays
accepted_parameters_jojo_arr = np.load('./parameters/jojo_april_linear_accepted_parameter.npy', allow_pickle=True)
best_parameters_jojo_arr = np.load('./parameters/jojo_april_linear_best_parameter.npy', allow_pickle=True)


# 2. Convert them back to Dict and List of Dicts
best_parameters_jojo = best_parameters_jojo_arr.item()          # Becomes a dict
accepted_parameters_jojo = accepted_parameters_jojo_arr.tolist()  # Becomes a list of dicts



# Now your prints and simulation calls will work perfectly
print(type(best_parameters_jojo))  # Should output: <class 'dict'>

#mosl.run_and_plot_linear(name,steps,dt,total_time,Volume,best_parameters_jojo,accepted_parameters_jojo)

name = 'leupold_feb'

accepted_parameters_leupold_arr = np.load('./parameters/leupold_feb_linear_accepted_parameter.npy', allow_pickle=True)
best_parameters_leupold_arr = np.load('./parameters/leupold_feb_linear_best_parameter.npy', allow_pickle=True)

best_parameters_leupold = best_parameters_leupold_arr.item()     # Becomes a dict
accepted_parameters_leupold = accepted_parameters_leupold_arr.tolist() # Becomes a list of dicts

# Run both baseline mechanistic models (700 steps)
atp_model_jojo, _, _, _, _ = ctb.run_organoid_simulation(steps, dt, Volume, best_parameters_jojo)
atp_model_leupold, _, _, _, _ = ctb.run_organoid_simulation(steps, dt, Volume, best_parameters_leupold)

# Load both real experimental datasets
time_exp_jojo, normed_datapoints_jojo = helper.get_real_data('jojo_april')
time_exp_leupold, normed_datapoints_leupold = helper.get_real_data('leupold_feb')

# Flatten experimental data vectors just in case
normed_datapoints_jojo = normed_datapoints_jojo.squeeze()
normed_datapoints_leupold = normed_datapoints_leupold.squeeze()




# GP on own residuals — this is the correct K-O'H implementation

# Experiment 2: Leupold model vs Leupold data
leupold_at_obs = np.interp(time_exp_leupold, time_sim_1d, atp_model_leupold)
res_leupold = normed_datapoints_leupold - leupold_at_obs

# Experiment 3: Jojo model vs Jojo data  
jojo_at_obs = np.interp(time_exp_jojo, time_sim_1d, atp_model_jojo)
res_jojo = normed_datapoints_jojo - jojo_at_obs

plt.figure()
plt.plot(res_leupold,label= 'Experiment 2')
plt.plot(res_jojo,label = 'Experiment 3')
plt.legend()
plt.title('Residual of 2 Experiments')
plt.grid(True, linestyle=':',alpha = 0.5)
plt.show()


print('var',(0.5*(np.var(normed_datapoints_jojo)+np.var(normed_datapoints_leupold))))

# Fit GP to each residual separately
# Same kernel for both so hyperparameters are comparable
kernel = RBF(length_scale=100, length_scale_bounds="fixed") \
     + WhiteKernel(noise_level=0.5*(np.var(normed_datapoints_jojo)+np.var(normed_datapoints_leupold)), noise_level_bounds="fixed")


gp_leupold = GaussianProcessRegressor(kernel=kernel, normalize_y=False, n_restarts_optimizer=20)
gp_leupold.fit(time_exp_leupold.reshape(-1,1), res_leupold)

gp_jojo = GaussianProcessRegressor(kernel=kernel, normalize_y=False, n_restarts_optimizer=20)
gp_jojo.fit(time_exp_jojo.reshape(-1,1), res_jojo)

print("Leupold discrepancy kernel:", gp_leupold.kernel_)
print("Jojo discrepancy kernel:   ", gp_jojo.kernel_)

fig, axes = plt.subplots(1, 2, figsize=(8, 4),squeeze=False)

# =====================================================================
# Predict full timeline for both GPs
# =====================================================================
mean_leupold, std_leupold = gp_leupold.predict(time_sim_2d, return_std=True)
mean_jojo, std_jojo = gp_jojo.predict(time_sim_2d, return_std=True)

fitted_leupold = atp_model_leupold + mean_leupold
fitted_jojo = atp_model_jojo + mean_jojo

# =====================================================================
# Top Left: Leupold model + GP discrepancy vs Leupold data
# =====================================================================
ax = axes[0, 0]
ax.plot(time_sim_1d, atp_model_leupold, 'r--', alpha=0.6, label='Mechanistic Model (Leupold)')
ax.scatter(time_exp_leupold, normed_datapoints_leupold, color='black', zorder=5, s=30, label='Data (Exp 2, Leupold)')
ax.plot(time_sim_1d, fitted_leupold, color='darkred', lw=2, label='Model + GP Discrepancy')
ax.fill_between(time_sim_1d,
                fitted_leupold + 1.96 * std_leupold,
                fitted_leupold - 1.96 * std_leupold,
                color='salmon', alpha=0.3, label='95% CI')
ax.set_title('Exp 2 (Leupold): Model Discrepancy', fontsize=13)
ax.set_xlabel('Time (min)')
ax.set_ylabel('Normalized ATP')
ax.set_xlim(0, 400)
ax.set_ylim(bottom=0)
ax.legend(fontsize=8)
ax.grid(True, linestyle=':', alpha=0.5)

# =====================================================================
# Top Right: Jojo model + GP discrepancy vs Jojo data
# =====================================================================
ax = axes[0, 1]
ax.plot(time_sim_1d, atp_model_jojo, 'b--', alpha=0.6, label='Mechanistic Model (Jojo)')
ax.scatter(time_exp_jojo, normed_datapoints_jojo, color='black', zorder=5, s=30, label='Data (Exp 3, Jojo)')
ax.plot(time_sim_1d, fitted_jojo, color='darkblue', lw=2, label='Model + GP Discrepancy')
ax.fill_between(time_sim_1d,
                fitted_jojo + 1.96*std_jojo,
                fitted_jojo - 1.96*std_jojo,
                color='lightblue', alpha=0.3, label='95% CI')
ax.set_title('Exp 3 (Jojo): Model Discrepancy', fontsize=13)
ax.set_xlabel('Time (min)')
ax.set_ylabel('Normalized ATP')
ax.set_xlim(0, 400)
ax.set_ylim(bottom=0)
ax.legend(fontsize=8)
ax.grid(True, linestyle=':', alpha=0.5)
plt.show()


# =====================================================================
# Bottom Left: Raw residuals + GP mean overlaid — shows what GP learned
# =====================================================================

fig, ax = plt.subplots(figsize=(10, 5))

ax.scatter(time_exp_leupold, res_leupold, color='darkred', s=30, zorder=5, label='Residuals (Leupold)')
ax.scatter(time_exp_jojo, res_jojo, color='darkblue', s=30, zorder=5, label='Residuals (Jojo)')
ax.plot(time_sim_1d, mean_leupold, color='darkred', lw=2, label='GP Mean (Leupold)')
ax.plot(time_sim_1d, mean_jojo, color='darkblue', lw=2, label='GP Mean (Jojo)')
ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
ax.set_title('Residuals and GP Discrepancy Functions', fontsize=13)
ax.set_xlabel('Time (min)')
ax.set_ylabel('Residual (Data − Model)')
ax.set_xlim(0, 300)
ax.legend(fontsize=8)
ax.grid(True, linestyle=':', alpha=0.5)
plt.show()


print("\n=== GP HYPERPARAMETERS FOR THESIS METHOD SECTION ===")

for name, gp in [("Leupold", gp_leupold), ("Jojo", gp_jojo)]:
    # 1. Get the fitted kernel
    fitted_kernel = gp.kernel_
    
    # 2. Extract individual parameter values from the Sum kernel object
    # scikit-learn combines kernels as: Sum(RBF, WhiteKernel) -> k1 is RBF, k2 is WhiteKernel
    rbf_length_scale = fitted_kernel.k1.length_scale
    white_noise_level = fitted_kernel.k2.noise_level
    
    print(f"\n[{name} Dataset]")
    print(f"  - Kernel Structure: {fitted_kernel}")
    print(f"  - RBF Length Scale (\u2113): {rbf_length_scale:.4f}")
    print(f"  - Noise Level Variance (\u03c3\u00b2): {white_noise_level:.6f}")
    # Log-marginal likelihood is great to report for model selection/fit quality
    print(f"  - Log-Marginal Likelihood: {gp.log_marginal_likelihood():.4f}")


valid_lengthscales = [30, 45, 60, 75, 90,105,120,135]
test_noises = [0.03]#, 0.05, 0.1, 0.2, 0.4]

print(f"{'Lengthscale':<15}{'Noise Level':<15}{'Jojo LML':<15}")
print("-" * 45)


lml_ls = []
for ls in valid_lengthscales:
    for nw in test_noises:
        # Keep bounds fixed so it doesn't jump to the edge
        test_kernel = RBF(length_scale=ls, length_scale_bounds="fixed") \
                    + WhiteKernel(noise_level=nw, noise_level_bounds="fixed")
        
        gp = GaussianProcessRegressor(kernel=test_kernel, normalize_y=False)
        gp.fit(time_exp_jojo.reshape(-1,1), res_jojo)
        
        # Calculate LML for this specific combination
        lml = gp.log_marginal_likelihood()
        lml_ls.append(lml)
        print(f"{ls:<15}{nw:<15}{lml:<15.4f}")

plt.plot(lml_ls)
plt.show()



#Multidimensional

#import GPy

# # Stack your training data
# X_atp = np.column_stack([time_exp_leupold, np.zeros(len(time_exp_leupold))])  # output index 0
# X_pi  = np.column_stack([time_exp_pi_leupold, np.ones(len(time_exp_pi_leupold))])  # output index 1
# X_combined = np.vstack([X_atp, X_pi])

# Y_combined = np.concatenate([res_atp_leupold, res_pi_leupold])[:, None]

# # Coregionalization kernel
# kernel = GPy.kern.RBF(1, lengthscale=100) \
#        * GPy.kern.Coregionalize(1, output_dim=2, rank=1)

# model = GPy.models.GPCoregionalizedRegression(
#     [time_exp_leupold[:, None], time_exp_pi_leupold[:, None]],
#     [res_atp_leupold[:, None], res_pi_leupold[:, None]],
#     kernel=kernel
# )
# model.optimize()