#crossfitting gaussian processes to the experiments
import numpy as np
import models.organoid_sim_linear as mosl
import src.connection_to_bio as ctb
import src.helper as helper
import matplotlib.pyplot as plt


from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel,Matern


dt = 1 #min
total_time =700 #min
steps = int(total_time/dt)
Volume = 7.0  * 1e-6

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

#mosl.run_and_plot_linear(name,steps,dt,total_time,Volume,best_parameters_leupold,accepted_parameters_leupold)

# mosl.run_and_plot_linear(name,steps,dt,total_time,Volume,best_parameters_leupold,accepted_parameters_leupold)
time_exp_jojo,normed_datapoints_jojo_apil = helper.get_real_data('jojo_april')
atp_model_jojo,M,OXY,W,params = ctb.run_organoid_simulation(steps, dt, Volume, best_parameters_jojo)

time_exp_leupold,normed_datapoints_leupold_feb = helper.get_real_data('leupold_feb')
atp_model_leupold,M,OXY,W,params = ctb.run_organoid_simulation(steps, dt, Volume, best_parameters_leupold)

flag = False
if flag == True:
    name = 'jojo_april'
    atp_model,M,OXY,W,params = ctb.run_organoid_simulation(steps, dt, Volume, best_parameters_jojo)

    time_exp,normed_datapoints = helper.get_real_data(name)

    plt.plot(atp_model)
    plt.plot(time_exp,normed_datapoints)
    plt.show()

    name = 'leupold_feb'
    atp_model,M,OXY,W,params = ctb.run_organoid_simulation(steps, dt, Volume, best_parameters_leupold)

    time_exp,normed_datapoints = helper.get_real_data(name)

    plt.plot(atp_model)
    plt.plot(time_exp,normed_datapoints)
    plt.show()

# # 1. Ensure we have the raw 1D experimental data (29 elements)
# time_exp_jojo, normed_datapoints_jojo_apil = helper.get_real_data('jojo_april')

# # 2. Setup your 1D simulation time axis (700 elements)
# time_sim_1d = np.arange(steps) 

# # 3. Interpolate the 700-step model down to the 29 experimental points
# # Both inputs to np.interp MUST be 1D
# atp_model_at_obs = np.interp(time_exp_jojo, time_sim_1d, atp_model_jojo)

# # 4. Calculate residuals (29 elements)
# residuals_at_obs = normed_datapoints_jojo_apil.squeeze() - atp_model_at_obs

# # 5. Prepare the 2D feature matrix for scikit-learn (Shape: 29, 1)
# X_train = time_exp_jojo.reshape(-1, 1)

# # Double check shapes before fitting to be absolutely sure
# print("X_train shape (Should be 29, 1):", X_train.shape)
# print("residuals shape (Should be 29,):", residuals_at_obs.shape)

# # 6. Fit the GP
# kernel = RBF(length_scale_bounds=(10, 20)) + WhiteKernel(noise_level=np.std(normed_datapoints_jojo_apil))
# gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True)

# gp.fit(X_train, residuals_at_obs) 

# # 1. Generate predictions across the full simulation timeline (700 steps)
# time_sim_2d = time_sim_1d[:, None]  # Shape: (700, 1)
# mean_discrepancy, std_discrepancy = gp.predict(time_sim_2d, return_std=True)

# # 2. Setup the plot
# plt.figure(figsize=(10, 6))
# plt.title('Mechanistic Model + GP Discrepancy Correction (Jojo)', fontsize=14, pad=15)

# # Plot the base mechanistic model (red line)
# plt.plot(time_sim_1d, atp_model_jojo, color='red', linestyle='--', label='Mechanistic Model Only')

# # Plot the combined prediction (Model + GP Mean)
# combined_prediction = atp_model_jojo + mean_discrepancy
# plt.plot(time_sim_1d, combined_prediction, color='darkblue', linewidth=2, label='Model + GP Correction')

# # Plot the 95% confidence interval bounds
# plt.fill_between(
#     time_sim_1d, 
#     combined_prediction + 1.96 * std_discrepancy, 
#     combined_prediction - 1.96 * std_discrepancy, 
#     color='lightblue', 
#     alpha=0.4, 
#     label='GP Uncertainty (95% CI)'
# )

# # Scatter the original experimental datapoints
# plt.scatter(time_exp_jojo, normed_datapoints_jojo_apil, color='black', zorder=5, label='Real Datapoints')

# # Formatting tweaks
# plt.xlabel('Time (min)', fontsize=12)
# plt.ylabel('Normalized ATP Level', fontsize=12)
# plt.ylim(bottom=0)  # ATP shouldn't drop below zero conceptually
# plt.grid(True, linestyle=':', alpha=0.6)
# plt.legend(frameon=True, loc='best')

# plt.show()
# plt.close()

# =====================================================================
# 1. GENERATE BASE MODEL FROM EXPERIMENT 1 (Leupold)
# =====================================================================
time_sim_1d = np.arange(steps)
# Run Leupold simulation parameters
atp_model_leupold, _, _, _, _ = ctb.run_organoid_simulation(steps, dt, Volume, best_parameters_leupold)

# =====================================================================
# 2. GET REAL DATA FROM EXPERIMENT 2 (Jojo)
# =====================================================================
time_exp_jojo, normed_datapoints_jojo = helper.get_real_data('jojo_april')

# =====================================================================
# 3. CALCULATE THE CROSS-RESIDUAL
# =====================================================================
# Interpolate the Leupold model to Jojo's experimental time frames
leupold_model_at_jojo_obs = np.interp(time_exp_jojo, time_sim_1d, atp_model_leupold)

# The residual is: Jojo Data minus Leupold Model
cross_residuals = normed_datapoints_jojo.squeeze() - leupold_model_at_jojo_obs

# =====================================================================
# 4. TRAIN THE GAUSSIAN PROCESS ON THE CROSS-RESIDUAL
# =====================================================================
X_train_jojo = time_exp_jojo.reshape(-1, 1)

# A Matern or RBF kernel works well to capture the smooth deviation between experiments
kernel = Matern(length_scale=100, length_scale_bounds=(20, 500), nu=1.5) + \
         WhiteKernel(noise_level=np.var(cross_residuals))

gp_cross = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=5)
gp_cross.fit(X_train_jojo, cross_residuals)

# =====================================================================
# 5. PREDICT AND QUANTIFY across full timeline
# =====================================================================
time_sim_2d = time_sim_1d[:, None]
mean_shift, std_shift = gp_cross.predict(time_sim_2d, return_std=True)

# =====================================================================
# 6. VISUALIZATION
# =====================================================================
plt.figure(figsize=(11, 6))
plt.title('Quantifying Experimental Shift: Leupold Model to Jojo Data', fontsize=14, pad=15)

# Plot Base Model (Leupold)
plt.plot(time_sim_1d, atp_model_leupold, color='red', linestyle='--', label='Base Model (Leupold Feb)')

# Plot Cross-Fitted Prediction (Leupold Model + GP Shift)
cross_fitted_pred = atp_model_leupold + mean_shift
plt.plot(time_sim_1d, cross_fitted_pred, color='darkgreen', linewidth=2, label='Leupold Model + GP Shift Correction')

# Plot the Jojo Targets
plt.scatter(time_exp_jojo, normed_datapoints_jojo, color='black', zorder=5, label='Target Data (Jojo April)')

# Uncertainty boundaries
plt.fill_between(
    time_sim_1d, 
    cross_fitted_pred + 1.96 * std_shift, 
    cross_fitted_pred - 1.96 * std_shift, 
    color='lightgreen', 
    alpha=0.3, 
    label='Quantified Shift Uncertainty (95% CI)'
)

plt.xlabel('Time (min)')
plt.ylabel('Normalized ATP Level')
plt.ylim(bottom=0)
plt.legend(loc='best')
plt.grid(True, linestyle=':', alpha=0.6)
plt.show()