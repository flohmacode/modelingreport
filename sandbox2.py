
# =====================================================================
# 2. CROSS-FIT 1: Leupold Model trying to capture Jojo Data
# =====================================================================
# Interpolate Leupold Model at Jojo's observation times
leupold_at_jojo_obs = np.interp(time_exp_jojo, time_sim_1d, atp_model_leupold)
cross_res_leupold_to_jojo = normed_datapoints_jojo - leupold_at_jojo_obs

# Fit GP 1
X_train_jojo = time_exp_jojo.reshape(-1, 1)
kernel1 = (
    RBF(length_scale=150, length_scale_bounds=(1, 10))  # timescale of divergence
    + WhiteKernel(noise_level=np.std(normed_datapoints_jojo))  # measurement noise
)

gp_leupold_to_jojo = GaussianProcessRegressor(
    kernel=kernel1,
    normalize_y=False,   # ← KEY FIX: GP prior returns to 0, not residual mean
    n_restarts_optimizer=15,
    alpha=0.0            # noise handled by WhiteKernel, not here
)

gp_leupold_to_jojo.fit(X_train_jojo, cross_res_leupold_to_jojo)

# Predict full timeline shift
mean_shift_jojo, std_shift_jojo = gp_leupold_to_jojo.predict(time_sim_2d, return_std=True)
cross_fitted_leupold_to_jojo = atp_model_leupold + mean_shift_jojo
print(gp_leupold_to_jojo.kernel_)


# =====================================================================
# 3. CROSS-FIT 2: Jojo Model trying to capture Leupold Data
# =====================================================================
# Interpolate Jojo Model at Leupold's observation times
jojo_at_leupold_obs = np.interp(time_exp_leupold, time_sim_1d, atp_model_jojo)
cross_res_jojo_to_leupold = normed_datapoints_leupold - jojo_at_leupold_obs

# Fit GP 2
X_train_leupold = time_exp_leupold.reshape(-1, 1)
kernel2 = RBF(length_scale=150, length_scale_bounds=(80, 400)) + \
                   WhiteKernel(noise_level=np.std(normed_datapoints_leupold))
gp_jojo_to_leupold = GaussianProcessRegressor(kernel=kernel2, normalize_y=False, n_restarts_optimizer=10)
gp_jojo_to_leupold.fit(X_train_leupold, cross_res_jojo_to_leupold)

print(gp_jojo_to_leupold.kernel_)


# Predict full timeline shift
mean_shift_leupold, std_shift_leupold = gp_jojo_to_leupold.predict(time_sim_2d, return_std=True)
cross_fitted_jojo_to_leupold = atp_model_jojo + mean_shift_leupold


# =====================================================================
# 4. PLOTTING THE BOTH-WAYS COMPARISON
# =====================================================================
fig, axes = plt.subplots(1, 2, figsize=(18, 6), sharey=True)

# --- Left Subplot: Leupold Model shifted to Jojo Target ---
axes[0].plot(time_sim_1d, atp_model_leupold, color='red', linestyle='--', alpha=0.7, label='Base Model (Leupold)')
axes[0].scatter(time_exp_jojo, normed_datapoints_jojo, color='black', zorder=5, label='Target Data (Jojo)')
axes[0].plot(time_sim_1d, cross_fitted_leupold_to_jojo, color='lightblue', linewidth=2, label='Leupold Model + GP Shift')
axes[0].fill_between(time_sim_1d, 
                     cross_fitted_leupold_to_jojo + 1.96 * std_shift_jojo, 
                     cross_fitted_leupold_to_jojo - 1.96 * std_shift_jojo, 
                     color='lightblue', alpha=0.3, label='95% Shift CI')
axes[0].set_title('Cross-Fit: Leupold Model $\\rightarrow$ Jojo Data', fontsize=14)
axes[0].set_xlabel('Time (min)')
axes[0].set_ylabel('Normalized ATP Level')
axes[0].grid(True, linestyle=':', alpha=0.6)
axes[0].legend(loc='best')
axes[0].set_ylim(bottom=0)

# --- Right Subplot: Jojo Model shifted to Leupold Target ---
axes[1].plot(time_sim_1d, atp_model_jojo, color='blue', linestyle='--', alpha=0.7, label='Base Model (Jojo)')
axes[1].scatter(time_exp_leupold, normed_datapoints_leupold, color='black', zorder=5, label='Target Data (Leupold)')
axes[1].plot(time_sim_1d, cross_fitted_jojo_to_leupold, color='lightblue', linewidth=2, label='Jojo Model + GP Shift')
axes[1].fill_between(time_sim_1d, 
                     cross_fitted_jojo_to_leupold + 1.96 * std_shift_leupold, 
                     cross_fitted_jojo_to_leupold - 1.96 * std_shift_leupold, 
                     color='lightblue', alpha=0.3, label='95% Shift CI')
axes[1].set_title('Cross-Fit: Jojo Model $\\rightarrow$ Leupold Data', fontsize=14)
axes[1].set_xlabel('Time (min)')
axes[1].grid(True, linestyle=':', alpha=0.6)
axes[1].legend(loc='best')

plt.tight_layout()
plt.show()

# =====================================================================
# 5. QUANTIFICATION METRICS
# =====================================================================
print("--- QUANTIFICATION SUMMARY ---")
print(f"Leupold -> Jojo Max Absolute Shift: {np.max(np.abs(mean_shift_jojo)):.4f}")
print(f"Leupold -> Jojo Integrated Total Discrepancy: {np.trapz(mean_shift_jojo, time_sim_1d):.2f}")
print(f"Leupold -> Jojo Optimized Kernel Parameters: {gp_leupold_to_jojo.kernel_}\n")

print(f"Jojo -> Leupold Max Absolute Shift: {np.max(np.abs(mean_shift_leupold)):.4f}")
print(f"Jojo -> Leupold Integrated Total Discrepancy: {np.trapz(mean_shift_leupold, time_sim_1d):.2f}")
print(f"Jojo -> Leupold Optimized Kernel Parameters: {gp_jojo_to_leupold.kernel_}")