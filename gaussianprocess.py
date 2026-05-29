import numpy as np
import matplotlib.pyplot as plt
import src.connection_to_bio as ctb
import src.helper as helper

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel,ExpSineSquared,Matern

from statsmodels.graphics.tsaplots import plot_acf,plot_pacf

dt = 1 #min
total_time =500#min
steps = int(total_time/dt)
Volume = 7.0  * 1e-6
startpoint = 60
endpoint = 320

num_target_samples = 100
accepted_samples = []

name = 'leupold_feb'

time_exp,normed_datapoints = helper.get_real_data(name)

time_sim_1d = np.arange(steps)

atp_real_interp = np.interp(time_sim_1d,time_exp,normed_datapoints)

best_params = {'M_0': np.float64(15.534638823486542),
                'OXY_0': np.float64(0.1985203641332915),
                'ORGANOID_VOLUME': np.float64(3.252366903828677e-07),
                'CELLDENSITY': np.float64(438345313740.99896), 
                'myu_glucose': np.float64(2.4237709911629483e-16), 
                'myu_oxygen': np.float64(8.119385119778256e-16),
                'myu_waste': np.float64(28.467431983389147), 
                'k_m_m': np.float64(0.3069445338259177), 
                'k_m_o': np.float64(0.1765438325247845),
                'k_m_i': np.float64(0.18028850731567841), 
                'yield_aerobic': np.float64(0.8726826090322446), 
                'myu_fixed_costs': np.float64(0.07741111041391562),
                'myu_activity_costs': np.float64(0.07462100532180334)} 

best_params1 = {'M_0': 20,
                'OXY_0': 0.21, 
                'ORGANOID_VOLUME': 2.5446900494077325e-07, 
                'CELLDENSITY': 482000000000.0, 
                'myu_glucose': 2e-16, 'myu_oxygen': np.float64(5.334646907266611e-16), 
                'myu_waste': np.float64(18.71606948946441),
                'k_m_m': 0.2, 'k_m_o': 0.2, 'k_m_i': np.float64(0.192223435593437), 
                'yield_aerobic': np.float64(0.7817184235760772), 
                'myu_fixed_costs': np.float64(0.09639579163340185), 
                'myu_activity_costs': np.float64(0.07382432132004152)}




# 1. Run your mechanistic model with best-fit params
atp_model,M,OXY,W,params = ctb.run_organoid_gp_red_param(steps, dt, Volume, best_params1)
# Train GP discrepancy only at experimental observation points
time_exp_col = time_exp.reshape(-1, 1)
print(time_exp_col.shape)

# Residuals at actual data points (not interpolated)
atp_model_at_obs = np.interp(time_exp, time_sim_1d, atp_model)
residuals_at_obs = normed_datapoints - atp_model_at_obs

scale = 0.5
normed_datapoints_fx = normed_datapoints + (np.arange(len(residuals_at_obs))/len(residuals_at_obs))*scale

residuals_fx = residuals_at_obs + (np.arange(len(residuals_at_obs))/len(residuals_at_obs))*scale

#TRAINING GP

kernel = RBF(length_scale_bounds=(10, 20)) + WhiteKernel(noise_level= np.std(normed_datapoints)) #+ExpSineSquared()

# kernel = Matern(length_scale=50, length_scale_bounds=(10, 300), nu=1.5) \
#        + WhiteKernel(noise_level=0.005)
gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True)
gp.fit(time_exp_col, residuals_at_obs)
#gp.fit(time_exp_col, residuals_fx)


time_sim = time_sim_1d[:,None]
print(time_sim.shape)
mean, std = gp.predict(time_sim,return_std=True)

plt.figure()
plt.title('GP Trained on residual')
plt.plot(residuals_fx)
plt.title('Residual')
plt.show()
plt.close()


# plt.plot(mean)
plt.figure()
plt.title('GP trained on normal Made-up-drugeffect residual')
plt.plot(atp_model,color= 'red')
plt.scatter(time_exp,normed_datapoints,label = 'real datapoints')
plt.scatter(time_exp,normed_datapoints_fx,label= 'hypothetical effects')
plt.plot(time_sim.squeeze(),atp_model+mean)
plt.fill_between(time_sim.squeeze(),atp_model + mean + std,atp_model + mean - std,color= 'lightblue',alpha =0.5)
plt.legend()
plt.show()
plt.ylim(0)
plt.close()



#VALIDATION

#plot acf, pacf

# plt.figure()
# plot_acf(residuals_at_obs)
# plt.show()
# plot_pacf(residuals_at_obs)
# plt.show()


from sklearn.model_selection import LeaveOneOut
loo = LeaveOneOut()

pred_means = []
pred_std = []
true_values = []


for train_idx,test_idx in loo.split(time_exp_col):
    X_train, X_test = time_exp_col[train_idx], time_exp_col[test_idx]
    y_train, y_test = residuals_at_obs[train_idx], residuals_at_obs[test_idx]

    gp.fit(X_train,y_train)
    mean,std= gp.predict(X_test,return_std=True)

    pred_means.append(mean)
    pred_std.append(std)
    true_values.append(y_test)


pred_means = np.array(pred_means)
pred_std = np.array(pred_std)
true_values = np.array(true_values)

# RMSE
rmse = np.sqrt(np.mean((pred_means - true_values)**2))

# Coverage: did true value fall within 95% interval?
within = np.abs(true_values - pred_means) < 1.96 * pred_std
coverage = np.mean(within)
print(f"RMSE: {rmse:.4f}")
print(f"Coverage: {coverage*100:.1f}%")

# Hyperparameter

print(gp.kernel_)



# ###Validation on Second experiment

# print('--------------------------------------')


# name = 'jojo_april'

# time_exp_jojo,normed_datapoints_jojo = helper.get_real_data(name)


# jojo_best_param = {'M_0': 20, 
#                      'OXY_0': 0.21, 
#                      'ORGANOID_VOLUME': 2.5446900494077325e-07, 
#                      'CELLDENSITY': 482000000000.0, 
#                      'myu_glucose': 2e-16,
#                      'myu_oxygen': np.float64(8.551814081969193e-16),
#                      'myu_waste': np.float64(4.953849454424212), 
#                      'k_m_m': 0.2, 'k_m_o': 0.2, 'k_m_i': np.float64(0.18080728982975705),
#                      'yield_aerobic': np.float64(0.457824547380252), 
#                      'myu_fixed_costs': np.float64(0.05565625181479293), 
#                      'myu_activity_costs': np.float64(0.06882405336439258)}



# # 1. Run your mechanistic model with best-fit params
# atp_model_jojo,M,OXY,W,params = ctb.run_organoid_gp_red_param(steps, dt, Volume, jojo_best_param)
# # Train GP discrepancy only at experimental observation points
# time_exp_col = time_exp_jojo.reshape(-1, 1)
# print(time_exp_col.shape)

# # Residuals at actual data points (not interpolated)
# atp_model_at_obs = np.interp(time_exp_jojo, time_sim_1d, atp_model_jojo)
# residuals_at_obs = normed_datapoints_jojo - atp_model_at_obs

# mean, std = gp.predict(time_sim,return_std=True)

# plt.figure()
# plt.plot(residuals_at_obs)
# plt.title('Residual')
# plt.show()
# plt.close()

# # plt.plot(mean)
# plt.figure()
# plt.plot(atp_model_jojo,color= 'red')
# plt.scatter(time_exp_jojo,normed_datapoints_jojo)
# plt.plot(time_sim.squeeze(),atp_model_jojo+mean)

# plt.fill_between(time_sim.squeeze(),atp_model_jojo + mean + std,atp_model_jojo + mean - std,color= 'lightblue',alpha =0.5)
# plt.show()
# # plt.close()

