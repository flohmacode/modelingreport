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

#### LEUPOLD ####

name = 'leupold_feb'

time_exp_leupold,normed_datapoints_leupold = helper.get_real_data(name)

print('leupold_mean',np.mean(normed_datapoints_leupold),'leupold_std',np.std(normed_datapoints_leupold))

time_sim_1d = np.arange(steps)

atp_real_interp_leupold = np.interp(time_sim_1d,time_exp_leupold,normed_datapoints_leupold)

params_leupold = np.load('./parameters/leupold_feb_waste.npy',allow_pickle=True).item()

# 1. Run your mechanistic model with best-fit params
atp_model_leupold,M,OXY,W,params = ctb.run_organoid_gp_red_param(steps, dt, Volume, params_leupold)

#### JOJO #####

name = 'jojo_april'

time_exp_jojo,normed_datapoints_jojo = helper.get_real_data(name)
print('jojo_mean',np.mean(normed_datapoints_jojo),'jojo_std',np.std(normed_datapoints_jojo))


jojo_best_param = np.load('./parameters/jojo_april_waste.npy',allow_pickle=True).item()

atp_model_jojo,M_jojo,OXY_jojo,W_jojo,params_jojo = ctb.run_organoid_gp_red_param(steps, dt, Volume, jojo_best_param)
print('atpmodeljojo',atp_model_jojo)
print('normed_datapoints',normed_datapoints_jojo)
print('time_exp_jojo',time_exp_jojo)

plt.plot(atp_model_jojo,color = 'C0',label ='jojo')
plt.scatter(time_exp_jojo,normed_datapoints_jojo,color= 'C0',label= 'jojo')
plt.plot(atp_model_leupold,color = 'orange',label= 'leupold')
plt.scatter(time_exp_leupold,normed_datapoints_leupold,color='orange',label = 'leupold')
plt.legend()
plt.show()


import gp1run_sim as gp1run_sim

name = 'jojo_april'
gp1run_sim.run_and_plot(name,steps,dt,total_time,Volume,params_jojo)
# name = 'leupold_feb'
# gp1run_sim.run_and_plot(name,steps,dt,total_time,Volume,params_leupold)




# plt.plot(atp_model_jojo)
# plt.plot(time_exp_jojo,normed_datapoints_jojo)
# plt.show()

# print(time_exp_jojo)
# rmse_jojo = []
# for key,value in enumerate(time_exp_jojo):
#     rmse = np.sqrt(np.mean((atp_model_jojo[value]-normed_datapoints_jojo[key])**2))
#     rmse_jojo.append(rmse)

# print('jojo_jojo_mean',np.mean(np.array(rmse_jojo)))

# print('jojo params:', jojo_best_param)
# print('leupold params:', params_leupold)

# print("len(atp_model_jojo):", len(atp_model_jojo))
# print("steps:", steps)  # should be 500

# downsampled_model_jojo = np.interp(time_exp_jojo, time_sim_1d, atp_model_jojo)

# rmse_jojo = np.sqrt(np.mean((downsampled_model_jojo - normed_datapoints_jojo)**2))
# print('jojo_rmse:', rmse_jojo)

# downsampled_model_jojo = np.interp(time_exp_jojo, time_sim_1d, atp_model_jojo)

# print('model range:', downsampled_model_jojo.min(), downsampled_model_jojo.max())
# print('data range:', normed_datapoints_jojo.min(), normed_datapoints_jojo.max())
# print('model mean:', downsampled_model_jojo.mean())
# print('data mean:', normed_datapoints_jojo.mean())


# downsampled_model_jojo = np.interp(time_exp_jojo, time_sim_1d, atp_model_jojo)

# # Normalize model the same way as data
# downsampled_model_jojo_normed = downsampled_model_jojo / np.max(atp_model_jojo)

# rmse_jojo = np.sqrt(np.mean((downsampled_model_jojo_normed - normed_datapoints_jojo)**2))
# print('jojo_rmse:', rmse_jojo)

# # Fit mechanistic model to experiment 1 → fits well
# # Train GP on residuals → GP finds no systematic structure, discrepancy is noise
# # This suggests the mechanistic model is sufficient
# # Validate on experiment 2 with mechanistic model alone → does it still fit well?

# # downsampled_model_leupold = np.interp(time_exp_leupold, time_sim_1d, atp_model_leupold)

# # downsampled_model_jojo = np.interp(time_exp_jojo, time_sim_1d, atp_model_jojo)

# # print(len(downsampled_model_jojo))

# # rmse_jojo_jojo = np.sqrt(np.mean((downsampled_model_jojo-normed_datapoints_jojo)**2))
# # plt.plot(downsampled_model_jojo)
# # plt.plot(normed_datapoints_jojo)
# # plt.show()
# # print('rmse of jojo to jojo',rmse_jojo_jojo)


# # rmse_leupold_leupold = np.sqrt(np.mean((downsampled_model_leupold-normed_datapoints_leupold)**2))
# # plt.plot(downsampled_model_leupold)
# # plt.plot(normed_datapoints_leupold)
# # plt.show()
# # print('rmse of leupold to leuopold',rmse_leupold_leupold)


# # plt.plot(downsampled_model_leupold)
# # plt.plot(downsampled_model_jojo)
# # plt.show()

# # rmse_leupold_jojo = np.sqrt(np.mean((np.interp(time_exp_jojo, time_sim_1d, atp_model_leupold) - normed_datapoints_jojo)**2))
# # print('rmse of leupold to jojo',rmse_leupold_jojo)

# # rmse_jojo_leupold = np.sqrt(np.mean((np.interp(time_exp_leupold, time_sim_1d, atp_model_jojo) - normed_datapoints_leupold)**2))
# # print('rmse of jojo to leupold',rmse_jojo_leupold)


# # print(time_exp_jojo)
# # print(time_exp_leupold)


# # atp_real_interp_jojo = np.interp(time_sim_1d, time_exp_jojo, normed_datapoints_jojo)

# # rmse_jojo_jojo = np.sqrt(np.mean((atp_model_jojo - atp_real_interp_jojo)**2))
# # rmse_leupold_leupold = np.sqrt(np.mean((atp_model_leupold - atp_real_interp_leupold)**2))
# # rmse_leupold_jojo = np.sqrt(np.mean((atp_model_leupold - atp_real_interp_jojo)**2))
# # rmse_jojo_leupold = np.sqrt(np.mean((atp_model_jojo - atp_real_interp_leupold)**2))


# # print(rmse_jojo_jojo)
# # print(rmse_leupold_leupold)
# # print(rmse_leupold_jojo)
# # print(rmse_jojo_leupold)
