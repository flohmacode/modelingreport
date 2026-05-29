import numpy as np
import src.connection_to_bio as ctb
import src.helper as helper
import models.organoid_sim_linear as mosl
import matplotlib.pyplot as plt


priors = ctb.prior_KOH()

def run_KOH(name,steps,dt,Volume_L,model,target_samples = 10):

    time_exp,normed_datapoints = helper.get_real_data(name)
    sigmanoise = np.std(normed_datapoints)
    time_sim = np.arange(steps)
    atp_real_interp = np.interp(time_sim,time_exp,normed_datapoints)
    startpoint = 60
    endpoint = 320

    ATP_p = np.empty(steps)
    M = np.empty(steps)
    OXY = np.empty(steps)
    W = np.empty(steps)

    best_parameter = {}
    rmse_best_param = 999

    num_target_samples = target_samples
    
    accepted_samples = []
    cnt = 0

    #THIS Part cares about finding out a good threshold for epsiolon
    log_liks = []
    for _ in range(500):
        ATP_p, M, OXY, W, parameter = mosl.run_koh_linear(steps, dt, Volume_L)
        ATP_model_at_obs = np.interp(time_exp, time_sim, ATP_p)
        residuals = normed_datapoints - ATP_model_at_obs
        log_lik = helper.calculate_gp_log_likelihood(
            time_exp, 
            residuals, 
            parameter['gp_lengthscale'], 
            parameter['gp_sigma_sq'], 
            sigmanoise
        )
        # print(f"lengthscale: {parameter['gp_lengthscale']:.4f}")
        # print(f"gp_sigma_sq: {parameter['gp_sigma_sq']:.4f}")
        # print(f"sigma_noise: {parameter['sigma_noise']:.4f}")
        # print(f"log_lik: {log_lik:.4f}")
        # print("---")

        print(f"residual std:  {np.std(residuals):.4f}")
        print(f"residual mean: {np.mean(residuals):.4f}")
        print(f"gp_sigma_sq:   {parameter['gp_sigma_sq']:.4f}")
        print(f"sqrt(sigma_sq): {np.sqrt(parameter['gp_sigma_sq']):.4f}")
        log_liks.append((log_lik, parameter))

    log_liks_values = [l for l,_ in log_liks]
    plt.figure()
    plt.hist(log_liks_values,bins=100)
    #plt.plot(log_liks_values)
    plt.xlabel("log likelihood")
    plt.title("Distribution of log likelihoods over 500 samples")
    plt.show()

    for pct in [50, 75, 90, 95]:
        print(f"{pct}th percentile: {np.percentile(log_liks_values, pct):.2f}")

    # while len(accepted_samples)<num_target_samples:
    #     cnt += 1
    #     print(len(accepted_samples))
    #     ATP_p,M,OXY,W,parameter = mosl.run_koh_linear(steps,dt,Volume_L)

    #     #residuals = helper.sim_rmse(ATP_p,normed_datapoints,time_exp)
    #     #atp_real_interp-ATP_p
    #     #distance = helper.mse(ATP_p[startpoint:endpoint],atp_real_interp[startpoint:endpoint])
    #     ATP_model_at_obs = np.interp(time_exp, time_sim, ATP_p)
    #     residuals = normed_datapoints - ATP_model_at_obs

    #     #marg_likelihood = helper.calculate_gp_log_likelihood(residual)

    #     log_lik = helper.calculate_gp_log_likelihood(
    #         time_exp, 
    #         residuals, 
    #         parameter['gp_lengthscale'], 
    #         parameter['gp_sigma_sq'], 
    #         parameter['sigma_noise']
    #     )
    #     print(log_lik)



    #     if log_lik > epsilon:
    #         accepted_samples.append(parameter)
    #     else:
    #         continue
    # return accepted_samples

dt = 1 #min
total_time =500 #min
steps = int(total_time/dt)
Volume = 7.0  * 1e-6

name = 'jojo_april'
model = ['waste','linear','atp_cost']
accepted = run_KOH(name,steps,dt,Volume,model,target_samples = 10)

print(accepted)

time_exp,normed_datapoints = helper.get_real_data(name)
#ctb.analyze_and_plot_koh1(accepted)
#ctb.analyze_and_plot_koh2(accepted,time_exp,normed_datapoints,steps,dt,Volume)