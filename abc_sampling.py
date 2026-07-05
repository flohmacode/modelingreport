import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

import src.helper as helper 
import src.connection_to_bio as ctb
import models.organoid_sim_waste as mosw
import models.organoid_sim_linear as mosl
import models.organoid_sim_atp as mosatp



def sse(ATP_sim,ATP_real):
    distance = np.sum((ATP_sim-ATP_real)**2)
    return distance

def run_abc(name,steps,dt,Volume_L,model,target_samples = 10):

    time_exp,normed_datapoints = helper.get_real_data(name)
    time_sim = np.arange(steps)
    atp_real_interp = np.interp(time_sim,time_exp,normed_datapoints)


    time_exp,datapoints_ip = helper.get_inorganic_phosphate(name)
    ip_real_interp = np.interp(time_sim,time_exp,datapoints_ip)


    startpoint = 60
    endpoint = 320

    cnt= 0
    old_distance = 999
    best_parameter = {}

    num_target_samples = target_samples
    
    accepted_samples = []
    if model =='waste':
        print('wastemodel')
    if model =='linear':
        print('linear')
    if model == 'atp_cost':
        print('atp_cost')

    ATP_p = np.empty(steps)
    M = np.empty(steps)
    OXY = np.empty(steps)
    W = np.empty(steps)

    modelmap = {'waste':(mosw.run_bayes_reduced_parameterset_waste,mosw.organoid_sim_spec_params_waste),
                'linear':(mosl.run_bayes_linear,mosl.organoid_sim_spec_params_linear),
                'atp_cost':(mosatp.run_bayes_atpcost,mosatp.organoid_sim_spec_params_atpcost)}

    bayes_func,spec_func = modelmap[model]

    best_parameter = {}
    rmse_best_param = 999

    while len(accepted_samples)<num_target_samples:
        cnt += 1
        ATP_p,M,OXY,W,parameter = bayes_func(steps,dt,Volume_L)
        distance = helper.mse(ATP_p[startpoint:endpoint],atp_real_interp[startpoint:endpoint])

        distance_ip = helper.mse(W[startpoint:endpoint],ip_real_interp[startpoint:endpoint])


        if distance<0.15 and distance_ip <0.15:


            accepted_samples.append(parameter)
            if distance<old_distance:
                old_distance = distance
                best_parameter = parameter
            
        else:
            continue

        #cnt+=1
        atp,m,oxy,w = spec_func(steps,dt,Volume_L,best_parameter)
        rmse_best_param = helper.sim_rmse(atp,normed_datapoints,time_exp)
        #print('rmse',rmse_best_param)
        np.save(f'./parameters/{name}_{model}',best_parameter)

    return accepted_samples,best_parameter,rmse_best_param,cnt

# def run_abc_mcmc(name, steps, dt, Volume_L, model, n_samples=100, burnin=200):
#     time_exp, normed_datapoints = helper.get_real_data(name)
#     time_sim = np.arange(steps)
#     atp_real_interp = np.interp(time_sim, time_exp, normed_datapoints)
#     time_exp, datapoints_ip = helper.get_inorganic_phosphate(name)
#     ip_real_interp = np.interp(time_sim, time_exp, datapoints_ip)

#     startpoint, endpoint = 60, 320

#     modelmap = {
#         'waste':    mosw.run_bayes_reduced_parameterset_waste,
#         'linear':   mosl.run_bayes_linear,
#         'atp_cost': mosatp.run_bayes_atpcost,
#     }
#     bayes_func = modelmap[model]

#     # find valid starting point
#     print("Finding starting point...")
#     while True:
#         ATP_p, M, OXY, W, current_params = bayes_func(steps, dt, Volume_L)
#         d_atp = helper.mse(ATP_p[startpoint:endpoint], atp_real_interp[startpoint:endpoint])
#         d_ip  = helper.mse(W[startpoint:endpoint], ip_real_interp[startpoint:endpoint])
#         if d_atp < 0.15 and d_ip < 0.1:
#             break

#     accepted = []
#     n_accepted = 0
#     n_total = 0
#     steps_since_move = 0
#     exploration_prob = 0.1

#     for i in range(n_samples + burnin):
#         if np.random.uniform() < exploration_prob:
#             # explore: jump somewhere random from prior
#             ATP_p, M, OXY, W, proposed = mosl.organoid_sim_spec_params_linear(steps, dt, Volume_L,params=p)
#         else:
#             # exploit: random walk from current position
#             proposed = {
#                 k: v + np.random.normal(0, 0.05 * abs(v) + 1e-6)
#                 for k, v in current_params.items()
#             }
#             ATP_p, M, OXY, W, _ = bayes_func(steps, dt, Volume_L, params=proposed)

#         d_atp = helper.mse(ATP_p[startpoint:endpoint], atp_real_interp[startpoint:endpoint])
#         d_ip  = helper.mse(W[startpoint:endpoint], ip_real_interp[startpoint:endpoint])
#         n_total += 1

#         if d_atp < 0.15 and d_ip < 0.1:
#             current_params = proposed
#             n_accepted += 1
#             steps_since_move = 0
#         else:
#             steps_since_move += 1

#         # adapt exploration prob if chain is stuck
#         exploration_prob = min(0.5, 0.05 + steps_since_move * 0.01)

#         if i >= burnin:
#             accepted.append(current_params)

#     print(f"Acceptance rate: {n_accepted/n_total:.2%}")
#     return accepted


