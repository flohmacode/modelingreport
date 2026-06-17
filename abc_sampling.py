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
            print('here')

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
