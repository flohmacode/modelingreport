import numpy as np
from abc_sampling import run_abc
import models.organoid_sim_linear as mosl
import models.organoid_sim_waste as mosw
import models.organoid_sim_atp as mosatp

import pandas as pd
import seaborn as sns
import src.connection_to_bio as ctb
import matplotlib.pyplot as plt

dt = 1 #min
total_time =700 #min
steps = int(total_time/dt)
Volume = 7.0  * 1e-6

name = 'leupold_feb'
model = ['waste','linear','atp_cost']

accepted_parametes = np.empty(0)

for i in model:
    # if i == 'waste':
    #     accepted_parameters,best_parameter,rmse_best_param = run_abc(name,steps,dt,Volume,i,target_samples=100)
    #     mosw.run_and_plot_waste(name,steps,dt,total_time,Volume,best_parameter)

    if i == 'linear':
        accepted_parameters,best_parameter,rmse_best_param,count = run_abc(name,steps,dt,Volume,i,target_samples=1000)

        print('acceptance_rate',len(accepted_parameters)/count)
        mosl.run_and_plot_linear(name,steps,dt,total_time,Volume,best_parameter,accepted_parameters)

    # if i == 'atp_cost':
    #     accepted_parameters,best_parameter,rmse_best_param = run_abc(name,steps,dt,Volume,i,target_samples=100)
    #     mosatp.run_and_plot_atpcost(name,steps,dt,total_time,Volume,best_parameter)


#evaluation
p = ctb.bayes_prior()

# Convert list of dicts to a DataFrame
df = pd.DataFrame(accepted_parameters)

#np.save(f'./parameters/{name}_{model}',best_parameter)

for key in best_parameter.keys():
    # 1. Academic Configuration
    # 'paper' context sets font sizes appropriate for documents
    # 'whitegrid' makes the chart easier to read
    #sns.set_theme(style="whitegrid", context="paper", font_scale=1.5)

    # sns.pairplot(df[['myu_glucose', 'myu_oxygen', 'yield_aerobic', 'k_m_i']])
    # plt.show()

    # 2. Setup Figure
    fig, ax = plt.subplots(figsize=(8, 5))

    # 1. Plot the Prior (Re-sample from your biocon object to get the 'before' picture)
    priors = ctb.bayes_prior()
    prior_samples = priors[key].rvs(size=1000)
    sns.kdeplot(prior_samples, label="Prior (Before Data)",fill=True,alpha= 0.3, color="gray")

    # 2. Plot the Posterior (From your accepted_parameters dataframe)
    sns.kdeplot(df[key], label="Posterior (After Data)", fill=True,alpha = 0.3, color="C0", linewidth=2)

    ax.set_title(f"Bayesian Update: {key}", fontsize=16, pad=15)
    ax.set_xlabel("Parameter Value", fontsize=14)
    ax.set_ylabel("Density", fontsize=14)
    ax.legend(frameon=True, fontsize=12)
    #plt.savefig(f'./figs/abc_oxyexp/{name}/{key}_{model[1]}')
    plt.show()
