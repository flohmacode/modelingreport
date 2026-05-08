import numpy as np
import matplotlib.pyplot as plt
import src.connection_to_bio as biocon
import gp1run_sim as gp1run_sim
import pandas as pd
import seaborn as sns

def sse(ATP_sim,ATP_real):
    distance = np.sum((ATP_sim-ATP_real)**2)
    return distance

def mse(ATP_sim,ATP_real):
    distance = np.mean((ATP_sim-ATP_real)**2)
    return distance

def get_real_data(name):
    #norm data
    datapoints =np.load(f'./processed_data/{name}/beta_atp.npy')
    #normed_datapoints = datapoints/datapoints[0]
    normed_datapoints = datapoints/np.max(datapoints)

    #timeaxis_exp = np.load('./processed_data/time_axis.npy')
    
    time_exp = 60 + np.arange(len(normed_datapoints)) * 8
    return time_exp,normed_datapoints

def run_abc(name,steps,dt,Volume_L):

    time_exp,normed_datapoints = get_real_data(name)
    print('lenexp',len(normed_datapoints))
    time_sim = np.arange(steps)
    atp_real_interp = np.interp(time_sim,time_exp,normed_datapoints)
    startpoint = 60
    endpoint = 320

    cnt= 0
    old_distance = 999
    best_parameter = {}

    num_target_samples = 10
    accepted_samples = []
    while len(accepted_samples)<num_target_samples:

        #print(cnt)
        ATP_p,M,OXY,W,parameter = biocon.run_bayes_reduced_parameterset(steps,dt,Volume_L)
        #print(OXY[300])
        distance = mse(ATP_p[startpoint:endpoint],atp_real_interp[startpoint:endpoint])
        distance_oxy = mse(OXY[300],0.1)
        #print(distance_oxy)
        if distance<0.03 and distance_oxy<0.001:
            print(cnt)
            accepted_samples.append(parameter)
            if distance<old_distance:
                old_distance = distance
                best_parameter = parameter
            cnt+=1
        else:
            continue

    return accepted_samples,best_parameter

dt = 1 #min
total_time =700#min
steps = int(total_time/dt)
Volume = 7.0  * 1e-6

name = 'leupold_feb'
model = 'waste'
accepted_parameters,best_parameter = run_abc(name,steps,dt,Volume)
gp1run_sim.run_and_plot(name,steps,dt,total_time,Volume,best_parameter,constraint=True)

print(best_parameter)
p = biocon.bayes_prior()

# Convert list of dicts to a DataFrame
df = pd.DataFrame(accepted_parameters)

np.save(f'./parameters/{name}_{model}',best_parameter)

# # Plot distributions for key parameters
# fig, axes = plt.subplots(1, 3, figsize=(15, 5))
# #sns.histplot(df['myu_glucose'], kde=True, ax=axes[0]).set_title('Glucose Rate Posterior')
# sns.histplot(df['myu_oxygen'], kde=True, ax=axes[0]).set_title('Oxygen Rate Posterior')
# sns.histplot(df['myu_waste'], kde=True, ax=axes[1]).set_title('waste Rate Posterior')
# sns.histplot(df['yield_aerobic'], kde=True, ax=axes[2]).set_title('Aerobic Yield Posterior')
# plt.show()

# # # Look for relationships between parameters
# # sns.pairplot(df[['myu_glucose', 'myu_oxygen', 'yield_aerobic', 'k_m_i']])
# # plt.show()


for key in best_parameter.keys():

    # 1. Academic Configuration
    # 'paper' context sets font sizes appropriate for documents
    # 'whitegrid' makes the chart easier to read
    #sns.set_theme(style="whitegrid", context="paper", font_scale=1.5)

    # 2. Setup Figure
    fig, ax = plt.subplots(figsize=(8, 5))

    # 1. Plot the Prior (Re-sample from your biocon object to get the 'before' picture)
    priors = biocon.bayes_prior()
    prior_samples = priors[key].rvs(size=1000)
    sns.kdeplot(prior_samples, label="Prior (Before Data)",fill=True,alpha= 0.3, color="gray")

    # 2. Plot the Posterior (From your accepted_parameters dataframe)
    sns.kdeplot(df[key], label="Posterior (After Data)", fill=True,alpha = 0.3, color="C0", linewidth=2)

    ax.set_title(f"Bayesian Update: {key}", fontsize=16, pad=15)
    ax.set_xlabel("Parameter Value", fontsize=14)
    ax.set_ylabel("Density", fontsize=14)
    ax.legend(frameon=True, fontsize=12)

    plt.savefig(f'./figs/abc_oxyexp/{name}/{key}_{model}')
    #plt.show()


