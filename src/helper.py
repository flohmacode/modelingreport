import numpy as np

def get_real_data(name):
    #norm data
    datapoints =np.load(f'./processed_data/{name}/beta_atp.npy')
    normed_datapoints = datapoints/np.max(datapoints)


    #timeaxis_exp = np.load('./processed_data/time_axis.npy')
    
    time_exp = 60 + np.arange(len(normed_datapoints)) * 8
    return time_exp,normed_datapoints