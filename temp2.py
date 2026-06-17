import numpy as np
import matplotlib.pyplot as plt

def get_inorganic_phosphate(name):
    datapoints =np.load(f'./processed_data/{name}/Inorganic_Phosphate.npy')
    normed_datapoints = datapoints/np.max(datapoints)

    normed_datapoints = normed_datapoints - normed_datapoints[0]


    #timeaxis_exp = np.load('./processed_data/time_axis.npy')
    
    time_exp = 60 + np.arange(len(normed_datapoints)) * 8
    return time_exp,normed_datapoints

time_exp,inorganic_phosphate = get_inorganic_phosphate('jojo_april')

plt.figure()
plt.plot(time_exp,inorganic_phosphate)
plt.show()
