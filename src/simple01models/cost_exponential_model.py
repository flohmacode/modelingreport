import numpy as np

import matplotlib.pyplot as plt

#parameters simulation
dt = 1 #min
total_time =400#min
steps = int(total_time/dt)

'''THIS SIMULATION SHOULD SHOW VALUES BETWEEN 0 and 1 in the aerobic case'''

def run_simulation(scenario):

    def inhibition(w, Ki=0.2, n=2):
        # Ki is the concentration where inhibition is 50%
        # n is the "steepness" (2 or 3 is usually realistic)
        return (w) / (Ki + w)

    M = np.zeros(steps);  M[0] = 1 # mM;
    W = np.zeros(steps);  W[0] = 0.0
    OXY = np.zeros(steps);  OXY[0] = 1 # mM
    ATP_p = np.zeros(steps); ATP_p[0] = 0.9

    yield_aerobic = 0.6

    if scenario == 'oxygendriven':
        Km_m_norm = 0.3
        Km_o_norm = 0.2
        myu_m = 0.005  # How fast they consume medium
        myu_o = 0.01
        myu_w = 0.00005

        fixed_cost = 0.1
        variable_cost = 0.05
        

    if scenario == 'wasteinhibited':
        Km_m_norm = 0.3
        Km_o_norm = 0.2
        myu_m = 0.005  # How fast they consume medium
        myu_o = 0.01
        myu_w = 0.04

        fixed_cost = 0.4
        variable_cost = 0.00001

        


    for t in range(1, steps):
        # STEP A: Normalization (0.0 to 1.0 scale)

        M_ratio = M[t-1] / (Km_m_norm+ M[t-1])       #Michealis- Menten Curve
        OXY_ratio = OXY[t-1] / (Km_o_norm+OXY[t-1])

        aerobic = M_ratio * OXY_ratio * (1-inhibition(W[t-1])) * (1-ATP_p[t-1]/(0.2+ATP_p[t-1]))

        #dATP_p = aerobic - fixed_cost - variable_cost * W[t-1] * ATP_p[t-1]
        #dATP_p = aerobic - W[t-1] * ATP_p[t-1]
        #cost = fixed_cost + variable_cost * W[t-1]
        
        prod = (aerobic * yield_aerobic)
        cost = 0.09*ATP_p[t-1]
        dATP_p = prod- cost 
       
        dW =    myu_w *aerobic
        dM =   -myu_m *aerobic
        dOxy = -myu_o *aerobic

        ATP_p[t] = max(0,ATP_p[t-1] + dATP_p * dt)
        W[t] = W[t-1]+ dW*dt
        M[t] = M[t-1]+ dM*dt
        OXY[t] = OXY[t-1]+ dOxy*dt


    return M,W,OXY,ATP_p


datapoints =np.load('./processed_data/beta_atp.npy')
normed_datapoints = datapoints/datapoints[0]

timeaxis_exp = np.load('./processed_data/time_axis.npy')
print(len(normed_datapoints))

time_exp = 40 + np.arange(len(normed_datapoints)) * 8

time_axis = np.linspace(0, total_time, steps)
print(len(time_axis))
#fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

# # Case 1: Oxygen Limited
# M1, W1, O1, A1 = run_simulation("oxygendriven")
# ax1.plot(time_exp,normed_datapoints)
# ax1.plot(M1,label = "Medium",color = "Blue",linestyle='--')
# ax1.plot(O1, label="Oxygen", color="purple",linestyle='--')
# ax1.plot(W1, label="Waste", color="red")
# ax1.plot(A1, label="ATP Level", color="green",linestyle='--')
# ax1.set_title("Scenario: Oxygen Depletion")
# ax1.legend()

# # # Case 2: Waste Inhibited
# M2, W2, O2, A2 = run_simulation("wasteinhibited")
# ax2.plot(time_exp,normed_datapoints)
# ax2.plot(M2,label = "Medium",color = "Blue",linestyle='--')
# ax2.plot(O2, label="Oxygen", color="purple",linestyle='--')
# ax2.plot(W2, label="Waste", color="red")
# ax2.plot(A2, label="ATP Level", color="green",linestyle='--')
# ax2.set_title("Scenario: Oxygen Depletion")
# ax2.legend()

M2, W2, O2, A2 = run_simulation("wasteinhibited")
plt.figure(figsize=(8,6))
plt.scatter(time_exp,normed_datapoints,label='Recorded Data')
#plt.plot(M2,label = "Medium",color = "Blue",linestyle='--')
plt.plot(O2, label="Oxygen", color="purple",linestyle='--')
plt.plot(W2, label="Waste", color="red")
plt.plot(A2, label="ATP Level", color="green",linestyle='--')
plt.xlabel('time in min')
plt.ylabel('Unitless')
plt.title("ATP Decay by Celldamage")
plt.legend()
plt.savefig('./figs/damaged_system')
plt.show()

# M1, W1, O1, A1 = run_simulation("oxygendriven")
# #plt.plot(time_exp,normed_datapoints)
# plt.plot(M1,label = "Medium",color = "Blue",linestyle='--')
# plt.plot(O1, label="Oxygen", color="purple",linestyle='--')
# plt.plot(W1, label="Waste", color="red")
# plt.plot(A1, label="ATP Level", color="green",linestyle='--')
# plt.title("Scenario: Oxygen Depletion")
# plt.legend()
# plt.show()

