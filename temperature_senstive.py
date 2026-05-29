import numpy as np
import matplotlib.pyplot as plt

from src.connection_to_bio import get_rates

#parameters simulation
dt = 1 #min
total_time =700#min
steps = int(total_time/dt)

# --- 2. Initial States ---
# We start with 100% health, 2.5mL medium, and 0 waste.

M = np.zeros(steps);  M[0] = 20 # mM;
W = np.zeros(steps);  W[0] = 0.0
OXY = np.zeros(steps);  OXY[0] = 0.2 # mM
ATP_p = np.zeros(steps); ATP_p[0] = 0.9

volume_organoid =  4/3 * np.pi* (3/2)**3 *1e-9 # mm³ → m³
number_of_organoids = 18

X = np.zeros(steps);   X[0] = number_of_organoids * volume_organoid # Biomass (Cell Viability)

# Coefficients 
base_myu_m,base_myu_o = get_rates()  # mol/(m^3 * s)


Volume_L =7.0  * 1e-6# Volume of the Experimental Setup

# we multiply the baserates by 60 to convert into minutes
# we scale them by the amount of volume since in the simulation the should represent the effect on the concentration 
# this effect will be smaller if volume is big
#myu_m = base_myu_m*60 / Volume_ml *1e-3
myu_m = base_myu_m * (X[0] / Volume_L) * 60
myu_o = base_myu_o * (X[0] / Volume_L) * 60
myu_w = 26*myu_m

#K konstants
Km_m_norm = 0.3
Km_o_norm = 0.2

Km_m_bio = Km_m_norm * 20 #mM
Km_o_bio = Km_o_norm * 0.2 #mM

#random_constants
yield_aerobic = 0.6

myu_fixed_cost = 0.07
myu_activity_cost = 0.07


def inhibition(w, Ki=0.2):
    return (w) / (Ki + w)

# Ki is the concentration where inhibition is 50%
# n is the "steepness" (2 or 3 is usually realistic)
Q10 = 2.5             # Metabolic rate increases 2.5x per 10C rise
T_ref = 35
current_temp = 23
q10_multiplier = Q10 ** ((current_temp - T_ref) / 10)

for t in range(1, steps):
    # STEP A: Normalization (0.0 to 1.0 scale)

    M_ratio = M[t-1] / (Km_m_bio+ M[t-1])       #Michealis- Menten Curve
    OXY_ratio = OXY[t-1] / (Km_o_bio+OXY[t-1])
    #aerobic = M_ratio * OXY_ratio * (1-inhibition(W[t-1])) * (1-ATP_p[t-1]/(0.2+ATP_p[t-1]))
    aerobic = M_ratio * OXY_ratio * (1-inhibition(W[t-1])) * (1-inhibition(ATP_p[t-1])) * q10_multiplier

    prod = (aerobic * yield_aerobic) 
    cost = (myu_fixed_cost + myu_activity_cost * W[t-1]) * q10_multiplier

    dATP_p =  prod-cost
    
    dW =  myu_w   *aerobic
    dM =  -myu_m  *aerobic
    dOxy = -myu_o *aerobic

    ATP_p[t] = max(0,ATP_p[t-1] + dATP_p * dt)
    W[t] = max(0,W[t-1]+ dW*dt)
    M[t] = max(0,M[t-1]+ dM*dt)
    OXY[t] = max(0,OXY[t-1]+ dOxy*dt)



import src.helper  as helper

time_axis,normed_datapoints = helper.get_real_data('jojo_april')


# datapoints =np.load('./processed_data/beta_atp.npy')
# normed_datapoints = datapoints/datapoints[0]

# timeaxis_exp = np.load('./processed_data/time_axis.npy')
# print(len(normed_datapoints))

time_exp = 60 + np.arange(len(normed_datapoints)) * 8

time_axis = np.linspace(0, total_time, steps)
# Create a figure with 2 rows and 2 columns
fig, axs = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
fig.suptitle("Organoid Biological Simulation", fontsize=16)

# 1. ATP Plot (The MRS Peak Scale)
axs[0, 0].plot(time_axis, ATP_p, color="green", label="ATP (MRS Peak)")
axs[0, 0].scatter(time_exp,normed_datapoints,label = 'real data')
# If you want to overlay the real data:
#axs[0, 0].scatter(timeaxis_exp, datapoints, color="darkgreen", s=10, label="Real MRS Data")
axs[0, 0].set_ylabel("Peak Height (Unitless)")
axs[0, 0].set_title("ATP Levels")
axs[0, 0].legend()
axs[0, 0].grid(True)

# 2. Oxygen Plot (0-1 or Concentration Scale)
axs[0, 1].plot(time_axis, OXY, color="purple", linestyle='--', label="Oxygen")
axs[0, 1].set_ylabel("Relative Level")
axs[0, 1].set_title("Oxygen Saturation")
axs[0, 1].grid(True)
axs[0, 1].set_ylim(0,0.25)


# 3. Medium/Nutrients Plot
axs[1, 0].plot(time_axis, M, color="blue", linestyle=':', linewidth=2, label="Medium")
axs[1, 0].set_ylabel("Relative Level")
axs[1, 0].set_xlabel("Time (min)")
axs[1, 0].set_title("Nutrient Availability")
axs[1, 0].grid(True)
axs[1, 0].set_ylim(18,20)

# 4. Waste Plot
axs[1, 1].plot(time_axis, W, color="red", linestyle='--', label="Waste")
axs[1, 1].set_ylabel("Accumulation")
axs[1, 1].set_xlabel("Time (min)")
axs[1, 1].set_title("Metabolic Waste")
axs[1, 1].grid(True)

plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Adjust layout to make room for title
plt.show()