import numpy as np
import matplotlib.pyplot as plt
import src.helper as helper

def run_and_plot(name,steps,dt,total_time,Volume_L,params,constraint=False):
    p = params
    #Sampling Values
    M_0 = p["M_0"]
    OXY_0 = p["OXY_0"]
    ORGANOID_VOLUME = p["ORGANOID_VOLUME"]
    CELLDENSITY = p["CELLDENSITY"]
    myu_glucose = p["myu_glucose"]
    myu_oxygen = p["myu_oxygen"]
    myu_waste = p["myu_waste"]
    k_m_m = p["k_m_m"]
    k_m_o = p["k_m_o"]
    k_m_i = p["k_m_i"]
    yield_aerobic = p["yield_aerobic"]
    myu_fixed_costs = p["myu_fixed_costs"]
    myu_activity_costs = p["myu_activity_costs"]


    params = {'M_0':M_0,
              'OXY_0':OXY_0,
              'ORGANOID_VOLUME':ORGANOID_VOLUME,
              'CELLDENSITY':CELLDENSITY,
              'myu_glucose':myu_glucose,
              'myu_oxygen':myu_oxygen,
              'myu_waste':myu_waste,
              'k_m_m':k_m_m,
              'k_m_o':k_m_o,
              'k_m_i':k_m_i,
              'yield_aerobic':yield_aerobic,
              'myu_fixed_costs':myu_fixed_costs,
              'myu_activity_costs':myu_activity_costs}

    # --- 2. Initial States ---
    # We start with 100% health, 2.5mL medium, and 0 waste.
    M = np.zeros(steps);  M[0] = M_0 # mM;
    W = np.zeros(steps);  W[0] = 0.0
    OXY = np.zeros(steps);  OXY[0] = OXY_0 # mM
    ATP_p = np.zeros(steps); ATP_p[0] = 0.9

    # volume_organoid =  4/3 * np.pi* (3/2)**3 *1e-9 # mm³ → m³
    # number_of_organoids = 18

    X = np.zeros(steps);   X[0] = ORGANOID_VOLUME # Biomass (Cell Viability)

    #Volume_L =Volume# Volume of the Experimental Setup

    # we multiply the baserates by 60 to convert into minutes
    # we scale them by the amount of volume since in the simulation the should represent the effect on the concentration 
    # this effect will be smaller if volume is big
    #myu_m = base_myu_m*60 / Volume_ml *1e-3
    myu_m = myu_glucose *CELLDENSITY* (X[0] / Volume_L) * 60
    myu_o = myu_oxygen  *CELLDENSITY* (X[0] / Volume_L) * 60
    myu_w = myu_waste*myu_m

    #K konstants
    Km_m_norm = k_m_m
    Km_o_norm = k_m_o

    Km_m_bio = Km_m_norm * M_0 #mM
    Km_o_bio = Km_o_norm * OXY_0 #mM

    #random_constants
    yield_aerobic = yield_aerobic

    myu_fixed_cost = myu_fixed_costs
    myu_activity_cost = myu_activity_costs


    def inhibition(w, Ki=k_m_i):
        return (w) / (Ki + w)

    aerobic_state = []
    cost_state = []
    for t in range(1, steps):
        # STEP A: Normalization (0.0 to 1.0 scale)

        M_ratio = M[t-1] / (Km_m_bio+ M[t-1])       #Michealis- Menten Curve
        OXY_ratio = OXY[t-1] / (Km_o_bio+OXY[t-1])

        aerobic = M_ratio * OXY_ratio * (1-inhibition(W[t-1])) * (1-inhibition(ATP_p[t-1]))
        
        prod = (aerobic * yield_aerobic) 
        cost = (myu_fixed_cost + myu_activity_cost * W[t-1])

        aerobic_state.append(prod)
        cost_state.append(cost)

        dATP_p =  prod-cost
        
        dW =    myu_w  *aerobic
        dM =   -myu_m  *aerobic
        dOxy = -myu_o  *aerobic

        ATP_p[t] = max(0,ATP_p[t-1] + dATP_p * dt)
        W[t] = max(0,W[t-1]+ dW*dt)
        M[t] = max(0,M[t-1]+ dM*dt)
        OXY[t] = max(0,OXY[t-1]+ dOxy*dt)


    time_exp,normed_datapoints= helper.get_real_data(name)

    if name == 'leupold_feb_integral' or name == 'leupold_feb':
        normed_datapoints = normed_datapoints[0:39]
    # datapoints =np.load(f'./processed_data/{name}/beta_atp.npy')
    # #normed_datapoints = datapoints/datapoints[0]
    # normed_datapoints = datapoints/np.max(datapoints)

    # #timeaxis_exp = np.load(f'./processed_data/time_axis.npy')
    # print(len(normed_datapoints))

    # time_exp = 60 + np.arange(len(normed_datapoints)) * 8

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
    if constraint == True:
        axs[0, 1].scatter(300,0.1)
    axs[0, 1].set_ylabel("Relative Level")
    axs[0, 1].set_title("Oxygen Saturation (mM)")
    axs[0, 1].grid(True)
    axs[0, 1].set_ylim(0,0.25)


    # 3. Medium/Nutrients Plot
    axs[1, 0].plot(time_axis, M, color="blue", linestyle=':', linewidth=2, label="Medium")
    axs[1, 0].set_ylabel("Relative Level (mM)")
    axs[1, 0].set_xlabel("Time (min)")
    axs[1, 0].set_title("Nutrient Availability")
    axs[1, 0].grid(True)
    axs[1, 0].set_ylim(0,25)

    # 4. Waste Plot
    axs[1, 1].plot(time_axis, W, color="red", linestyle='--', label="Waste")
    axs[1, 1].set_ylabel("Accumulation")
    axs[1, 1].set_xlabel("Time (min)")
    axs[1, 1].set_title("Metabolic Waste")
    axs[1, 1].grid(True)

    # # 5. aerobic Plot
    # # 5. Production vs Cost Plot
    # axs[2, 0].plot(time_axis[1:], aerobic_state, color="orange", label="Production (aerobic × yield)")
    # axs[2, 0].plot(time_axis[1:], cost_state, color="blue", label="Cost (fixed + activity×W)")
    # axs[2, 0].axhline(0, color='gray', linewidth=0.5, linestyle='--')
    # axs[2, 0].fill_between(
    #     time_axis[1:],
    #     aerobic_state,
    #     cost_state,
    #     where=[p > c for p, c in zip(aerobic_state, cost_state)],
    #     alpha=0.15, color='green', label='Net gain'
    # )
    # axs[2, 0].fill_between(
    #     time_axis[1:],
    #     aerobic_state,
    #     cost_state,
    #     where=[p <= c for p, c in zip(aerobic_state, cost_state)],
    #     alpha=0.15, color='red', label='Net loss'
    # )
    # axs[2, 0].set_ylabel("Rate (a.u.)")
    # axs[2, 0].set_xlabel("Time (min)")
    # axs[2, 0].set_title("Production vs Cost")
    # axs[2, 0].legend(fontsize=8)
    # axs[2, 0].grid(True)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Adjust layout to make room for title
    plt.show()

def run_bayes_simulation(steps,dt,Volume_L,params):

    M_0 = params[0]
    OXY_0 = params[1]
    ORGANOID_VOLUME = params[2]
    CELLDENSITY = params[3]
    myu_glucose = params[4]
    myu_oxygen = params[5]
    myu_waste = params[6]
    k_m_m = params[7]
    k_m_o = params[8]
    k_m_i = params[9]
    yield_aerobic = params[10]
    myu_fixed_costs = params[11]
    myu_activity_costs = params[12]


    # --- 2. Initial States ---
    # We start with 100% health, 2.5mL medium, and 0 waste.
    M = np.zeros(steps);  M[0] = M_0 # mM;
    W = np.zeros(steps);  W[0] = 0.0
    OXY = np.zeros(steps);  OXY[0] = OXY_0 # mM
    ATP_p = np.zeros(steps); ATP_p[0] = 0.9

    # volume_organoid =  4/3 * np.pi* (3/2)**3 *1e-9 # mm³ → m³
    # number_of_organoids = 18

    X = np.zeros(steps);   X[0] = ORGANOID_VOLUME # Biomass (Cell Viability)

    #Volume_L =Volume# Volume of the Experimental Setup

    # we multiply the baserates by 60 to convert into minutes
    # we scale them by the amount of volume since in the simulation the should represent the effect on the concentration 
    # this effect will be smaller if volume is big
    #myu_m = base_myu_m*60 / Volume_ml *1e-3
    myu_m = myu_glucose *CELLDENSITY* (X[0] / Volume_L) * 60
    myu_o = myu_oxygen *CELLDENSITY* (X[0] / Volume_L) * 60
    myu_w = myu_waste*myu_m

    #K konstants
    Km_m_norm = k_m_m
    Km_o_norm = k_m_o

    Km_m_bio = Km_m_norm * M_0 #mM
    Km_o_bio = Km_o_norm * OXY_0 #mM

    #random_constants
    yield_aerobic = yield_aerobic

    myu_fixed_cost = myu_fixed_costs
    myu_activity_cost = myu_activity_costs


    def inhibition(w, Ki=k_m_i):
        return (w) / (Ki + w)


    for t in range(1, steps):
        # STEP A: Normalization (0.0 to 1.0 scale)

        M_ratio = M[t-1] / (Km_m_bio+ M[t-1])       #Michealis- Menten Curve
        OXY_ratio = OXY[t-1] / (Km_o_bio+OXY[t-1])

        aerobic = M_ratio * OXY_ratio * (1-inhibition(W[t-1])) * (1-inhibition(ATP_p[t-1]))

        prod = (aerobic * yield_aerobic) 
        cost = (myu_fixed_cost + myu_activity_cost * W[t-1])

        dATP_p =  prod-cost
        
        dW =  myu_w   *aerobic
        dM =  -myu_m  *aerobic
        dOxy = -myu_o *aerobic

        ATP_p[t] = max(0,ATP_p[t-1] + dATP_p * dt)
        W[t] = max(0,W[t-1]+ dW*dt)
        M[t] = max(0,M[t-1]+ dM*dt)
        OXY[t] = max(0,OXY[t-1]+ dOxy*dt)

    return ATP_p,M,OXY,W