import numpy as np
import matplotlib.pyplot as plt
import src.connection_to_bio as biocon

def run_bayes_simulation(steps,dt,Volume_L):

    p = biocon.bayes_initial_states()
    #Sampling Values
    M_0 = p["medium"].rvs()
    OXY_0 = p["oxygen"].rvs()
    ORGANOID_VOLUME = p["organoid_volume"].rvs()
    CELLDENSITY = p["celldensity"].rvs()
    myu_glucose = p["myu_glucose"].rvs()
    myu_oxygen = p["myu_oxygen"].rvs()
    myu_waste = p["myu_waste"].rvs()
    k_m_m = p["k_m_m"].rvs()
    k_m_o = p["k_m_o"].rvs()
    k_m_i = p["k_m_i"].rvs()
    yield_aerobic = p["aerobic_yield"].rvs()
    myu_fixed_costs = p["myu_fixed_costs"].rvs()
    myu_activity_costs = p["myu_activity_costs"].rvs()

    print(M_0)
    print(OXY_0)
    print(ORGANOID_VOLUME)
    print(CELLDENSITY)
    print(myu_glucose)
    print(myu_oxygen)
    print(myu_waste)
    print(k_m_m)
    print(k_m_o)
    print(k_m_i)
    print(yield_aerobic)
    print(myu_fixed_costs)
    print(myu_activity_costs)

    # --- 2. Initial States ---
    # We start with 100% health, 2.5mL medium, and 0 waste.
    M = np.zeros(steps);  M[0] = M_0 # mM;
    W = np.zeros(steps);  W[0] = 0.0
    OXY = np.zeros(steps);  OXY[0] = OXY_0 # mM
    ATP_p = np.zeros(steps); ATP_p[0] = 0.9

    # volume_organoid =  4/3 * np.pi* (3/2)**3 *1e-9 # mm³ → m³
    # number_of_organoids = 18

    X = np.zeros(steps);   X[0] = ORGANOID_VOLUME # Biomass (Cell Viability)

    Volume_L =Volume_L# Volume of the Experimental Setup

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


def plot_sim_results(ATP_p,M,OXY,W):


    datapoints =np.load('./processed_data/beta_atp.npy')
    normed_datapoints = datapoints/datapoints[0]

    timeaxis_exp = np.load('./processed_data/time_axis.npy')
    print(len(normed_datapoints))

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
    axs[1, 0].set_ylim(0,25)

    # 4. Waste Plot
    axs[1, 1].plot(time_axis, W, color="red", linestyle='--', label="Waste")
    axs[1, 1].set_ylabel("Accumulation")
    axs[1, 1].set_xlabel("Time (min)")
    axs[1, 1].set_title("Metabolic Waste")
    axs[1, 1].grid(True)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Adjust layout to make room for title
    plt.show()

#parameters simulation
dt = 1 #min
total_time =700#min
steps = int(total_time/dt)

Volume = 7.0  * 1e-6

A,M,O,W = run_bayes_simulation(steps,dt,Volume)

plot_sim_results(A,M,O,W)