import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
import src.helper as helper
import seaborn as sns
import pandas as pd



def real_biological_system():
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

    for t in range(1, steps):
        # STEP A: Normalization (0.0 to 1.0 scale)

        M_ratio = M[t-1] / (Km_m_bio+ M[t-1])       #Michealis- Menten Curve
        OXY_ratio = OXY[t-1] / (Km_o_bio+OXY[t-1])
        #aerobic = M_ratio * OXY_ratio * (1-inhibition(W[t-1])) * (1-ATP_p[t-1]/(0.2+ATP_p[t-1]))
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


    datapoints =np.load('./processed_data/beta_atp.npy')
    normed_datapoints = datapoints/datapoints[0]

    timeaxis_exp = np.load('./processed_data/time_axis.npy')

    time_exp = 60 + np.arange(len(normed_datapoints)) * 8

    time_axis = np.linspace(0, total_time, steps)
    # Create a figure with 2 rows and 2 columns
    fig, axs = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    fig.suptitle("Organoid Biological Simulation", fontsize=16)

    # # 1. ATP Plot (The MRS Peak Scale)
    # axs[0, 0].plot(time_axis, ATP_p, color="green", label="ATP (MRS Peak)")
    # axs[0, 0].scatter(time_exp,normed_datapoints,label = 'real data')
    # # If you want to overlay the real data:
    # #axs[0, 0].scatter(timeaxis_exp, datapoints, color="darkgreen", s=10, label="Real MRS Data")
    # axs[0, 0].set_ylabel("Peak Height (Unitless)")
    # axs[0, 0].set_title("ATP Levels")
    # axs[0, 0].legend()
    # axs[0, 0].grid(True)

    # # 2. Oxygen Plot (0-1 or Concentration Scale)
    # axs[0, 1].plot(time_axis, OXY, color="purple", linestyle='--', label="Oxygen")
    # axs[0, 1].set_ylabel("Relative Level")
    # axs[0, 1].set_title("Oxygen Saturation")
    # axs[0, 1].grid(True)
    # axs[0, 1].set_ylim(0,0.25)


    # # 3. Medium/Nutrients Plot
    # axs[1, 0].plot(time_axis, M, color="blue", linestyle=':', linewidth=2, label="Medium")
    # axs[1, 0].set_ylabel("Relative Level")
    # axs[1, 0].set_xlabel("Time (min)")
    # axs[1, 0].set_title("Nutrient Availability")
    # axs[1, 0].grid(True)
    # axs[1, 0].set_ylim(0,20)

    # # 4. Waste Plot
    # axs[1, 1].plot(time_axis, W, color="red", linestyle='--', label="Waste")
    # axs[1, 1].set_ylabel("Accumulation")
    # axs[1, 1].set_xlabel("Time (min)")
    # axs[1, 1].set_title("Metabolic Waste")
    # axs[1, 1].grid(True)

    # plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Adjust layout to make room for title
    # plt.show()

def get_rates():
    # Constants from McMurtrey (2016)
    # Diffusion coefficient (D) in tissue or hydrogel
    # Typical range is 1e-10 to 2.5e-9 m^2/s [cite: 57]
    # Small molecules like oxygen are typically closer to 1e-9 m^2/s,
    # while glucose is closer to 1e-10 m^2/s 
    diffusion_constant_oxygen = 1e-9  # m^2/s
    diffusion_constant_glucose = 1e-10 # m^2/s

    # Initial Concentration (Co) in media
    # Reported as 0.20 to 0.22 mM for oxygen [cite: 57, 60]
    concentration_oxygen_media = 0.22  # mM (or mol/m^3)
    # Typically 5 to 20 mM for glucose in organoid media [cite: 57, 189]
    concentration_glucose_media = 10.0  # mM (standard value used in paper models)

    # Metabolic consumption rate per cell (m)
    # Average neuron: 7.7e-16 mol/(cell*s) [cite: 483]
    oxygen_consumption = 7.7e-16  # mol/cell*s
    # Cortical neuron: ~2.0e-16 mol/(cell*s); Cerebellar: ~1.0e-17 mol/(cell*s) 
    glucose_consumption = 2.0e-16 # mol/cell*s 

    # Cell Density (rho)
    # The paper mentions organoid cell density calculation [cite: 353]
    # Note: Ensure units are consistent (cells/L or cells/m^3)
    cell_density = 4.82e11  # cells/m^3 (example density)

    # Tissue-level consumption rate (phi)
    # Calculated as consumption_per_cell * cell_density [cite: 479]
    phi_oxygen = oxygen_consumption * cell_density # units: mol/(m^3 * s)

    phi_media = glucose_consumption * cell_density

    return phi_media,phi_oxygen

def bayes_of_rates():
    '''function that returns probability distributions of values according
     to literature'''
    pass 

def bayes_prior():
    #medium
    #Paper says medium has concentrations from 5-20mM
    medium_d = stats.norm(loc= 12.5,scale = 3)

    #oxygenconcentration of 0.20-0.22mM
    oxygen_d = stats.norm(loc = 0.21,scale = 0.01)
    #orgnaoid_volume
    volume_organoid =  4/3 * np.pi* (3/2)**3 *1e-9 # mm³ → m³
    number_of_organoids = 18
    total_volume = volume_organoid*number_of_organoids
    total_organoid_volume = stats.norm(loc= total_volume,scale = total_volume*0.2)

    #cell densitiy
    cell_density = 4.82e11  # cells/m^3 (example density)
    cell_density_d = stats.norm(loc = cell_density,scale = cell_density*0.15)
    #myu medium
    glucose_consumption = 2.0e-16 # mol/cell*s 
    myu_glucose_consumption_d = stats.norm(loc= glucose_consumption,scale = glucose_consumption*0.2)
    #myu oxygen
    oxygen_consumption = 7.7e-16  # mol/cell*s
    myu_oxygen_consumption_d = stats.norm(loc= oxygen_consumption,scale= oxygen_consumption*0.2)
    #myu_waste 
    #myu_waste_d = stats.norm(loc= 26,scale = 10)
    myu_waste_d = stats.uniform(loc=0, scale=60)  # samples 0 to 60

    #km_m
    km_m_d = stats.norm(loc= 0.3,scale= 0.02)
    #km_o
    km_o_d = stats.norm(loc= 0.2,scale = 0.02)
    #km_inhibition
    km_w_d = stats.norm(loc= 0.2,scale = 0.02)


    #yield
    aerobic_yield = stats.norm(loc = 0.6,scale = 0.3)
    #aerobic_yield = stats.beta(a=3, b=2)
    #myu_fixed_cost
    fixed_cost = 0.07
    myu_fixed_costs_d= stats.norm(loc =fixed_cost,scale = fixed_cost*0.2)
    #myu_activity_cost
    activity_cost = 0.07
    myu_activity_costs = stats.norm(loc =fixed_cost,scale = fixed_cost*0.2)


    return {"M_0":medium_d,
            "OXY_0":oxygen_d,
            "ORGANOID_VOLUME":total_organoid_volume,
            "CELLDENSITY":cell_density_d,
            "myu_glucose":myu_glucose_consumption_d,
            "myu_oxygen":myu_oxygen_consumption_d,
            "myu_waste":myu_waste_d,
            "k_m_m":km_m_d,
            "k_m_o":km_o_d,
            "k_m_i":km_w_d,
            "yield_aerobic":aerobic_yield,
            "myu_fixed_costs":myu_fixed_costs_d,
            "myu_activity_costs":myu_activity_costs}
# connecting percentages to realworld values
def prior_KOH():
    priors = bayes_prior()
    # --- NEW: DISCREPANCY HYPERPARAMETERS (The "Patch") ---

    # 1. GP Variance (sigma_sq_delta): How much can the model be "off"?
    # Since your data is normed (likely 0 to 1), an error of 0.1 is 10%.
    # We use a Half-Normal or a Gamma to keep it positive.
    priors["gp_sigma_sq"] = stats.halfnorm(loc=0, scale=0.03)

    # 2. GP Length-scale (ell_delta): How "smooth" is the model error?
    # Your total_time is 500 min. 
    # If the error is a slow drift, ell should be large (e.g., 100-200).
    # If the error is fast oscillations, ell should be small (e.g., 10-30).
    # A Gamma distribution is great here because it avoids zero.
    priors["gp_lengthscale"] = stats.gamma(a=5, loc=0, scale=20) # Mean around 100

    # 3. Observation Noise (sigma_sq_epsilon): Pure measurement jitter.
    # Even after the model and the GP "patch," there's always a bit of white noise.
    priors["sigma_noise"] = stats.halfnorm(loc=0, scale=0.02)

    return priors

def run_bayes_simulation(steps,dt,Volume_L):

    p = bayes_prior()
    #Sampling Values
    M_0 = p["M_0"].rvs()
    OXY_0 = p["OXY_0"].rvs()
    ORGANOID_VOLUME = p["ORGANOID_VOLUME"].rvs()
    CELLDENSITY = p["CELLDENSITY"].rvs()
    myu_glucose = p["myu_glucose"].rvs()
    myu_oxygen = p["myu_oxygen"].rvs()
    myu_waste = p["myu_waste"].rvs()
    k_m_m = p["k_m_m"].rvs()
    k_m_o = p["k_m_o"].rvs()
    k_m_i = p["k_m_i"].rvs()
    yield_aerobic = p["yield_aerobic"].rvs()
    myu_fixed_costs = p["myu_fixed_costs"].rvs()
    myu_activity_costs = p["myu_activity_costs"].rvs()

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

    return ATP_p,M,OXY,W,params

def run_organoid_simulation(steps,dt,Volume_L,params):
    M_0 = params['M_0']
    OXY_0 = params['OXY_0']
    ORGANOID_VOLUME= params['ORGANOID_VOLUME']
    CELLDENSITY = params['CELLDENSITY']
    myu_glucose = params['myu_glucose']
    myu_oxygen = params['myu_oxygen']
    myu_waste= params['myu_waste']
    k_m_m = params['k_m_m']
    k_m_o = params['k_m_o']
    k_m_i = params['k_m_i']
    yield_aerobic = params['yield_aerobic']
    myu_fixed_costs = params['myu_fixed_costs']
    myu_activity_costs = params['myu_activity_costs']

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

    return ATP_p,M,OXY,W,params

def simulation_sensitivity_organoids(steps,dt,Volume_L,params):#


    # M_0 = params['M_0']
    # OXY_0 = params['OXY_0']
    # ORGANOID_VOLUME= params['ORGANOID_VOLUME']
    # CELLDENSITY = params['CELLDENSITY']
    # myu_glucose = params['myu_glucose']
    # myu_oxygen = params['myu_oxygen']
    # myu_waste= params['myu_waste']
    # k_m_m = params['k_m_m']
    # k_m_o = params['k_m_o']
    # k_m_i = params['k_m_i']
    # yield_aerobic = params['yield_aerobic']
    # myu_fixed_costs = params['myu_fixed_costs']
    # myu_activity_costs = params['myu_activity_costs']

    M_0               = params[0]
    OXY_0             = params[1]
    ORGANOID_VOLUME   = params[2]
    CELLDENSITY       = params[3]
    myu_glucose       = params[4]
    myu_oxygen        = params[5]
    myu_waste         = params[6]
    k_m_m             = params[7]
    k_m_o             = params[8]
    k_m_i             = params[9]
    yield_aerobic     = 0.6
    myu_fixed_costs   = params[10]
    myu_activity_costs = params[11]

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

def run_organoid_gp_red_param(steps,dt,Volume_L,params):
    M_0 = 20
    OXY_0 = 0.2
    ORGANOID_VOLUME= 4/3 * np.pi* (3/2)**3 *1e-9 *18
    CELLDENSITY = 4.82e11
    myu_glucose = 2.4237709911629483e-16
    myu_oxygen = 8.119385119778256e-16
    myu_waste= 28.467431983389147
    k_m_m = 0.2
    k_m_o = 0.3
    k_m_i = params['k_m_i']
    yield_aerobic = params['yield_aerobic']
    myu_fixed_costs = params['myu_fixed_costs']
    myu_activity_costs = 0.077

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

    return ATP_p,M,OXY,W,params

def analyze_and_plot_koh1(accepted_samples):
    """
    Handles threshold analysis, posterior distributions, and 
    generates the final corrected predictive plots.
    """

    p = prior_KOH()
    best_parameter = accepted_samples[0]
    # Convert list of dicts to a DataFrame
    df = pd.DataFrame(accepted_samples)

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
        priors = prior_KOH()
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

def analyze_and_plot_koh2(accepted_samples, time_exp, normed_datapoints, steps, dt, Volume_L):
    # time_exp = time_exp[0:3]
    # normed_datapoints = normed_datapoints[0:3]
    
    time_sim = np.arange(steps)
    num_samples = len(accepted_samples)
    
    print(f"\n=== Processing {num_samples} Accepted KOH Samples ===")

    # -----------------------------------------------------------------
    # PART 1: THRESHOLD & SELECTION (Find the single best fitting sample)
    # -----------------------------------------------------------------
    best_sample = None
    max_log_lik = -np.inf
    
    all_pure_physics = []
    
    for sample in accepted_samples:
        # --- FIXED: Calling your local function directly ---
        ATP_p, _, _, _, _ = run_organoid_simulation(steps, dt, Volume_L, sample)
        all_pure_physics.append(ATP_p)
        
        # Extract values at observation points to calculate residuals
        ATP_model_at_obs = np.interp(time_exp, time_sim, ATP_p)
        residuals = normed_datapoints - ATP_model_at_obs
        
        # Re-verify log-likelihood matrix math
        K_exp = helper.rbf_kernel(time_exp, time_exp, sample['gp_lengthscale'], sample['gp_sigma_sq'])
        Ky = K_exp + (sample['sigma_noise']**2) * np.eye(len(time_exp))
        
        log_lik = stats.multivariate_normal.logpdf(
            residuals, mean=np.zeros(len(residuals)), cov=Ky, allow_singular=True
        )
        
        if log_lik > max_log_lik:
            max_log_lik = log_lik
            best_sample = sample
    # -----------------------------------------------------------------
    # PART 3: GENERATE THE "CORRECTED" PREDICTIVE PLOT 
    # -----------------------------------------------------------------
    # We condition the GP on the residuals using the Best Sample configurations
    best_ATP_pure, _, _, _, _ = run_organoid_simulation(steps, dt, Volume_L, best_sample)
    best_at_obs = np.interp(time_exp, time_sim, best_ATP_pure)
    best_residuals = normed_datapoints - best_at_obs
    
    # 1. Covariance matrices needed for prediction across all 700 minutes
    l_opt = best_sample['gp_lengthscale']
    s_opt = best_sample['gp_sigma_sq']
    n_opt = best_sample['sigma_noise']

    print('gp_lengthscale',l_opt)
    print('gp_sigma_sq',s_opt)
    print('sigma_noise',n_opt)
    
    K_exp_exp = helper.rbf_kernel(time_exp, time_exp, l_opt, s_opt) + (n_opt**2) * np.eye(len(time_exp))
    K_sim_exp = helper.rbf_kernel(time_sim, time_exp, l_opt, s_opt)
    K_sim_sim = helper.rbf_kernel(time_sim, time_sim, l_opt, s_opt)
    
    # 2. Gaussian Process Conditioning Equations (Kraging / Mean Correction)
    # Mean correction = K_* * [K + sigma^2*I]^-1 * residuals
    gp_mean_correction = K_sim_exp @ np.linalg.solve(K_exp_exp, best_residuals)
    
    # Covariance correction = K_** - K_* * [K + sigma^2*I]^-1 * K_*^T
    gp_cov_corrected = K_sim_sim - K_sim_exp @ np.linalg.solve(K_exp_exp, K_sim_exp.T)
    gp_std_error = np.sqrt(np.maximum(1e-8, np.diag(gp_cov_corrected)))
    
    # 3. Combine pure physics with the statistical patch
    koh_corrected_curve = best_ATP_pure + gp_mean_correction
    
    # Plotting everything together
    plt.figure(figsize=(12, 6))
    
    # A. Real Data points
    plt.scatter(time_exp, normed_datapoints, color='black', zorder=5, label='Experimental Data (29 points)')
    
    # B. Pure Physics Curve (What the ODE states using the best calibrated biological parameters)
    plt.plot(time_sim, best_ATP_pure, color='red', linestyle='--', linewidth=2, label='Pure Physics Model (No GP)')
    
    # C. Corrected KOH Curve
    plt.plot(time_sim, koh_corrected_curve, color='blue', linewidth=2, label='Kennedy-O\'Hagan Corrected Curve')
    
    # D. 95% Bayesian Confidence Band
    plt.fill_between(
        time_sim, 
        koh_corrected_curve - 1.96 * gp_std_error, 
        koh_corrected_curve + 1.96 * gp_std_error, 
        color='lightblue', alpha=0.4, label='95% Uncertainty Interval'
    )
    
    plt.title("Organoid Calibration via Joint Inference (Kennedy & O'Hagan framework)", fontsize=14)
    plt.xlabel("Simulation Time (minutes)", fontsize=12)
    plt.ylabel("Normalized ATP Level", fontsize=12)
    plt.xlim(0, steps)
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.show()
