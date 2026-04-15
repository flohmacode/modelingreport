import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats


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


def bayes_initial_states():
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
    myu_waste_d = stats.norm(loc= 26,scale = 5)

    #km_m
    km_m_d = stats.norm(loc= 0.3,scale= 0.02)
    #km_o
    km_o_d = stats.norm(loc= 0.2,scale = 0.02)
    #km_inhibition
    km_w_d = stats.norm(loc= 0.2,scale = 0.02)


    #yield
    aerobic_yield = stats.norm(loc = 0.6,scale = 0.3)
    #myu_fixed_cost
    fixed_cost = 0.07
    myu_fixed_costs_d= stats.norm(loc =fixed_cost,scale = fixed_cost*0.2)
    #myu_activity_cost
    activity_cost = 0.07
    myu_activity_costs = stats.norm(loc =fixed_cost,scale = fixed_cost*0.2)

    return {"medium":medium_d,
            "oxygen":oxygen_d,
            "organoid_volume":total_organoid_volume,
            "celldensity":cell_density_d,
            "myu_glucose":myu_glucose_consumption_d,
            "myu_oxygen":myu_oxygen_consumption_d,
            "myu_waste":myu_waste_d,
            "k_m_m":km_m_d,
            "k_m_o":km_o_d,
            "k_m_i":km_w_d,
            "aerobic_yield":aerobic_yield,
            "myu_fixed_costs":myu_fixed_costs_d,
            "myu_activity_costs":myu_activity_costs}

# connecting percentages to realworld values