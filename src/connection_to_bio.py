import numpy as np
import matplotlib.pyplot as plt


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


phi_oxygen,phi_media = get_rates()

print('oxy_consumptionrate',phi_oxygen)
print('media_consumptionrate',phi_media)



# connecting percentages to realworld values