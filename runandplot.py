import numpy as np
import gp1run_sim as gp1run_sim

jojo_best_param = {'M_0': 20, 
                     'OXY_0': 0.21, 
                     'ORGANOID_VOLUME': 2.5446900494077325e-07, 
                     'CELLDENSITY': 482000000000.0, 
                     'myu_glucose': 2e-16,
                     'myu_oxygen': np.float64(8.551814081969193e-16),
                     'myu_waste': np.float64(4.953849454424212), 
                     'k_m_m': 0.2, 'k_m_o': 0.2, 'k_m_i': np.float64(0.18080728982975705),
                     'yield_aerobic': np.float64(0.457824547380252), 
                     'myu_fixed_costs': np.float64(0.05565625181479293), 
                     'myu_activity_costs': np.float64(0.06882405336439258)}

name = 'jojo_april'

dt = 1 #min
total_time =500#min
steps = int(total_time/dt)
Volume = 7.0  * 1e-6
startpoint = 60
endpoint = 320

gp1run_sim.run_and_plot(name,steps,dt,total_time,Volume,jojo_best_param,)




