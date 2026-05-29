import numpy as np
import matplotlib.pyplot as plt
import src.temporary_simplification as tempsim


leupoldparam = np.load('./parameters/leupold_feb_waste.npy',allow_pickle=True).item()
print(leupoldparam)
jojoparam = np.load('./parameters/jojo_april_waste.npy',allow_pickle=True).item()
print(jojoparam)



dt = 1 #min
total_time =700#min
steps = int(total_time/dt)
Volume = 7.0  * 1e-6

name1 = 'leupold_feb'
tempsim.run_and_plot(name1,steps,dt,total_time,Volume,leupoldparam)
name2 = 'jojo_april'
tempsim.run_and_plot(name2,steps,dt,total_time,Volume,jojoparam)

#cross
name1 = 'leupold_feb'
tempsim.run_and_plot(name1,steps,dt,total_time,Volume,jojoparam)
name2 = 'jojo_april'
tempsim.run_and_plot(name2,steps,dt,total_time,Volume,leupoldparam)

