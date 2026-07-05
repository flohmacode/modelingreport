import numpy as np
from abc_sampling import run_abc ,run_abc_mcmc
import models.organoid_sim_linear as mosl
import models.organoid_sim_waste as mosw
import models.organoid_sim_atp as mosatp

import pandas as pd
import seaborn as sns
import src.connection_to_bio as ctb
import matplotlib.pyplot as plt

dt = 1 #min
total_time =700 #min
steps = int(total_time/dt)
Volume = 7.0  * 1e-6


accepted = run_abc_mcmc(
    name='your_experiment_name',
    steps=100,
    dt=0.1,
    Volume_L=0.001,
    model='waste',       # or 'linear' / 'atp_cost'
    n_samples=200,       # samples you actually want to keep
    burnin=100,          # thrown away at the start
)