from SALib.sample import saltelli
from SALib.analyze import sobol
import numpy as np

# Define your parameter ranges
problem = {
    'num_vars': 3,
    'names': ['param_a', 'param_b', 'param_c'],
    'bounds': [[0.1, 1.0],   # range for param_a
               [10, 100],    # range for param_b
               [0.5, 2.0]]   # range for param_c
}

# Generate samples (~1000-10000 model runs needed)
param_values = saltelli.sample(problem, N=512)

# Run your model for each sample
outputs = np.array([your_model(p) for p in param_values])

# Analyze
Si = sobol.analyze(problem, outputs)
print(Si['S1'])   # first-order indices
print(Si['ST'])   # total-order indices