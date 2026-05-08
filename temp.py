def run_bayes_simulation(steps,dt,Volume_L):

    p = biocon.bayes_prior()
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
        
        dW =    myu_w  *aerobic
        dM =   -myu_m  *aerobic
        dOxy = -myu_o  *aerobic

        ATP_p[t] = max(0,ATP_p[t-1] + dATP_p * dt)
        W[t] = max(0,W[t-1]+ dW*dt)
        M[t] = max(0,M[t-1]+ dM*dt)
        OXY[t] = max(0,OXY[t-1]+ dOxy*dt)

    return ATP_p,M,OXY,W,params