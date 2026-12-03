"""
PS4, Question 2
"""

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.sandbox.regression.gmm import GMM

# ---------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------
df = pd.read_excel("ccapm.xlsx", header=None, names=["cratio", "rrate", "e"])

# Instruments dated t: the previous row's values
df["cratio_lag"] = df["cratio"].shift(1)   # c_t / c_{t-1}
df["rrate_lag"] = df["rrate"].shift(1)     # R_t
df["e_lag"] = df["e"].shift(1)             # e_t
df = df.dropna().reset_index(drop=True)    # first row has no lag

exog = df[["cratio", "rrate"]].to_numpy()  # c_{t+1}/c_t and R_{t+1}
instrument = np.column_stack([np.ones(len(df)),
                              df[["cratio_lag", "rrate_lag", "e_lag"]].to_numpy()])
endog = np.zeros(len(df))                  # required by GMM, not used


# ---------------------------------------------------------------------
# Moment conditions
# ---------------------------------------------------------------------
class CCAPMGMM(GMM):
    def __init__(self, *args, **kwds):
        kwds.setdefault("k_moms", 4)
        kwds.setdefault("k_params", 2)
        super().__init__(*args, **kwds)

    def momcond(self, params):
        beta, gamma = params
        err = beta * self.exog[:, 0] ** (-gamma) * self.exog[:, 1] - 1
        return self.instrument * err[:, None]


model = CCAPMGMM(endog, exog, instrument)
start = np.array([1.0, 1.0]) #beta=1 and gamma =1 as starting values

# ---------------------------------------------------------------------
# (a) statsmodels default GMM
# ---------------------------------------------------------------------
res_a = model.fit(start_params=start, optim_args={"disp": 0})
print("(a) Default GMM")
print(res_a.summary(yname="Euler eq.", xname=["beta", "gamma"]))

# ---------------------------------------------------------------------
# (b) Newey-West HAC weight matrix, truncation lag 5 
# ---------------------------------------------------------------------
res_b = model.fit(start_params=start, weights_method="hac", wargs={"maxlag": 5},
                  optim_args={"disp": 0})
print("\n(b) GMM with Newey-West HAC weight matrix, lag 5")
print(res_b.summary(yname="Euler eq.", xname=["beta", "gamma"]))

# ---------------------------------------------------------------------
# (c) Test H0: beta = 0.98 at the 5% level, using the setting in (b)
# ---------------------------------------------------------------------
beta_hat, se_beta = res_b.params[0], res_b.bse[0]
t_stat = (beta_hat - 0.98) / se_beta
crit = stats.norm.ppf(0.975)   # two-sided 5% critical value = 1.96
print("\n(c) H0: beta = 0.98")
print(f"beta_hat = {beta_hat:.4f}, se = {se_beta:.4f}")
print(f"|t| = {abs(t_stat):.3f}, critical value = {crit:.3f}")
print("Reject H0 at 5%" if abs(t_stat) > crit else "Do not reject H0 at 5%")
