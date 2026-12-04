import pandas as pd
import statsmodels.formula.api as smf

df = pd.read_csv("minwage.txt", sep="\t", na_values=".")

# Drop observations with missing wage, employment or managers (before or after)
df = df.dropna(subset=["wagest", "empft", "emppt", "nmgrs",
                       "wagest2", "empft2", "emppt2", "nmgrs2"])

# Full-time equivalent employment
df["fte"] = df["empft"] + df["nmgrs"] + 0.5 * df["emppt"]
df["fte2"] = df["empft2"] + df["nmgrs2"] + 0.5 * df["emppt2"]
df["dfte"] = df["fte2"] - df["fte"]
print("Observations:", len(df))

# (a) Diffs-in-diffs box
box = df.groupby("state")[["fte", "fte2"]].mean().T
box.columns = ["PA", "NJ"]
box.index = ["Before", "After"]
box["Diffs (NJ-PA)"] = box["NJ"] - box["PA"]
box.loc["Diffs (After-Before)"] = box.loc["After"] - box.loc["Before"]
print("\n(a)\n", box.round(3))

# (b) DD by regression
res_b = smf.ols("dfte ~ state", data=df).fit()
print("\n(b)\n", res_b.summary().tables[1])

# (c) Controlling for chain and ownership
res_c = smf.ols("dfte ~ state + C(chain) + own", data=df).fit()
print("\n(c)\n", res_c.summary().tables[1])

# (d) gap as in Card and Krueger
df["gap"] = 0.0
nj_low = (df["state"] == 1) & (df["wagest"] < 5.05)
df.loc[nj_low, "gap"] = (5.05 - df.loc[nj_low, "wagest"]) / df.loc[nj_low, "wagest"]
res_d = smf.ols("dfte ~ gap", data=df).fit()
mean_gap_nj = df.loc[df["state"] == 1, "gap"].mean()
print("\n(d)\n", res_d.summary().tables[1])
print("Mean gap (NJ):", round(mean_gap_nj, 4))
print("Mean gap (NJ) x coef on gap:", round(mean_gap_nj * res_d.params["gap"], 4))

# (e) gap + state + chain + ownership; test coefficient on state = 0
res_e = smf.ols("dfte ~ gap + state + C(chain) + own", data=df).fit()
print("\n(e)\n", res_e.summary().tables[1])
print("t-test state = 0:", res_e.t_test("state = 0"))
