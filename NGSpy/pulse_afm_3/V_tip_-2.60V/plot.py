# %%
import matplotlib.pyplot as plt
import numpy as np

# path = "/Users/m_ohashi/Projects/charge-ring/NGSpy/outputs/main_sweep/Vtip-8:0:0.5_R40.0_H4.5/V_tip_-2.50V/line_profile_horizontal_2.txt"
path = "/Users/m_ohashi/Projects/charge-ring/NGSpy/outputs/pulse_afm/Vtip-8:0:0.2_R40_H4.25/V_tip_-2.60V/line_profile_horizontal_2.txt"
# path = "line_profile_horizontal_2.txt"
d = np.loadtxt(path, comments="#")
r = d[:, 0]  # nm
p = d[:, 1] * 1e3 # mV
p = p - p[-1] - 15
plt.plot(r, -p, "r-")
rlist = [30, 40, 50, 60]
for rval in rlist:
    plt.axvline(rval, color="k", linestyle="--")
    plt.axhline(-p[np.abs(r - rval).argmin()], color="k", linestyle="--")
plt.xlabel("r / nm")
plt.ylabel("Electron Potential / emV")
plt.xlim(0, 100)
plt.grid()
plt.show()

# %%
