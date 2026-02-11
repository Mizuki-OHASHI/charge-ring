from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

d = np.loadtxt("force_summary.txt")
# h_nm F_nopc[N] F_electron[N] F_hole[N] dF_electron[N] dF_hole[N]

fig, ax = plt.subplots()
ax.plot(d[:, 0], d[:, 5] * 1e12, "bo:", label="hole")
ax.plot(d[:, 0], d[:, 4] * 1e12, "ro--", label="electron")
ax.set_xlabel("tip-sample distance / nm")
ax.set_ylabel(r"$\Delta F$ / pN")
ax.legend(loc="best", frameon=False)
fig.tight_layout()
save_fig = Path(__file__).with_suffix(".png")
fig.savefig(save_fig, dpi=150)
print("save to {}".format(save_fig))
