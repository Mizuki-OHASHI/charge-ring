"""Compute Maxwell forces for all sweep results and produce summary."""
import os
import json

import numpy as np
import ngsolve as ng

from main_fast import GeometricParameters, create_mesh
from maxwell_force import calculate_maxwell_force_z

BASEDIR = os.path.dirname(os.path.abspath(__file__))
OUTROOT = os.path.join(BASEDIR, "out_point_charge")
HEIGHTS = list(range(2, 11))
CASES = ["nopc", "electron", "hole"]

results = {}  # (case, h) -> F_z

for case in CASES:
    for h in HEIGHTS:
        out_dir = os.path.join(OUTROOT, f"{case}_h{h:02d}")
        params_file = os.path.join(out_dir, "parameters.json")
        meta_file = os.path.join(out_dir, "metadata.json")

        with open(params_file) as f:
            params = json.load(f)
        with open(meta_file) as f:
            meta = json.load(f)

        geom = GeometricParameters(**params["geometric"])
        V_c = meta["V_c"]

        msh = create_mesh(geom)
        fes = ng.H1(msh, order=1)

        u_path = os.path.join(out_dir, "V_tip_-2.60V", "u_dimless.npy")
        u_vec = np.load(u_path)
        u = ng.GridFunction(fes, name="u")
        u.vec.FV().NumPy()[:] = u_vec

        F_z = calculate_maxwell_force_z(msh, fes, u, V_c)
        results[(case, h)] = F_z
        print(f"  {case} h={h}nm: F_z = {F_z:.6e} N ({F_z*1e9:.4f} nN)")

# Summary table
print("\n" + "=" * 80)
print(f"{'h [nm]':>8s}  {'F_nopc [nN]':>12s}  {'F_elec [nN]':>12s}  {'F_hole [nN]':>12s}  {'dF_elec [pN]':>13s}  {'dF_hole [pN]':>13s}")
print("-" * 80)

summary_data = []
for h in HEIGHTS:
    f_nopc = results[("nopc", h)]
    f_elec = results[("electron", h)]
    f_hole = results[("hole", h)]
    df_elec = (f_elec - f_nopc) * 1e12  # pN
    df_hole = (f_hole - f_nopc) * 1e12  # pN
    print(f"{h:>8d}  {f_nopc*1e9:>12.4f}  {f_elec*1e9:>12.4f}  {f_hole*1e9:>12.4f}  {df_elec:>+13.2f}  {df_hole:>+13.2f}")
    summary_data.append([h, f_nopc, f_elec, f_hole, df_elec*1e-12, df_hole*1e-12])

# Save to file
summary_array = np.array(summary_data)
out_file = os.path.join(OUTROOT, "force_summary.txt")
np.savetxt(
    out_file, summary_array,
    header="h_nm F_nopc[N] F_electron[N] F_hole[N] dF_electron[N] dF_hole[N]",
    fmt=["%.0f", "%.6e", "%.6e", "%.6e", "%.6e", "%.6e"],
    comments="# ",
)
print(f"\nSaved to {out_file}")
