"""Maxwell応力テンソルによる探針z方向力の計算スクリプト

2D軸対称FEMのポテンシャル解 (u_dimless.npy) を用いて、
Maxwell応力テンソルから AFM 探針に働く力のz成分を計算する。

Usage:
    python maxwell_force.py <out_dir> [--V_tip_range min:max]
"""

import argparse
import json
import os

import ngsolve as ng
import numpy as np
import scipy.constants as const

from main_fast import GeometricParameters, PhysicalParameters, create_mesh
from post_fast import find_vtip_subdirs


def calculate_maxwell_force_z(msh, fes, u_dimless, V_c: float) -> float:
    """Maxwell応力テンソルによる探針z方向力の計算

    一般形MST公式（導体でなくても正しい）を使用:
        F_z = 2π ε₀ V_c² ∫_tip [-∂u/∂z·(∇u·n) + ½|∇u|²·n_z] · r · ds

    ここで n は NGSolve の specialcf.normal(2)（真空→導体方向）。
    n_out = -n なので、符号反転が被積分関数に含まれている。

    注意: ng.grad(u) は BND 積分コンテキストでは正しく評価されない
    （domain 0 との境界で gradient が 0 を返す）ため、
    gradient 成分を H1 GridFunction に投影してから境界積分を行う。

    Args:
        msh: NGSolve mesh
        fes: H1 finite element space
        u_dimless: GridFunction（無次元ポテンシャル）
        V_c: 特性電圧 [V]（= kT/e）

    Returns:
        F_z: 探針に働くz方向の力 [N]（負=引力、試料方向）
    """
    # ng.grad(u) を H1 空間に投影（BND積分で正しく評価されるようにする）
    grad_r_gf = ng.GridFunction(fes, name="grad_r")
    grad_z_gf = ng.GridFunction(fes, name="grad_z")
    grad_r_gf.Set(ng.grad(u_dimless)[0])
    grad_z_gf.Set(ng.grad(u_dimless)[1])

    r = ng.x  # 無次元半径座標
    n = ng.specialcf.normal(2)  # NGSolve法線（真空→導体方向 = -n_out）

    # MST被積分関数: T_zj * n_out_j (n_out = -n)
    # = -[grad_u_z · (grad_u · n) - ½ |grad_u|² · n_z]
    gu_dot_n = grad_r_gf * n[0] + grad_z_gf * n[1]
    gu_sq = grad_r_gf**2 + grad_z_gf**2

    integrand = -(grad_z_gf * gu_dot_n - 0.5 * gu_sq * n[1]) * r

    F_z = 2 * np.pi * const.epsilon_0 * V_c**2 * ng.Integrate(
        integrand, msh, ng.BND, definedon=msh.Boundaries("tip")
    )
    return F_z


def main():
    parser = argparse.ArgumentParser(
        description="Maxwell応力テンソルによる探針z方向力の計算"
    )
    parser.add_argument("out_dir", type=str, help="Output directory")
    parser.add_argument(
        "--V_tip_range",
        type=str,
        default=None,
        help="V_tip range to process (min:max)",
    )
    args, unknown = parser.parse_known_args()
    if unknown:
        raise ValueError(f"Unknown arguments: {unknown}")
    out_dir = args.out_dir

    print(f"Computing Maxwell stress tensor force from {out_dir}...")
    if not os.path.exists(out_dir):
        raise FileNotFoundError(f"Output directory {out_dir} does not exist.")

    # Load global parameters
    params_file = os.path.join(out_dir, "parameters.json")
    if not os.path.exists(params_file):
        raise FileNotFoundError(f"No parameters.json found in {out_dir}")

    with open(params_file, "r") as f:
        params = json.load(f)

    geom_params = GeometricParameters(**params["geometric"])

    # Find V_tip subdirectories
    vtip_dirs = find_vtip_subdirs(out_dir, V_tip_range=args.V_tip_range)
    if not vtip_dirs:
        raise FileNotFoundError(f"No V_tip subdirectories found in {out_dir}")

    print(f"Found {len(vtip_dirs)} V_tip directories:")
    for subdir, V_tip in vtip_dirs:
        print(f"  - {os.path.basename(subdir)} (V_tip = {V_tip:+.3f} V)")

    # Get V_c from metadata.json (stored in parent out_dir)
    metadata_path = os.path.join(out_dir, "metadata.json")
    if not os.path.exists(metadata_path):
        # Fallback: try first subdirectory
        metadata_path = os.path.join(vtip_dirs[0][0], "metadata.json")
    with open(metadata_path, "r") as f:
        metadata = json.load(f)
    V_c = metadata["V_c"]

    # Create mesh once (shared by all V_tip)
    print("\nCreating mesh (once for all V_tip)...")
    msh = create_mesh(geom_params)
    fes = ng.H1(msh, order=1)
    print(f"Mesh created: {fes.ndof} DOFs")

    # Process each V_tip
    force_data = []  # (V_tip, F_z)

    print(f"\n{'V_tip [V]':>12s}  {'F_z [N]':>14s}  {'F_z [nN]':>12s}")
    print("-" * 44)

    for subdir, V_tip in vtip_dirs:
        u_dimless_path = os.path.join(subdir, "u_dimless.npy")
        if not os.path.isfile(u_dimless_path):
            print(f"  WARNING: No u_dimless.npy in {subdir}, skipping.")
            continue

        u_vec = np.load(u_dimless_path)
        if u_vec.size != fes.ndof:
            print(
                f"  WARNING: DOF mismatch in {subdir} "
                f"(saved={u_vec.size}, current={fes.ndof}), skipping."
            )
            continue

        u_dimless = ng.GridFunction(fes, name="potential_dimless")
        u_dimless.vec.FV().NumPy()[:] = u_vec

        F_z = calculate_maxwell_force_z(msh, fes, u_dimless, V_c)
        force_data.append((V_tip, F_z))
        print(f"{V_tip:>+12.3f}  {F_z:>14.6e}  {F_z * 1e9:>12.4f}")

    # Save results
    if force_data:
        output_file = os.path.join(out_dir, "maxwell_force_z.txt")
        force_array = np.array(force_data)
        np.savetxt(
            output_file,
            force_array,
            header="V_tip[V] F_z[N]",
            fmt=["%+.2f", "%.6e"],
            comments="# ",
        )
        print(f"\nSaved force data to {output_file}")
    else:
        print("\nNo force data computed.")

    print("\nDone.")


if __name__ == "__main__":
    main()
