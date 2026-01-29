"""
DOS モデル比較用コントローラ

Usage:
    python comparison_controller.py fem           # 全モデルのFEM実行
    python comparison_controller.py plot -4,-2,0,2,4  # 指定Vtipでのライン比較
"""

import json
import os
import sys
import multiprocessing as mp
from datetime import datetime, timedelta
from time import time

import matplotlib.pyplot as plt
import numpy as np

from main_fast_dos import main

# =============================================================================
# 設定
# =============================================================================
NUM_PROCESSES = 2
BASE_DIR = "DOS_comparison"

# DOS CSV ファイルパス
DOS_CSV_DIR = "/Users/m_ohashi/Projects/sugimoto-lab/mp_api/dos_csv"
DOS_CSV_PATHS = {
    "MP": f"{DOS_CSV_DIR}/carrier_vs_phi_mp.csv",
    "QE": f"{DOS_CSV_DIR}/carrier_vs_phi_qe.csv",
    "AFLOW": f"{DOS_CSV_DIR}/carrier_vs_phi_aflow.csv",
}

# 物性値 (job_controller.py から)
BASE_PARAMS = {
    "tip_radius": 40.0,
    "tip_height": 4.0,
    "l_sio2": 5.0,
    "Nd": 1e16,
    "sigma_s": 1e12,
    "T": 300.0,
    "plot_fermi": False,
    "assume_full_ionization": False,
    "mesh_scale": 1.0,
    "maxerr": 1e-11,
    "point_charge": False,
    "silent": True,
    "Nc": 1.66e19,  # cm^-3
    "Nv": 3.3e19,   # cm^-3
}

# V_tip 範囲 (負と正を分けて実行)
V_TIP_RANGES = ["-8:0:0.2", "0:8:0.2"]

# モデル定義 (5モデル × 2範囲 = 10ジョブ)
# Feenstra (放物線近似) + Feenstra (計算値Nc/Nv) + 3種類のDOS
MODELS = {
    "Feenstra": {
        "model": "Feenstra",
        "assume_full_ionization": False,
        "dos_csv": None,
    },
    "Feenstra_calc": {
        "model": "Feenstra",
        "assume_full_ionization": False,
        "dos_csv": None,
        "Nc": 4.898e19,  # cm^-3 (AFLOW DOS から計算)
        "Nv": 9.306e19,  # cm^-3 (AFLOW DOS から計算)
    },
    "DOS_MP": {
        "model": "DOS",
        "assume_full_ionization": False,
        "dos_csv": DOS_CSV_PATHS["MP"],
    },
    "DOS_QE": {
        "model": "DOS",
        "assume_full_ionization": False,
        "dos_csv": DOS_CSV_PATHS["QE"],
    },
    "DOS_AFLOW": {
        "model": "DOS",
        "assume_full_ionization": False,
        "dos_csv": DOS_CSV_PATHS["AFLOW"],
    },
}

# 仕事関数補正 [V] (プロット時に適用)
WORK_FUNCTION_OFFSET = 0.6


# =============================================================================
# ユーティリティ関数
# =============================================================================
def get_output_dir(model_name: str) -> str:
    """モデルの出力ディレクトリを取得"""
    params_str = f"R{int(BASE_PARAMS['tip_radius'])}_H{int(BASE_PARAMS['tip_height'])}"
    return os.path.join(BASE_DIR, model_name, params_str)


def is_job_completed(out_dir: str, v_tip_range: str) -> bool:
    """ジョブが完了しているか確認

    Args:
        out_dir: Output directory
        v_tip_range: V_tip range string (e.g., "-8:0:0.2")
    """
    if not os.path.isdir(out_dir):
        return False

    # Parse V_tip range to get expected values
    from main_fast_dos import parse_range_input
    try:
        expected_vtips = parse_range_input(v_tip_range)
    except Exception:
        return False

    # Check if all expected V_tip directories exist
    for v_tip in expected_vtips:
        v_tip_dir = os.path.join(out_dir, f"V_tip_{v_tip:+.2f}V")
        if not os.path.isdir(v_tip_dir):
            return False

    return True


def run_single_job(args):
    """単一ジョブを実行"""
    try:
        main(args)
        return True, args["out_dir"]
    except Exception as e:
        return False, f"{args['out_dir']}: {str(e)}"


def build_args_list() -> list[dict]:
    """全モデル・全V_tip範囲のジョブリストを作成"""
    args_list = []

    for model_name, model_config in MODELS.items():
        out_dir = get_output_dir(model_name)

        for v_tip_range in V_TIP_RANGES:
            args = BASE_PARAMS.copy()
            args["V_tip"] = v_tip_range
            args["model"] = model_config["model"]
            args["assume_full_ionization"] = model_config["assume_full_ionization"]
            args["dos_csv"] = model_config["dos_csv"]
            args["out_dir"] = out_dir
            # Nc/Nv オーバーライド (Feenstra_calc 用)
            if "Nc" in model_config:
                args["Nc"] = model_config["Nc"]
            if "Nv" in model_config:
                args["Nv"] = model_config["Nv"]
            args_list.append(args)

    return args_list


def filter_incomplete_jobs(args_list: list[dict]) -> tuple[list[dict], int, int]:
    """完了済みジョブを除外"""
    incomplete = []
    completed_count = 0

    for args in args_list:
        out_dir = args["out_dir"]
        v_tip_range = args["V_tip"]
        if is_job_completed(out_dir, v_tip_range):
            completed_count += 1
        else:
            incomplete.append(args)

    return incomplete, completed_count, len(args_list)


# =============================================================================
# fem コマンド
# =============================================================================
def run_fem():
    """全モデルのFEMシミュレーションを実行"""
    args_list = build_args_list()
    total_original = len(args_list)

    # 未完了ジョブのみ抽出
    args_list, already_completed, _ = filter_incomplete_jobs(args_list)
    if already_completed > 0:
        print(f"[Resume] Skipping {already_completed}/{total_original} completed jobs")

    total_jobs = len(args_list)

    if total_jobs == 0:
        print("=" * 80)
        print("All jobs already completed.")
        print("=" * 80)
        return

    print("=" * 80)
    print("DOS Comparison Controller - FEM Simulation")
    print(f"Models: {', '.join(MODELS.keys())}")
    print(f"Jobs to run: {total_jobs}" + (f" (of {total_original} total)" if already_completed > 0 else ""))
    print(f"CPU cores: {NUM_PROCESSES} / {mp.cpu_count()}")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)

    start_time = time()
    completed = 0
    failed = 0
    failed_jobs = []

    with mp.Pool(processes=NUM_PROCESSES) as pool:
        for success, info in pool.imap_unordered(run_single_job, args_list):
            completed += 1
            if not success:
                failed += 1
                failed_jobs.append(info)

            elapsed_time = time() - start_time
            avg_time_per_job = elapsed_time / completed
            remaining_jobs = total_jobs - completed
            eta_seconds = avg_time_per_job * remaining_jobs
            eta_time = datetime.now() + timedelta(seconds=eta_seconds)

            progress_pct = (completed / total_jobs) * 100
            print(
                f"\rProgress: {completed}/{total_jobs} ({progress_pct:.1f}%) | "
                f"OK: {completed - failed} | Failed: {failed} | "
                f"Time: {datetime.now().strftime('%H:%M:%S')} | "
                f"Elapsed: {timedelta(seconds=int(elapsed_time))} | "
                f"ETA: {eta_time.strftime('%H:%M:%S')}",
                end="\n" if completed % 10 == 0 else "\r",
                flush=True,
            )

    print("\n" + "=" * 80)
    print("All jobs finished!")
    print(f"Ended: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total time: {timedelta(seconds=int(time() - start_time))}")
    print(f"OK: {total_jobs - failed} / Failed: {failed}")

    if failed_jobs:
        print("\nFailed jobs:")
        for job in failed_jobs:
            print(f"  - {job}")

    print("=" * 80)


# =============================================================================
# plot コマンド
# =============================================================================
def load_line_profile(out_dir: str, v_tip: float) -> tuple[np.ndarray, np.ndarray] | None:
    """ラインプロファイルを読み込み

    Returns:
        (r_nm, potential_V) or None if not found
    """
    v_tip_dir = os.path.join(out_dir, f"V_tip_{v_tip:+.2f}V")
    profile_path = os.path.join(v_tip_dir, "line_profile_horizontal_2.txt")

    if not os.path.isfile(profile_path):
        return None

    data = np.loadtxt(profile_path)
    r_nm = data[:, 0]
    potential_V = data[:, 1]
    return r_nm, potential_V


def run_plot(vtip_str: str, ncols: int = 2):
    """指定Vtipでのラインプロファイル比較プロット

    Args:
        vtip_str: カンマ区切りのVtip値 (例: "-4,-2,0,2,4")
        ncols: レジェンドの列数 (デフォルト: 2)
    """
    # Vtip リストをパース
    vtip_plot = [float(v.strip()) for v in vtip_str.split(",")]
    n_plots = len(vtip_plot)

    print("=" * 80)
    print("DOS Comparison Controller - Plot")
    print(f"V_tip values: {vtip_plot}")
    print(f"Work function offset: {WORK_FUNCTION_OFFSET} V")
    print(f"Legend ncols: {ncols}")
    print("=" * 80)

    # プロット作成 (4プロットの場合は2x2)
    if n_plots == 4:
        fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(12, 8))
        axes = axes.flatten()
    else:
        fig, axes = plt.subplots(nrows=n_plots, ncols=1, figsize=(10, 3 * n_plots), sharex=True)
        if n_plots == 1:
            axes = [axes]

    colors = {"Feenstra": "k", "Feenstra_calc": "0.5", "DOS_MP": "b", "DOS_QE": "g", "DOS_AFLOW": "r"}
    linestyles = {"Feenstra": "-", "Feenstra_calc": "--", "DOS_MP": "--", "DOS_QE": "-.", "DOS_AFLOW": ":"}
    labels = {"Feenstra": "Feenstra", "Feenstra_calc": "Feenstra (calc)", "DOS_MP": "Material Proj.", "DOS_QE": "Quantum Espresso", "DOS_AFLOW": "AFLOW"}

    for i, vtip in enumerate(vtip_plot):
        ax = axes[i]

        # 仕事関数補正: FEM結果は vtip - offset を使用
        vtip_fem = vtip - WORK_FUNCTION_OFFSET

        all_potentials = []
        for model_name in MODELS.keys():
            out_dir = get_output_dir(model_name)
            result = load_line_profile(out_dir, vtip_fem)

            if result is None:
                print(f"  Warning: {model_name} V_tip={vtip_fem:+.2f}V not found")
                continue

            r_nm, potential_V = result
            potential_mV = potential_V * 1000  # V -> mV
            all_potentials.append(potential_mV)
            ax.plot(
                r_nm,
                potential_mV,
                label=labels[model_name],
                color=colors[model_name],
                linestyle=linestyles[model_name],
                linewidth=1.5,
            )

        # 右側で最適な位置を自動選択
        if all_potentials:
            # 右端 (r > 300nm) での平均ポテンシャルを取得
            right_vals = [p[r_nm > 300].mean() for p in all_potentials]
            avg_right = np.mean(right_vals)
            y_min, y_max = ax.get_ylim()
            y_range = y_max - y_min
            relative_pos = (avg_right - y_min) / y_range if y_range > 0 else 0.5
            # 上1/3にあれば lower right, 下1/3にあれば upper right, 中央なら center right
            if relative_pos > 0.67:
                legend_loc = "lower right"
            elif relative_pos < 0.33:
                legend_loc = "upper right"
            else:
                legend_loc = "center right"
        else:
            legend_loc = "upper right"

        ax.set_ylabel(f"Potential / mV\n" + r"($V_\mathrm{tip}$" + f" = ${vtip:+.1f}$ V)")
        ax.legend(loc=legend_loc, fontsize=9, ncol=ncols, frameon=False)
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color="gray", linestyle=":", linewidth=0.5)

    axes[-1].set_xlabel(r"lateral position / nm")
    axes[0].set_title(
        r"Line Profile Comparison at SiO$_2$/SiC interface"
    )

    plt.tight_layout()

    # 保存
    os.makedirs(BASE_DIR, exist_ok=True)
    output_path = os.path.join(BASE_DIR, f"comparison_Vtip_{vtip_str.replace(',', '_')}.png")
    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"Saved: {output_path}")


# =============================================================================
# メイン
# =============================================================================
def print_usage():
    print(__doc__)
    print("Commands:")
    print("  fem                    Run FEM simulations for all models")
    print("  plot V1,V2,... [ncols] Plot line profile comparison for specified V_tip values")
    print("")
    print("Examples:")
    print("  python comparison_controller.py fem")
    print("  python comparison_controller.py plot -4,-2,0,2,4")
    print("  python comparison_controller.py plot -4,-2,2,4 3  # legend ncols=3")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print_usage()
        sys.exit(1)

    command = sys.argv[1].lower()

    if command == "fem":
        run_fem()
    elif command == "plot":
        if len(sys.argv) < 3:
            print("Error: plot command requires V_tip values")
            print("Usage: python comparison_controller.py plot -4,-2,0,2,4 [ncols]")
            sys.exit(1)
        ncols = int(sys.argv[3]) if len(sys.argv) > 3 else 2
        run_plot(sys.argv[2], ncols=ncols)
    else:
        print(f"Unknown command: {command}")
        print_usage()
        sys.exit(1)
