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

# DOS CSV ファイルパス (AFLOW)
DOS_CSV_PATH = "/Users/m_ohashi/Projects/sugimoto-lab/mp_api/dos_csv/carrier_vs_phi_aflow.csv"

# 物性値 (job_controller.py から)
BASE_PARAMS = {
    "tip_radius": 40.0,
    "tip_height": 4.0,
    "l_sio2": 5.0,
    "Nd": 1e16,
    "sigma_s": 5e11,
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

# モデル定義
MODELS = {
    "Feenstra": {
        "model": "Feenstra",
        "assume_full_ionization": False,
        "dos_csv": None,
    },
    "Boltzmann": {
        "model": "Boltzmann",
        "assume_full_ionization": True,  # Boltzmann は完全イオン化
        "dos_csv": None,
    },
    "DOS": {
        "model": "DOS",
        "assume_full_ionization": False,
        "dos_csv": DOS_CSV_PATH,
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


def is_job_completed(out_dir: str) -> bool:
    """ジョブが完了しているか確認"""
    if not os.path.isdir(out_dir):
        return False

    params_file = os.path.join(out_dir, "parameters.json")
    if not os.path.isfile(params_file):
        return False

    try:
        with open(params_file, "r") as f:
            params = json.load(f)

        v_tips = params.get("simulation", {}).get("V_tips", [])
        if not v_tips:
            return False

        for v_tip in v_tips:
            v_tip_dir = os.path.join(out_dir, f"V_tip_{v_tip:+.2f}V")
            if not os.path.isdir(v_tip_dir):
                return False

        return True

    except (json.JSONDecodeError, KeyError, TypeError):
        return False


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
            args_list.append(args)

    return args_list


def filter_incomplete_jobs(args_list: list[dict]) -> tuple[list[dict], int, int]:
    """完了済みジョブを除外"""
    incomplete = []
    completed_count = 0

    # out_dir ごとにグループ化して確認
    seen_dirs = set()
    for args in args_list:
        out_dir = args["out_dir"]
        if out_dir in seen_dirs:
            # 同じ out_dir は既にチェック済み
            if is_job_completed(out_dir):
                completed_count += 1
            else:
                incomplete.append(args)
        else:
            seen_dirs.add(out_dir)
            if is_job_completed(out_dir):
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


def run_plot(vtip_str: str):
    """指定Vtipでのラインプロファイル比較プロット

    Args:
        vtip_str: カンマ区切りのVtip値 (例: "-4,-2,0,2,4")
    """
    # Vtip リストをパース
    vtip_plot = [float(v.strip()) for v in vtip_str.split(",")]
    n_plots = len(vtip_plot)

    print("=" * 80)
    print("DOS Comparison Controller - Plot")
    print(f"V_tip values: {vtip_plot}")
    print(f"Work function offset: {WORK_FUNCTION_OFFSET} V")
    print("=" * 80)

    # プロット作成
    fig, axes = plt.subplots(nrows=n_plots, ncols=1, figsize=(10, 3 * n_plots), sharex=True)
    if n_plots == 1:
        axes = [axes]

    colors = {"Feenstra": "C0", "Boltzmann": "C1", "DOS": "C2"}
    linestyles = {"Feenstra": "-", "Boltzmann": "--", "DOS": ":"}

    for i, vtip in enumerate(vtip_plot):
        ax = axes[i]

        # 仕事関数補正: FEM結果は vtip - offset を使用
        vtip_fem = vtip - WORK_FUNCTION_OFFSET

        for model_name in MODELS.keys():
            out_dir = get_output_dir(model_name)
            result = load_line_profile(out_dir, vtip_fem)

            if result is None:
                print(f"  Warning: {model_name} V_tip={vtip_fem:+.2f}V not found")
                continue

            r_nm, potential_V = result
            ax.plot(
                r_nm,
                potential_V,
                label=model_name,
                color=colors[model_name],
                linestyle=linestyles[model_name],
                linewidth=1.5,
            )

        ax.set_ylabel(f"Potential [V]\n(V_tip={vtip:+.1f}V)")
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color="gray", linestyle=":", linewidth=0.5)

    axes[-1].set_xlabel("r [nm]")
    axes[0].set_title(
        f"Line Profile Comparison at z = -l_SiO2 (Work function offset: {WORK_FUNCTION_OFFSET} V)"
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
    print("  fem              Run FEM simulations for all models")
    print("  plot V1,V2,...   Plot line profile comparison for specified V_tip values")
    print("")
    print("Examples:")
    print("  python comparison_controller.py fem")
    print("  python comparison_controller.py plot -4,-2,0,2,4")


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
            print("Usage: python comparison_controller.py plot -4,-2,0,2,4")
            sys.exit(1)
        run_plot(sys.argv[2])
    else:
        print(f"Unknown command: {command}")
        print_usage()
        sys.exit(1)
