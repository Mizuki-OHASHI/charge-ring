"""Sweep tip_height for 3 cases: nopc, electron, hole"""
import subprocess
import sys
import os
import json
import multiprocessing

PYTHON = os.path.expanduser("~/mypy/bin/python")
BASEDIR = os.path.dirname(os.path.abspath(__file__))
OUTROOT = os.path.join(BASEDIR, "out_point_charge")

HEIGHTS = list(range(2, 11))  # 2..10 nm
CASES = [
    ("nopc",     {"point_charge": False}),
    ("electron", {"point_charge": True, "point_charge_value": -1.0}),
    ("hole",     {"point_charge": True, "point_charge_value":  1.0}),
]

def run_one(args):
    case_name, h, extra = args
    out_dir = os.path.join(OUTROOT, f"{case_name}_h{h:02d}")
    cmd_args = {
        "V_tip": "-2.6",
        "tip_height": float(h),
        "out_dir": out_dir,
        "model": "Feenstra",
        "assume_full_ionization": False,
        "mesh_scale": 1.0,
        "maxerr": 1e-11,
        "Nd": 1e16,
        "sigma_s": 1e12,
        "T": 300.0,
        "l_sio2": 5.0,
        "tip_radius": 45.0,
        "plot_fermi": False,
        "point_charge": extra.get("point_charge", False),
        "point_charge_value": extra.get("point_charge_value", -1.0),
        "point_charge_z": -5.0,
        "point_charge_r": 0.0,
        "Nc": 0.0,
        "Nv": 0.0,
        "silent": True,
    }
    env = os.environ.copy()
    env["NGSPY_JSON_ARGS"] = json.dumps(cmd_args)
    proc = subprocess.run(
        [PYTHON, os.path.join(BASEDIR, "main_fast.py")],
        env=env, capture_output=True, text=True,
        cwd=BASEDIR,
    )
    status = "OK" if proc.returncode == 0 else f"FAIL({proc.returncode})"
    print(f"  [{status}] {case_name} h={h}nm", flush=True)
    if proc.returncode != 0:
        print(f"    stderr: {proc.stderr[-200:]}", flush=True)
    return (case_name, h, proc.returncode)

if __name__ == "__main__":
    os.makedirs(OUTROOT, exist_ok=True)
    jobs = []
    for case_name, extra in CASES:
        for h in HEIGHTS:
            jobs.append((case_name, h, extra))

    print(f"Running {len(jobs)} simulations (3 cases x {len(HEIGHTS)} heights)...")
    # Use 6 parallel workers to avoid overloading
    with multiprocessing.Pool(6) as pool:
        results = pool.map(run_one, jobs)

    failed = [r for r in results if r[2] != 0]
    if failed:
        print(f"\n{len(failed)} simulations FAILED:")
        for name, h, rc in failed:
            print(f"  {name} h={h} (rc={rc})")
    else:
        print(f"\nAll {len(results)} simulations completed successfully.")
