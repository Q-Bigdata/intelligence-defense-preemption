"""Rebuild the numerical results, figures, and tables from the archived inputs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys


def run_script(code, name, args, env):
    print(f"Running {name}", flush=True)
    subprocess.run([sys.executable, str(code / name), *map(str, args)],
                   check=True, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--output", type=Path, default=root / "results",
                        help="directory for generated results (default: results/ in the repository)")
    parser.add_argument("--jobs", type=int, default=1,
                        help="number of independent analysis scripts to run concurrently")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")

    code = root / "code"
    data = root / "data" / "psd_wheat_rice_production_exports.csv"
    out = args.output.resolve()
    app_out = out / "app_out"
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        env[variable] = "1"

    analyses = {
        "verify_theory.py": (out,),
        "counterexamples.py": (out,),
        "comparisons.py": (data, out),
        "application.py": (data, app_out),
        "sensitivity.py": (data, app_out),
        "robustness.py": (out,),
        "regime_map.py": (out,),
        "extensions.py": (out,),
    }
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        jobs = [executor.submit(run_script, code, name, inputs, env)
                for name, inputs in analyses.items()]
        for job in jobs:
            job.result()

    run_script(code, "figures.py", (out, out / "figures"), env)
    run_script(code, "make_tables.py", (out, out / "tables"), env)
    print(f"Results, figures, and tables written to {out}")


if __name__ == "__main__":
    main()
