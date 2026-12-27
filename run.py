#!/usr/bin/env python3
"""Run the RustNet notebook (v5) outside Google Colab, without editing it.

  python run.py --data-dir /path/to/NWRD --out runs
  --benchmarks  also train DeepLabV3 and SegFormer    --cv     5-fold cross-validation
  --smoke       1-epoch wiring test (results are meaningless)    --cpu   allow running without a GPU
"""
import argparse, json, os, re, sys

NOTEBOOK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "RustNet_Wheat_Rust_v5_benchmarks.ipynb")

def cells():
    with open(NOTEBOOK, encoding="utf-8") as f:
        return ["".join(c["source"]) for c in json.load(f)["cells"]]

def setup(ns, data_dir, out, cpu=False):
    """Execute the import (2) and configuration (4) cells with local paths."""
    src = cells()
    imports = src[2].replace("ALLOW_CPU = False", f"ALLOW_CPU = {cpu}")
    exec(compile(imports, "cell_2", "exec"), ns)
    cfg = src[4]
    for key, val in (("ZIP_PATH", os.path.join(out, "dataset.zip")), ("SAVE_DIR", out), ("LOCAL_DATA", data_dir)):
        cfg, n = re.subn(rf"^{key}\s*=.*$", lambda m: f"{key} = {val!r}", cfg, flags=re.M)
        assert n == 1, key
    exec(compile(cfg, "cell_4", "exec"), ns)
    return src

def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--data-dir", required=True, help="folder holding train/ and test/")
    a.add_argument("--out", default="runs")
    for flag in ("--benchmarks", "--cv", "--smoke", "--cpu"):
        a.add_argument(flag, action="store_true")
    args = a.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    ns = {"__name__": "rustnet", "display": print}
    src = setup(ns, os.path.abspath(args.data_dir), out, args.cpu)
    ns["RUN_CV"] = args.cv
    if args.smoke:
        ns.update(EPOCHS=1, PATCHES_PER_EPOCH=4, BATCH=2, N_ENS=1, N_VAL=2, CK_EVERY=1, FB_EVERY=1)
        ns["RUN_DIR"] = os.path.join(out, "smoke")
        ns["RESULTS_DIR"] = os.path.join(out, "smoke", "results")
        for d in ("ablation", "final", "results"):
            os.makedirs(os.path.join(ns["RUN_DIR"], d), exist_ok=True)
    order = [6, 8, 10, 12, 14, 16, 18] + ([20] if args.benchmarks else [])
    for i in order:
        code = src[i].replace('f"/content/results_{RUN_NAME}"', 'f"{SAVE_DIR}/results_{RUN_NAME}"')
        code = code.replace('shutil.copy(zp, f"{SAVE_DIR}/results_{RUN_NAME}.zip")', "pass")
        print(f"\n=== notebook cell {i} ===", flush=True)
        exec(compile(code, f"cell_{i}", "exec"), ns)

if __name__ == "__main__":
    main()
