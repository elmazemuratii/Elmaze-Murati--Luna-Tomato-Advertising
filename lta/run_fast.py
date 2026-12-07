"""Fast SA shrink.  Example:
   python run_fast.py --start results/best_fleet.json --k 29 --time 3000 --seed 3
Writes results/best_fleet_K<k>.json only if the fleet is feasible (error <= 135)."""
import argparse, json
from lta.problem import Problem
from lta.fast_sa import anneal

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="results/best_fleet.json")
    ap.add_argument("--k", type=int, required=True, help="target number of spacecraft")
    ap.add_argument("--time", type=float, default=270)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--T0", type=float, default=1.5)
    ap.add_argument("--T1", type=float, default=0.25)
    ap.add_argument("--iters", type=float, default=3e7, help="moves per SA round")
    ap.add_argument("--zmax", type=int, default=8, help="max '0' samples a pool candidate may cover")
    a = ap.parse_args()
    prob = Problem()
    fleet, err = anneal(prob, json.load(open(a.start)), a.k, a.time, a.seed, a.T0, a.T1, a.iters, a.zmax)
    max_err = int(prob.mse_thresh * len(prob.t))
    print(f"K={len(fleet)} error={err} (max {max_err}) feasible={err <= max_err}")
    if err <= max_err:
        out = f"results/best_fleet_K{len(fleet)}.json"
        json.dump(fleet, open(out, "w")); print("saved", out)
