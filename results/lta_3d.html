"""Build results/lta_3d.html (three.js viewer) from a fleet file.
   python export_3d.py [fleet.json] [out.html]      (default: results/best_fleet.json -> results/lta_3d.html)"""
import json, sys
from pathlib import Path
import numpy as np
from lta.problem import Problem
from lta.orbits import propagate

ROOT = Path(__file__).resolve().parent


def build_data(prob, fleet, n_dro=48, n_other=72):
    x = prob.encode([tuple(f) for f in fleet])
    day = prob.TU / 86400.0                                   # nd -> days
    ships = []
    for flat, fam, i, ph in prob.fleet(x):
        f1, f2 = prob.f1[fam][i], prob.f2[fam][i]
        def box(c_nd, f):                                     # (centre, period) in days, centre reduced mod period
            P = (1.0 / f) * day
            return [round(float((c_nd * day) % P), 5), round(float(P), 5)]
        tr = [box((2 * np.pi - ph) / (2 * np.pi) / f1, f1)]
        if fam != "dro":
            tr.append(box((ph + np.pi) / f2, f2))
        pts = propagate(prob, fam, i, n_dro if fam == "dro" else n_other)
        ships.append({"f": fam, "i": int(i), "ph": round(float(ph), 4), "tr": tr,
                      "p": [[round(float(v), 3) for v in q] for q in pts]})
    rec = prob.reconstruct(x)
    return {
        "mu": prob.mu, "rm": prob.r_moon, "T": float(len(prob.target) * prob.dt), "w": prob.width, "dt": prob.dt,
        "tgt": [int(v) for v in prob.target], "rec": [round(float(v), 2) for v in rec],
        "K": len(ships), "mse": float(np.mean((rec - prob.target) ** 2)),
        "msg": prob.message.strip(), "morse": prob.morse_string(), "ships": ships,
    }


if __name__ == "__main__":
    fleet_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "best_fleet.json"
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results" / "lta_3d.html"
    prob = Problem()
    data = build_data(prob, json.load(open(fleet_path)))
    tpl = (ROOT / "lta" / "viewer_template.html").read_text(encoding="utf-8")
    assert "/*DATA*/null" in tpl
    out_path.write_text(tpl.replace("/*DATA*/null", json.dumps(data, separators=(",", ":"))), encoding="utf-8")
    print(f"wrote {out_path}  K={data['K']}  mse={data['mse']:.6f}")
