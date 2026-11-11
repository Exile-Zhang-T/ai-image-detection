"""Add paired confidence intervals to the Kaggle leave-one-generator-out runs."""

from __future__ import annotations

import json
import os

import numpy as np
from scipy.stats import t

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def summarize(values):
    a = np.asarray(values, float)
    n = len(a)
    half = t.ppf(0.975, n - 1) * a.std(ddof=1) / np.sqrt(n)
    return {
        "mean": float(a.mean()),
        "std": float(a.std(ddof=1)),
        "ci95": [float(a.mean() - half), float(a.mean() + half)],
        "values": [float(x) for x in a],
    }


def main():
    out = {}
    for name, path in (
        ("d2_jpeg96", os.path.join(HERE, "results", "kaggle_leaveout.json")),
        ("d1_png", os.path.join(HERE, "results", "kaggle_leaveout_d1.json")),
    ):
        o = json.load(open(path))
        rows = {}
        for gen, row in o["runs"].items():
            b = np.asarray(row["biggan"], float)
            a = np.asarray(row["all_others"], float)
            d = a - b
            half = t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            rows[gen] = {
                "biggan": summarize(b),
                "all_others": summarize(a),
                "paired_gain": {
                    "mean": float(d.mean()),
                    "ci95": [float(d.mean() - half), float(d.mean() + half)],
                    "positive_seeds": int((d > 0).sum()),
                    "n_seeds": int(len(d)),
                },
            }
        out[name] = rows
        print(name)
        for gen, row in rows.items():
            print(f"  {gen:12s} gain {row['paired_gain']['mean']:+.4f} "
                  f"CI {row['paired_gain']['ci95'][0]:+.4f}..{row['paired_gain']['ci95'][1]:+.4f} "
                  f"({row['paired_gain']['positive_seeds']}/{row['paired_gain']['n_seeds']})")
    with open(os.path.join(HERE, "results", "kaggle_ci.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote results/kaggle_ci.json")


if __name__ == "__main__":
    main()
