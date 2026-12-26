"""Confirm honest-score correlation matrices are positive definite."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
CONTEXTS = ("US", "Pooled", "Non-US")
SOURCES = ("howard", "overt")


def main() -> None:
    rows = []
    failed = False
    for src in SOURCES:
        os.environ["STUDY2_HH_SOURCE"] = src
        # Reload params and trait_model for this HH source.
        import importlib
        import study2_params as P
        import trait_model as T
        importlib.reload(P)
        importlib.reload(T)
        for ctx in CONTEXTS:
            R = T.trait_corr(ctx)
            eigs = np.linalg.eigvalsh(R)
            mn = float(eigs.min())
            pd_ok = bool(mn > 0)
            if not pd_ok:
                failed = True
            rows.append((src, ctx, mn, pd_ok, eigs))
            print(f"{src:7s} {ctx:8s} min_eig={mn:.6f} PD={pd_ok}")
    out = OUT / "pd_check.txt"
    lines = ["Honest-score correlation matrix eigenvalues", ""]
    for src, ctx, mn, pd_ok, eigs in rows:
        eig_s = ", ".join(f"{x:.6f}" for x in eigs)
        lines.append(f"{src} {ctx}: min={mn:.6f} PD={pd_ok} eigs=[{eig_s}]")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if failed:
        raise SystemExit("A correlation matrix is not positive definite.")
    print("all six matrices positive definite")


if __name__ == "__main__":
    main()
