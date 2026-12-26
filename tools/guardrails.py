"""Guardrails and smoke test, run before every push and on every push in CI.

Usage
    python tools/guardrails.py                 check the commits not yet on origin/main
    python tools/guardrails.py --base REF      check the commits not yet on REF
    python tools/guardrails.py --all           check every tracked file
    python tools/guardrails.py --skip-smoke    guardrails only

Exit status is 0 when every check passes and 1 otherwise.

Guardrails (block the push)
    G1  nothing tracked under data/ or database/ except their README files,
        both folders ignored in .gitignore, and no file named like the
        Stanek and Ones (2023) database
    G2  no tracked file larger than 20 MB
    G3  no new binary document or data container (Word, PDF, Excel, SPSS, R
        data, Parquet, archives)
    G4  no new manuscript, supplement, title page, cover letter, or response
        text
    G5  no new CSV or TSV whose rows look like individual samples (an
        identifier column for the study, sample, or source together with a
        correlation column and a sample-size column)
    G6  no local user paths, tokens, keys, or passwords in new text files

Smoke test (block the push)
    S1  every tracked Python file compiles
    S2  the bare-bones meta-analysis function returns a known answer
    S3  the two-trait random-faker simulation runs on a small pool and
        reproduces its fitting targets
    S4  the six-trait trait-driven simulation runs on a small pool and returns
        finite outcomes in range

Paths listed in tools/guardrails_allow.txt are exempt from G3 to G6. The list
holds files that were public before the guardrails were added. Adding a path
to it is a decision for the author, not for an automated agent.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import io
import math
import re
import subprocess
import sys
from pathlib import Path

MAX_BYTES = 20 * 1024 * 1024

FORBIDDEN_DIRS = ("data/", "database/")
DATABASE_NAME = re.compile(
    r"(stanek.{0,40}ones.{0,80}(database|legend))|"
    r"(personality.traits.and.cognitive.abilities.relations)", re.I)
FORBIDDEN_EXT = {
    ".doc", ".docx", ".pdf", ".xls", ".xlsx", ".xlsm", ".sav", ".por", ".dta",
    ".rds", ".rdata", ".rda", ".parquet", ".feather", ".pkl", ".pickle",
    ".npz", ".npy", ".h5", ".hdf5", ".sqlite", ".db", ".zip", ".7z", ".gz",
    ".tar", ".rar",
}
MANUSCRIPT_NAME = re.compile(
    r"(manuscript|supplement|title[_\- ]?page|cover[_\- ]?letter|"
    r"response[_\- ]?(to|letter)|reviewer|rebuttal|revision[_\- ]?plan)", re.I)
MANUSCRIPT_EXT = {".md", ".txt", ".tex", ".rtf", ".html", ".odt"}
TEXT_EXT = {
    ".py", ".r", ".md", ".txt", ".csv", ".tsv", ".json", ".yml", ".yaml",
    ".toml", ".cfg", ".ini", ".sh", ".ps1", ".cff", ".tex", ".html", "",
}

ID_COLS = {
    "study", "studyid", "study_id", "idstudy", "sample", "sampleid",
    "sample_id", "idsample", "source", "source_id", "author", "authors",
    "first_author", "firstauthor", "citation", "reference", "publication",
    "doi", "record", "record_id", "effect_id", "es_id", "label", "slab",
}
R_COLS = {"r", "ri", "r_obs", "robs", "corr", "correlation", "yi", "es",
          "effect", "effect_size", "r_xy", "rxy"}
N_COLS = {"n", "ni", "n_obs", "sample_size", "samplesize", "n_total"}

SECRET_PATTERNS = [
    ("local user path", re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s\"']+", re.I)),
    ("local user path", re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+/")),
    ("GitHub token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b")),
    ("GitHub token", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{40,}\b")),
    ("API key", re.compile(r"\bsk-[A-Za-z0-9_\-]{24,}\b")),
    ("API key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("credential assignment", re.compile(
        r"(?i)\b(?:api[_-]?key|secret|passwd|password|token)\b\s*[:=]\s*[\"'][^\"'\s]{8,}[\"']")),
]


def git(root: Path, *args: str) -> str:
    out = subprocess.run(["git", *args], cwd=root, capture_output=True,
                         text=True, encoding="utf-8", errors="replace")
    if out.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {out.stderr.strip()}")
    return out.stdout


def tracked_files(root: Path) -> list[str]:
    return [p for p in git(root, "ls-files").splitlines() if p]


def changed_files(root: Path, base: str | None) -> tuple[list[str], str]:
    """Files added or modified in the commits that are not yet on `base`."""
    if base:
        try:
            git(root, "rev-parse", "--verify", "--quiet", base + "^{commit}")
            mb = git(root, "merge-base", base, "HEAD").strip()
            names = git(root, "diff", "--name-only", "--diff-filter=ACMR",
                        mb, "HEAD").splitlines()
            staged = git(root, "diff", "--name-only", "--diff-filter=ACMR",
                         "--cached").splitlines()
            return sorted({n for n in names + staged if n}), f"changes since {base}"
        except RuntimeError:
            pass
    return tracked_files(root), "all tracked files (no base ref found)"


def load_allow(root: Path) -> set[str]:
    f = root / "tools" / "guardrails_allow.txt"
    if not f.exists():
        return set()
    return {ln.strip() for ln in f.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")}


def norm_col(name: str) -> str:
    return re.sub(r"[^a-z0-9_]", "", name.strip().lower().replace(" ", "_"))


def csv_header(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        for line in fh:
            if line.strip() and not line.lstrip().startswith("#"):
                delim = "\t" if path.suffix.lower() == ".tsv" else ","
                return next(csv.reader(io.StringIO(line), delimiter=delim))
    return []


def check_guardrails(root: Path, base: str | None, check_all: bool) -> list[str]:
    problems: list[str] = []
    tracked = tracked_files(root)
    allow = load_allow(root)

    for p in tracked:                                                    # G1, G2
        low = p.lower()
        in_dir = low.startswith(FORBIDDEN_DIRS) or any(f"/{d}" in low for d in FORBIDDEN_DIRS)
        if in_dir and low not in ("data/readme.md", "database/readme.md"):
            problems.append(f"G1 tracked file under data/ or database/: {p}")
        if DATABASE_NAME.search(Path(p).name):
            problems.append(f"G1 file name matches the licensed database: {p}")
        f = root / p
        if f.is_file() and f.stat().st_size > MAX_BYTES:
            problems.append(f"G2 file larger than 20 MB: {p}")

    ignore = (root / ".gitignore").read_text(encoding="utf-8", errors="replace") \
        if (root / ".gitignore").exists() else ""
    ignored = {re.sub(r"/\*+$", "", ln.strip()).strip("/") for ln in ignore.splitlines()
               if ln.strip() and not ln.lstrip().startswith(("#", "!"))}
    for d in ("data", "database"):
        if d not in ignored:
            problems.append(f"G1 .gitignore does not ignore {d}/")

    files, scope = (tracked, "all tracked files") if check_all else changed_files(root, base)
    print(f"guardrails: {len(files)} file(s) in scope ({scope}); "
          f"{len(tracked)} tracked; {len(allow)} path(s) on the allow list")

    for p in files:
        if p in allow:
            continue
        f = root / p
        if not f.is_file():
            continue
        ext = f.suffix.lower()
        if ext in FORBIDDEN_EXT:                                             # G3
            problems.append(f"G3 binary document or data container: {p}")
            continue
        if ext in MANUSCRIPT_EXT and MANUSCRIPT_NAME.search(f.name):         # G4
            problems.append(f"G4 manuscript or correspondence text: {p}")
        if ext in {".csv", ".tsv"}:                                          # G5
            cols = {norm_col(c) for c in csv_header(f)}
            if cols & ID_COLS and cols & R_COLS and cols & N_COLS:
                problems.append(
                    "G5 rows look like individual samples "
                    f"(columns {sorted(cols & (ID_COLS | R_COLS | N_COLS))}): {p}")
        if ext in TEXT_EXT and f.stat().st_size < 5 * 1024 * 1024:           # G6
            text = f.read_text(encoding="utf-8", errors="replace")
            for label, pat in SECRET_PATTERNS:
                m = pat.search(text)
                if m:
                    line = text.count("\n", 0, m.start()) + 1
                    problems.append(f"G6 {label} at {p}:{line}")
    return problems


def find_module_dir(root: Path, tracked: list[str], filename: str) -> Path | None:
    hits = sorted(p for p in tracked if Path(p).name == filename)
    # prefer the highest-numbered sim_v* folder, then the shortest path
    def key(p: str):
        m = re.search(r"sim_v(\d+)", p)
        return (-(int(m.group(1)) if m else -1), len(p))
    hits.sort(key=key)
    return (root / hits[0]).parent if hits else None


def smoke(root: Path) -> list[str]:
    problems: list[str] = []
    tracked = tracked_files(root)

    n_py = 0                                                                 # S1
    for p in tracked:
        if p.endswith(".py"):
            n_py += 1
            try:
                compile((root / p).read_text(encoding="utf-8-sig"), p, "exec")
            except (SyntaxError, ValueError, UnicodeDecodeError) as e:
                problems.append(f"S1 does not compile: {p}: {e}")
    print(f"smoke S1: compiled {n_py} Python file(s)")

    try:
        import numpy as np
    except ImportError:
        return problems + ["S2-S4 NumPy is not installed; the smoke test cannot run"]

    d = find_module_dir(root, tracked, "meta_lib.py")                        # S2
    if d is None:
        print("smoke S2: meta_lib.py not tracked; skipped")
    else:
        sys.path.insert(0, str(d))
        try:
            meta_lib = importlib.import_module("meta_lib")
            b = meta_lib.bare_bones(np.array([0.10, 0.20, 0.30]), np.array([100, 200, 300]))
            if not (b.k == 3 and abs(b.mean_r - 140 / 600) < 1e-12 and b.ci_lo < b.mean_r < b.ci_hi):
                problems.append(f"S2 bare_bones returned mean_r={b.mean_r!r}, expected {140 / 600!r}")
            else:
                print("smoke S2: bare-bones meta-analysis known answer reproduced")
        except Exception as e:  # noqa: BLE001
            problems.append(f"S2 meta_lib failed: {type(e).__name__}: {e}")
        finally:
            sys.path.remove(str(d))

    d = find_module_dir(root, tracked, "trait_model.py")                     # S3, S4
    if d is None:
        print("smoke S3-S4: simulation modules not tracked; skipped")
        return problems
    sys.path.insert(0, str(d))
    try:
        model = importlib.import_module("model")
        rng = np.random.default_rng(2026)
        rho0, target = 0.05, -0.27
        mu_f, slope = model.calibrate(rho0, target, model.SIGMA_DEFAULT)
        out = model.simulate_pool(rng, rho0, 0.10, mu_f, slope, n_pool=40_000)
        ok = (all(math.isfinite(float(v)) for v in out.values())
              and abs(out["achieved_r_gC"] - target) < 0.05
              and abs(out["achieved_d_shift"] - model.D_SHIFT) < 0.10
              and 0 < out["pct_hires_changed"] < 100
              and 0 < out["AI_ratio_faked"] < 2)
        if ok:
            print(f"smoke S3: two-trait simulation ran ({d.relative_to(root).as_posix()}); "
                  f"r = {out['achieved_r_gC']:.3f}, d = {out['achieved_d_shift']:.3f}")
        else:
            problems.append(f"S3 two-trait simulation out of range: {out}")
    except Exception as e:  # noqa: BLE001
        problems.append(f"S3 two-trait simulation failed: {type(e).__name__}: {e}")

    try:
        P = importlib.import_module("study2_params")
        T = importlib.import_module("trait_model")
        ctx = T.CONTEXTS[0]
        eig = float(np.linalg.eigvalsh(T.trait_corr(ctx)).min())
        if eig <= 0:
            problems.append(f"S4 honest-score correlation matrix is not positive definite ({eig:.4f})")
        gen = np.random.default_rng(2026)
        pool = T.build_pool(ctx, gen, n_pool=20_000)
        F, _, _ = T.solve_propensity(pool, P.PARAM_SETS[T.PRIMARY], P.P_FAKE)
        theta, _, achieved, _ = T.calibrate(pool, F, P.SIGMA_INFL, P.TARGET_R_APPLICANT[ctx])
        scales = T.apply_faking(pool, F, theta, P.SIGMA_INFL)
        st = T.hire_stats(pool, F, scales["c_obs"], P.SRS[0])
        ok = (all(math.isfinite(float(v)) for v in st.values())
              and 0.30 < float(np.mean(F)) < 0.50
              and abs(achieved["r_gC"] - P.TARGET_R_APPLICANT[ctx]) < 0.05
              and 0 < st["pct_hires_changed"] < 100
              and 0 < st["AIR_faked"] < 2)
        if ok:
            print(f"smoke S4: six-trait simulation ran; hires changed = {st['pct_hires_changed']:.1f}%, "
                  f"smallest eigenvalue = {eig:.3f}")
        else:
            problems.append(f"S4 six-trait simulation out of range: achieved={achieved}, stats={st}")
    except Exception as e:  # noqa: BLE001
        problems.append(f"S4 six-trait simulation failed: {type(e).__name__}: {e}")
    finally:
        sys.path.remove(str(d))
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", default="origin/main")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--skip-smoke", action="store_true")
    args = ap.parse_args()

    sys.dont_write_bytecode = True
    root = Path(git(Path.cwd(), "rev-parse", "--show-toplevel").strip())
    problems = check_guardrails(root, args.base, args.all)
    if not args.skip_smoke:
        problems += smoke(root)

    if problems:
        print(f"\nBLOCKED: {len(problems)} problem(s)")
        for p in problems:
            print("  - " + p)
        print("\nFix the problems and run the check again. Do not bypass it with --no-verify.")
        return 1
    print("\nOK: guardrails and smoke test passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
