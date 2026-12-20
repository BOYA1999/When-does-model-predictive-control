"""Offline entry points. Each disk-backed run requires a new directory outside this tree."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
LINES = ("network33.txt", "network69.txt")
BASE = LINES + ("profiles20.csv", "profiles22.csv")
IEEE = ("ieee13_network.json", "ieee13_reference.json")
ARCHIVED = ("r5_plans.npz", "r5_plans.csv", "r5_recourse.npz",
            "r5_controls.npz", "r5_outcomes.csv")


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    tasks = p.add_subparsers(dest="task", required=True)
    tasks.add_parser("demo", help="test the solvers using generated synthetic arrays")
    sub = tasks.add_parser("summary", help="recompute statistics from a separate counts directory")
    sub.add_argument("--counts", type=Path, required=True)
    descriptions = {
        "prepare": "convert local CityLearn and MATPOWER sources",
        "core": "solve annual admission and closed-loop policies",
        "replay": "check stored annual controls and regenerate statistics",
        "compare": "compare feedback to two foresight benchmarks from local runs",
        "base": "solve the equipment and deadline cases",
        "sweep": "solve forecast variants, commitments and 20 request sizes",
        "external": "run two additional climate and household scenarios",
        "meters": "run 12-pair and 10-pair meter scenarios",
        "network": "validate an externally supplied unbalanced feeder",
        "vehicles": "run connected-vehicle and unbalanced cases",
    }
    for task, help_text in descriptions.items():
        q = tasks.add_parser(task, help=help_text)
        q.add_argument("--out", required=True, type=Path, help="new directory outside the code tree")
        if task not in ("prepare", "compare"):
            q.add_argument("--inputs", type=Path, required=True, help="prepared input directory")
        if task not in ("prepare", "network", "compare"):
            q.add_argument("--workers", default=4, type=int, choices=range(1, 33))
        if task == "prepare":
            for tag in ("city22", "city20", "case33", "case69"):
                q.add_argument("--" + tag, type=Path, required=True)
        if task == "core":
            q.add_argument("--ecos", action="store_true", help="also run the ECOS cross-check")
        if task == "external":
            group = q.add_mutually_exclusive_group(required=True)
            group.add_argument("--prepared", action="store_true", help="use profiles51.csv and profiles52.csv in --inputs")
            group.add_argument("--zone3", type=Path)
            q.add_argument("--household", type=Path)
        if task == "meters":
            group = q.add_mutually_exclusive_group(required=True)
            group.add_argument("--prepared", action="store_true", help="use profiles53.csv in --inputs")
            group.add_argument("--meter", type=Path)
        if task == "vehicles":
            q.add_argument("--ieee", type=Path, required=True)
            q.add_argument("--acn", nargs=3, required=True, type=Path, metavar=("CAL", "JPL1", "JPL2"))
        if task in ("replay", "compare"):
            q.add_argument("--results", required=True, type=Path, help="existing core results directory")
        if task == "compare":
            q.add_argument("--sweep", required=True, type=Path, help="existing sweep results directory")
    opts = p.parse_args()
    if opts.task == "external" and bool(opts.zone3) != bool(opts.household):
        p.error("Supply --zone3 and --household together or use --prepared alone")
    return opts


def local(path, directory=False):
    path = path.expanduser().resolve()
    if path == ROOT or ROOT in path.parents:
        raise SystemExit("Keep all external inputs and outputs outside the code directory.")
    if not (path.is_dir() if directory else path.is_file()):
        raise SystemExit(f"Missing local {'directory' if directory else 'file'}: {path.name}")
    return path


def main():
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0"):
        raise SystemExit("Keep Python assertions enabled.")
    opts = arguments()
    job = opts.task
    workers = str(getattr(opts, "workers", 1))
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
               RAYON_NUM_THREADS="1", MPC_WORKERS=workers, WORKERS=workers,
               PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONPATH", None)

    def call(script, *args):
        # No shell, no remote sources and no import from the caller's working directory.
        print("Running", script, flush=True)
        cmd = [sys.executable, "-B", "-X", "utf8", str(code / (script + ".py")), *map(str, args)]
        subprocess.run(cmd, cwd=work, env=env, check=True)

    if job in ("demo", "summary"):
        code = SRC
        with tempfile.TemporaryDirectory(prefix="feeder-") as temp:
            work = Path(temp)
            if job == "demo":
                call("synthetic")
            else:
                call("summary", local(opts.counts, True))
        return

    work = opts.out.expanduser().resolve()
    if work.exists() or work.is_relative_to(ROOT) or ROOT.is_relative_to(work):
        raise SystemExit("--out must be a new directory outside the code tree.")
    required = {}
    extra = []
    if job == "prepare":
        extra = [local(opts.city22, True), local(opts.city20, True), local(opts.case33), local(opts.case69)]
    elif job == "compare":
        for f in ("r5_plans.csv", "r5_outcomes.csv"):
            required["results/" + f] = local(opts.results / f)
        required["results/bid_outcomes.csv"] = local(opts.sweep / "bid_outcomes.csv")
    else:
        if job == "network":
            files = IEEE
        elif job in ("external", "meters"):
            files = LINES
            if opts.prepared:
                files += ("profiles51.csv", "profiles52.csv") if job == "external" else ("profiles53.csv",)
        else:
            files = BASE
        for f in files:
            required["input/" + f] = local(opts.inputs / f)
        if job == "vehicles":
            for f in IEEE:
                required["input/" + f] = local(opts.ieee / f)
            extra = [local(p, True) for p in opts.acn]
            for p in extra:
                local(p / "download_manifest.json")
        if job == "replay":
            for f in ARCHIVED:
                required["results/" + f] = local(opts.results / f)
        if job == "external" and not opts.prepared:
            extra = [local(opts.zone3, True), local(opts.household)]
        if job == "meters" and not opts.prepared:
            extra = [local(opts.meter)]
    input_dirs = {x.parent for x in required.values()} | {x for x in extra if x.is_dir()}
    for x in input_dirs:
        if work.is_relative_to(x):
            raise SystemExit("Choose a separate output directory outside the input directories.")
    work.mkdir(parents=True, exist_ok=False)
    (work / "input").mkdir()
    (work / "results").mkdir()
    code = work
    # Archive modules use both __file__ and relative paths. Isolate both in the new run.
    for file in SRC.glob("*.py"):
        shutil.copyfile(file, code / file.name)
    for dest, file in required.items():
        shutil.copyfile(file, work / dest)
    if job == "prepare":
        call("prepare", *extra)
    elif job == "compare":
        call("compare")
    elif job in ("core", "replay", "external", "meters"):
        groups = {"r5": [20, 22]}
        if job == "external":
            if opts.prepared:
                call("prepare_external")
            else:
                call("prepare_external", "--zone3", extra[0], "--household", extra[1])
            groups = {"ext": [51, 52]}
        if job == "meters":
            call("prepare_measured", *extra)
            call("trim_meter")
            groups = {"field": [53], "trim": [54]}
        for prefix, sources in groups.items():
            if job != "replay":
                call("r5plan", prefix, *sources)
                call("r5control", prefix)
            call("verify_r5", prefix)
        call("r5stats", *groups)
        call("r5diagnose", *groups)
        if job == "core" and opts.ecos:
            call("cross_r5")
    elif job == "base":
        for mod in ("experiment", "analysis", "independent", "solar", "deadlines",
                    "equal", "bounds", "cross_solver", "cross_deadlines"):
            call(mod)
    elif job == "sweep":
        call("forecast", "--annual-only")
        for mod in ("target", "commitments", "mpc"):
            call(mod)
        call("mpc", "sensitivity")
        call("mpc", "cross")
        for mod in ("joint_mpc", "verify_mpc", "mpc_stats", "bids", "verify_bids",
                    "bid_stats", "switch_time"):
            call(mod)
    elif job == "network":
        call("check_ieee13")
    elif job == "vehicles":
        call("check_ieee13")
        call("sessions", *extra)
        call("ev")
        call("check_cars", *extra)
        call("connected", "--ecos", *extra)
        call("forecast")
        call("cross_r2", workers)
        call("phase")
        call("phase_local")
        call("check_cars", "--prefix", "local13", *extra)
        call("joint13")
        call("check_cars", "--prefix", "joint13", *extra)
        call("mpc13")
        call("mpc13", "--diagnose")
        call("mpc13", "--check")
        call("retime13", "--raw", *extra)
        call("risk13")
    print("Finished", job, "in", work)


if __name__ == "__main__":
    main()
