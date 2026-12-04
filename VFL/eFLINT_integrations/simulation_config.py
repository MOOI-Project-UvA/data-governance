import argparse
import shutil
import subprocess
import tempfile
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SPEC_DIR = ROOT / "data governance framework"


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def parse_args():
    parser = argparse.ArgumentParser(description="Run the local VFL governance simulation.")
    parser.add_argument("--rounds", type=positive_int, default=220)
    parser.add_argument("--withdraw-consent-round", type=positive_int)
    parser.add_argument("--without-eflint", action="store_true")
    parser.add_argument("--dataset", type=Path, default=ROOT / "house_energy_consumption" / "recs2015_public_v4.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "run_dumps")
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--eflint-project", type=Path, help="Haskell implementation directory for cabal exec")
    backend.add_argument("--docker-image", help="Run the eFLINT REPL in this local Docker image")
    args = parser.parse_args()
    if args.without_eflint and (args.eflint_project or args.docker_image):
        parser.error("--without-eflint cannot be combined with an eFLINT backend")
    if args.without_eflint and args.withdraw_consent_round:
        parser.error("consent withdrawal requires eFLINT")
    if not args.dataset.is_file():
        parser.error(f"dataset not found: {args.dataset}")
    if not args.without_eflint:
        executable = "docker" if args.docker_image else "cabal" if args.eflint_project else "eflint-repl"
        if not shutil.which(executable):
            parser.error(f"{executable} not found on PATH; install it or choose another eFLINT backend")
        if args.eflint_project and not args.eflint_project.is_dir():
            parser.error(f"eFLINT project directory not found: {args.eflint_project}")
    return args


def run_repl(content, args):
    with tempfile.TemporaryDirectory(prefix="vfl-eflint-") as directory:
        scenario = Path(directory) / "scenario.eflint"
        scenario.write_text(content, encoding="utf-8", newline="\n")
        if args.docker_image:
            command = [
                "docker", "run", "--rm", "--volume", f"{directory}:/scenarios:ro",
                args.docker_image, "repl", "/scenarios/scenario.eflint",
            ]
            cwd = None
        elif args.eflint_project:
            command = ["cabal", "exec", "eflint-repl", "--", str(scenario)]
            cwd = args.eflint_project
        else:
            command = ["eflint-repl", str(scenario)]
            cwd = None
        start = time.perf_counter()
        result = subprocess.run(
            command, cwd=cwd, capture_output=True, text=True,
            timeout=120, stdin=subprocess.DEVNULL,
        )
        elapsed = time.perf_counter() - start
        output = result.stdout + result.stderr
        if result.returncode:
            raise RuntimeError(f"eFLINT exited with code {result.returncode}:\n{output}")
        return output, elapsed


def calibrate_cabal_overhead(args):
    print("Measuring baseline eFLINT startup time")
    _, elapsed = run_repl("// Empty file for calibration\n", args)
    print(f"Baseline eFLINT startup overhead: {elapsed:.4f}s")
    return elapsed
