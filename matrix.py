import json
import os
from pathlib import Path
import subprocess
import sys
import time
import tarfile
import tempfile

from profiles import ROOT, PROFILES, COMBOS, GPT_MASKS, world

SUITE = Path(__file__).parent
groups = {
    "dense": [n for n in PROFILES if world(n) == 1 and not n.startswith("router_")],
    "moe": ["router_sinkhorn", "router_topk"],
    "masks": list(COMBOS),
    "gpt_masks": [n for n in GPT_MASKS if n.startswith("gpt_")],
    "tied_masks": [n for n in GPT_MASKS if n.startswith("tied_")],
    **{n: [n] for n in PROFILES if world(n) == 2},
}
results = {}


def invoke(label, command, env=None):
    start = time.monotonic()
    with (ROOT / (label + ".log")).open("w") as log:
        try:
            proc = subprocess.run(
                command, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1200
            )
            code = proc.returncode
        except subprocess.TimeoutExpired:
            code = 124
    results[label] = {"exit": code, "seconds": round(time.monotonic() - start, 1)}
    (ROOT / "jobs.json").write_text(json.dumps(results, indent=2))
    print(label, results[label], flush=True)
    return code


def main():
    wanted = sys.argv[1:] or ["unit", "validation", *groups, "compat", "historical"]
    for key in wanted:
        if key == "validation":
            invoke("validation", [sys.executable, str(SUITE / "validation.py")])
            continue
        if key == "unit":
            invoke(
                "unit",
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-c",
                    "tests/pytest.ini",
                    "--rootdir=.",
                    "-p",
                    "no:cacheprovider",
                    "-q",
                    "tests/unit/test_weight_decay_exclude.py",
                    "tests/unit/test_parameterization.py",
                    "--junitxml=/results/unit.xml",
                ],
            )
            continue
        if key == "historical":
            with tempfile.TemporaryDirectory() as tmp:
                commit = subprocess.check_output(
                    ["git", "rev-parse", "a8f321d^{commit}"], text=True
                ).strip()
                (ROOT / "historical-commit.txt").write_text(commit + "\n")
                tar = Path(tmp) / "source.tar"
                subprocess.run(
                    ["git", "archive", "--output", str(tar), commit, "megatron"],
                    check=True,
                )
                with tarfile.open(tar) as source:
                    source.extractall(tmp)
                old = dict(
                    os.environ,
                    HISTORICAL_SOURCE=tmp,
                    PYTHONPATH=tmp + ":" + os.environ["PYTHONPATH"],
                )
                for phase, env in [("historical_save", old), ("historical_load", None)]:
                    cmd = [
                        sys.executable,
                        "-m",
                        "torch.distributed.run",
                        "--master_addr=127.0.0.1",
                        "--master_port=29477",
                        "--nproc_per_node=1",
                        str(SUITE / "worker.py"),
                        phase,
                        "default",
                    ]
                    if invoke(phase, cmd, env):
                        break
            continue
        cases = groups.get(key, [key])
        phases = ["compat"] if key == "compat" else ["save", "resume"]
        for phase in phases:
            workers = world(cases[0])
            cmd = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--nnodes=1",
                "--master_addr=127.0.0.1",
                "--master_port=29477",
                f"--nproc_per_node={workers}",
                str(SUITE / "worker.py"),
                phase,
                *cases,
            ]
            code = invoke(key + "-" + phase, cmd)
            if code and phase == "save" and len(cases) == 1:
                break
    sys.exit(int(any(v["exit"] for v in results.values())))


if __name__ == "__main__":
    main()
