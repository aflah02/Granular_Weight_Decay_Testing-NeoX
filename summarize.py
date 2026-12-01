"""Combine completed runs in argument order and print one TSV row per training case."""
import csv
import json
from pathlib import Path
import sys

from profiles import world


def phase(case, name):
    files = [case / f"{name}-rank{rank}.txt" for rank in range(world(case.name))]
    outcomes = [p.read_text().strip() if p.exists() else None for p in files]
    if any(result and result != "PASS" for result in outcomes):
        return "FAIL"
    if all(result == "PASS" for result in outcomes):
        return "PASS"
    return "INCOMPLETE" if any(outcomes) else "NOT RUN"


def main():
    rows = {}
    for directory in map(Path, sys.argv[1:]):
        if not (directory / "jobs.json").is_file():
            raise SystemExit(f"No completed jobs in {directory}")
        for case in directory.iterdir():
            if not case.is_dir():
                continue
            if list(case.glob("*-rank*.txt")):
                rows[case.name] = (phase(case, "save"), phase(case, "resume"), case)
            elif (case / "historical_save.json").exists():
                instructions = [case / f"historical_{p}.json" for p in ("save", "load")]
                states = [json.loads(p.read_text())["status"] if p.exists() else "NOT RUN" for p in instructions]
                rows[case.name] = (*states, case)
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(["case", "train_and_save", "reload_and_continue", "evidence"])
    for name, values in sorted(rows.items()):
        writer.writerow([name, *values])


if __name__ == "__main__":
    main()
