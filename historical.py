"""Train with the pre-feature main revision, then load its files with this branch."""

import json
import math
import os
from pathlib import Path
import torch
import megatron
from megatron import checkpointing, training
from profiles import ROOT
import __main__ as worker


def check(phase):
    failures = []
    if phase == "historical_save":
        old = Path(os.environ["HISTORICAL_SOURCE"]).resolve()
        assert Path(megatron.__file__).resolve().is_relative_to(old), megatron.__file__
    for name in ("default", "zero", "te_default"):
        dest = ROOT / ("historical_" + name)
        dest.mkdir(exist_ok=True)
        ckpt = str(dest / "checkpoint")
        saving = phase == "historical_save"
        args = worker.make_args(
            name, phase, save=ckpt if saving else None, load=None if saving else ckpt
        )
        try:
            if saving:
                eng, opt, sched, _ = training.setup_model_and_optimizer(args)
                worker.step(name, args, eng, opt, sched, 1)
                before = worker.snapshot(eng)
                checkpointing.save_checkpoint(args, 1, eng, opt, sched)
                loss = worker.step(name, args, eng, opt, sched, 2)
                torch.save(
                    {"before": before, "after": worker.snapshot(eng), "loss": loss},
                    dest / "reference.pt",
                )
            else:
                ref = torch.load(dest / "reference.pt", map_location="cpu")
                raw = torch.load(
                    next(
                        (dest / "checkpoint" / "global_step1").glob(
                            "mp_rank*model_states.pt"
                        )
                    ),
                    map_location="cpu",
                )
                assert "weight_decay_exclude" not in raw
                eng, opt, sched = worker.setup(name, args)
                worker.compare(ref["before"], worker.snapshot(eng))
                loss = worker.step(name, args, eng, opt, sched, 2)
                assert math.isclose(loss, ref["loss"], rel_tol=1e-5)
                worker.compare(ref["after"], worker.snapshot(eng), exact=False)
            result = {"status": "PASS"}
        except Exception as exc:
            import traceback

            result = {"status": "FAIL", "traceback": traceback.format_exc()}
            failures.append(name)
            if not saving:
                fresh = worker.make_args(
                    name, "historical_finetune", load=ckpt, finetune=True
                )
                eng, opt, sched = worker.setup(name, fresh)
                worker.compare(
                    ref["before"]["weights"], worker.snapshot(eng)["weights"]
                )
                assert not opt.state and fresh.iteration == 0
                worker.step(name, fresh, eng, opt, sched, 1)
                result["finetune_with_restored_weights"] = "PASS"
        (dest / (phase + ".json")).write_text(json.dumps(result, indent=2))
        print(name, phase, result, flush=True)
    if failures:
        raise AssertionError(f"{phase} failed for {failures}")
