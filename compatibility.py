"""Load real equal-shaped-table checkpoints with changed, reordered and legacy policies."""

import json
import shutil
import torch
from profiles import ROOT
import __main__ as worker


def check():
    records = {}

    def record(name, action):
        action()
        records[name] = "PASS"
        (ROOT / "compatibility.json").write_text(json.dumps(records, indent=2))

    def legacy(source):
        target = ROOT / ("legacy-" + source)
        shutil.copytree(ROOT / source / "checkpoint", target, dirs_exist_ok=True)
        paths = list(target.rglob("*model_states.pt"))
        assert paths
        for p in paths:
            state = torch.load(p, map_location="cpu")
            assert "weight_decay_exclude" in state
            del state["weight_decay_exclude"]
            torch.save(state, p)
        return str(target)

    def load(source, variant, changes, *, reject=False, legacy_path=None):
        args = worker.make_args(
            source,
            "compat-" + variant,
            load=legacy_path or str(ROOT / source / "checkpoint"),
            **changes
        )

        def create():
            return worker.setup(source, args)

        if reject:
            try:
                create()
            except ValueError as exc:
                assert "Cannot resume optimizer state" in str(exc), exc
                if legacy_path:
                    assert "unrecorded" in str(exc)
            else:
                raise AssertionError("incompatible optimizer state accepted")
            return
        eng, opt, sched = create()
        ref = torch.load(ROOT / source / "reference-0.pt", map_location="cpu")
        restored = worker.snapshot(eng)
        worker.compare(ref["before"]["weights"], restored["weights"])
        if args.finetune:
            assert args.iteration == 0 and not opt.state
            worker.step(source, args, eng, opt, sched, 1)
        elif args.no_load_optim:
            assert args.iteration == 1 and not opt.state
            eng.eval()
            with torch.no_grad():
                loss, _ = worker.training.forward_step(
                    iter(worker.batch(args, 2)), eng, args, None
                )
                assert loss.isfinite()
        else:
            worker.compare(ref["before"], restored)
            worker.step(source, args, eng, opt, sched, 2)
            worker.compare(ref["after"], worker.snapshot(eng), exact=False)

    ref = torch.load(ROOT / "input_embeddings" / "reference-0.pt", map_location="cpu")[
        "before"
    ]["optimizer"]
    moments = [
        v
        for k, v in ref.items()
        if k[-1] == "exp_avg"
        and ("word_embeddings.weight" in k[0] or "position_embeddings.weight" in k[0])
    ]
    assert (
        len(moments) == 2
        and moments[0].shape == moments[1].shape
        and not torch.equal(*moments)
    )
    swap = {"weight_decay_exclude": ["position_embeddings"]}
    record(
        "equal_shape_swap_rejected",
        lambda: load("input_embeddings", "swap", swap, reject=True),
    )
    record(
        "finetune_with_new_policy",
        lambda: load("input_embeddings", "finetune", dict(swap, finetune=True)),
    )
    record(
        "model_only_with_new_policy",
        lambda: load("input_embeddings", "module_only", dict(swap, no_load_optim=True)),
    )
    for source, reject in [
        ("default", False),
        ("zero", False),
        ("input_embeddings", True),
    ]:
        path = legacy(source)
        record(
            "legacy_" + source,
            lambda: load(source, "legacy", {}, reject=reject, legacy_path=path),
        )
