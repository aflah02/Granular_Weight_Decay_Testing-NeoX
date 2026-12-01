"""Run inside torchrun. The save and resume phases use separate interpreters."""

import gc
import json
import math
import os
import sys
import traceback
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import deepspeed
import torch
import torch.distributed as dist
from megatron import training, mpu, checkpointing
from megatron.initialize import initialize_megatron
from megatron.model.transformer import ParallelTransformerLayer
from megatron.neox_arguments import NeoXArgs
from megatron.utils import Timers
from profiles import BASE, COMBOS, DEFAULT, PROFILES, GPT_MASKS, ROOT

RANK = int(os.environ["RANK"])
WORLD = int(os.environ["WORLD_SIZE"])


def make_args(name, phase, **overrides):
    cfg = deepcopy(BASE)
    cfg.update(deepcopy((COMBOS | GPT_MASKS | PROFILES)[name]))
    cfg.update(global_num_gpus=WORLD)
    if cfg.get("train_impl") == "rm":
        cfg.pop("data_path")
        for split in ("train", "valid", "test"):
            for sign in ("pos", "neg"):
                cfg[f"{sign}_{split}_data_paths"] = ["fixture"]
                cfg[f"{sign}_{split}_label_data_paths"] = ["fixture_labels"]
        cfg["train_micro_batch_size_per_gpu"] = 2
    folder = ROOT / name
    path = str(folder / "checkpoint")
    cfg.update(
        save=path if phase == "save" else None, load=path if phase != "save" else None
    )
    if phase == "resume" and cfg.get("weight_decay_exclude"):
        # Equivalent lists must load irrespective of ordering and duplicate entries.
        cfg["weight_decay_exclude"] = (
            list(reversed(cfg["weight_decay_exclude"]))
            + cfg["weight_decay_exclude"][:1]
        )
    cfg.update(overrides)
    folder.mkdir(exist_ok=True)
    if RANK == 0:
        (folder / (phase + "-config.json")).write_text(json.dumps(cfg, indent=2))
    args = NeoXArgs.from_dict(cfg)
    args.configure_distributed_args()
    args.build_tokenizer()
    return args


def reference_roles(model, name, p, args):
    owner, _, leaf = name.rpartition(".")
    module = model.get_submodule(owner)
    roles = set()
    if (
        isinstance(module, torch.nn.LayerNorm)
        or type(module).__name__ in ("RMSNorm", "ScaleNorm")
        or leaf in ("layer_norm_weight", "layer_norm_bias")
    ):
        roles.add("norms")
    if leaf in ("bias", "offset", "fc1_bias", "fc2_bias", "layer_norm_bias"):
        roles.add("biases")
    if len(getattr(p, "ds_shape", p.shape)) < 2:
        roles.add("non_matrix")
    if ".word_embeddings." in "." + name or ".tokentype_embeddings." in "." + name:
        roles.add("input_embeddings")
        if not args.no_weight_tying and ".word_embeddings." in "." + name:
            roles.add("output_layer")
    if ".position_embeddings." in "." + name or ".rpe." in "." + name:
        roles.add("position_embeddings")
    if ".rm_linear." in "." + name or ".final_linear." in "." + name:
        roles.add("output_layer")
    if ".router." in "." + name:
        roles.add("router")
    return roles


def audit(model, args, groups, case):
    params = dict(model.named_parameters())
    by_id = {id(p): n for n, p in params.items() if p.requires_grad}
    hidden = {
        id(p)
        for m in model.modules()
        if isinstance(m, ParallelTransformerLayer)
        for p in m.parameters()
    }
    policy = set(args.weight_decay_exclude or ())
    rates = {}
    for group in groups:
        for p in group["params"]:
            name = by_id[id(p)]
            assert name not in rates
            roles = reference_roles(model, name, p, args)
            expected = (
                0.0 if roles & policy or name == "always_exempt" else args.weight_decay
            )
            if (
                args.mup_independent_weight_decay
                and id(p) in hidden
                and len(getattr(p, "ds_shape", p.shape)) >= 2
            ):
                expected *= args.hidden_size / args.mup_base_hidden_size
            actual = group["weight_decay"]
            assert actual == expected, (case, name, roles, actual, expected)
            rates[name] = actual
    if args.no_load_optim:
        assert len(rates) == 1
        if case == "pp2" and RANK == 1:
            assert next(iter(rates.values())) == 0 and all(
                reference_roles(model, n, p, args) & policy for n, p in params.items()
            ), list(params)
    else:
        assert set(rates) == set(by_id.values())
    if args.te_layernorm_mlp:
        assert any(type(m).__name__ == "TELayerNormMLP" for m in model.modules())
        for leaf in ("layer_norm_weight", "layer_norm_bias", "fc1_bias", "fc2_bias"):
            assert any(n.endswith("." + leaf) for n in rates), leaf
    if case in ("input_embeddings", "position_embeddings"):
        sizes = [
            tuple(p.shape)
            for n, p in params.items()
            if any(
                s in n for s in ("word_embeddings.weight", "position_embeddings.weight")
            )
        ]
        assert len(sizes) == 2 and sizes[0] == sizes[1], sizes
    if case.startswith("router_"):
        assert any(".router." in n for n in rates), list(rates)
    return rates


def setup(name, args):
    if name in COMBOS:
        from components import feature_engine

        return feature_engine(args, name, audit)
    real = training.get_optimizer

    def checked(model, neox_args, **kw):
        opt, groups = real(model, neox_args, **kw)
        rates = audit(model, neox_args, groups, name)
        label = "groups-model-only" if neox_args.no_load_optim else "groups"
        output = ROOT / name / f"{label}-{RANK}.json"
        if not output.exists():
            output.write_text(json.dumps(rates, indent=2))
        return opt, groups

    with patch.object(training, "get_optimizer", checked):
        return training.setup_model_and_optimizer(
            args, iteration=1 if args.load else None
        )[:3]


def snapshot(engine):
    def cpu(t):
        return t.detach().cpu().clone()

    names = {id(p): n for n, p in engine.module.named_parameters()}
    model = {
        n: cpu(p.ds_tensor if hasattr(p, "ds_tensor") else p)
        for n, p in engine.module.named_parameters()
    }
    wrapper = engine.optimizer
    base = getattr(wrapper, "optimizer", wrapper)
    opt = {}
    for i, g in enumerate(base.param_groups):
        for j, p in enumerate(g["params"]):
            key = names.get(id(p), f"flat-group-{i}-{j}")
            for k, v in base.state.get(p, {}).items():
                opt[(key, k)] = cpu(v) if torch.is_tensor(v) else v
        for k in ("lr", "eps", "weight_decay", "lr_scale", "step"):
            if k in g:
                opt[("group", i, k)] = g[k]
    for attr in (
        "single_partition_of_fp32_groups",
        "fp32_partitioned_groups_flat",
        "fp32_groups_flat",
    ):
        for i, p in enumerate(getattr(wrapper, attr, []) or []):
            opt[(attr, i)] = cpu(p)
    return {"weights": model, "optimizer": opt, "step": engine.global_steps}


def compare(want, got, exact=True):
    assert want.keys() == got.keys(), (
        want.keys() - got.keys(),
        got.keys() - want.keys(),
    )
    for k, x in want.items():
        y = got[k]
        if isinstance(x, dict):
            compare(x, y, exact)
        elif torch.is_tensor(x):
            try:
                torch.testing.assert_close(
                    x, y, rtol=0 if exact else 3e-5, atol=0 if exact else 3e-7
                )
            except AssertionError as e:
                raise AssertionError(f"{k}: {e}") from e
        else:
            assert x == y, (k, x, y)


def batch(args, step):
    data_rank = mpu.get_data_parallel_rank()
    rng = torch.Generator().manual_seed(617 + step * 13 + data_rank)
    for _ in range(args.gradient_accumulation_steps):
        size = (args.train_micro_batch_size_per_gpu, args.seq_length + 1)
        tokens = torch.randint(2, 510, size, generator=rng)
        if args.train_impl == "rm":
            labels = torch.full_like(tokens, -100)
            labels[:, -1] = 1
            yield {
                "pos": tokens,
                "neg": tokens.flip([-1]),
                "pos_label": labels,
                "neg_label": labels,
            }
        else:
            yield {"text": tokens}


def step(name, args, engine, opt, sched, i):
    if name in COMBOS:
        loss = engine(i)
        engine.backward(loss)
        engine.step()
        value = loss.item()
    else:
        args.iteration = i - 1
        met, skipped = training.train_step(
            args, Timers(False, None, None), batch(args, i), engine, opt, sched
        )
        assert not skipped
        value = met["lm_loss"].item()
    assert math.isfinite(value) and engine.global_steps == i, (
        value,
        engine.global_steps,
        i,
    )
    return value


def run(name, phase):
    path = ROOT / name
    a = make_args(name, phase)
    eng, opt, sched = setup(name, a)
    eng.train()
    if name == "zero3":
        # DeepSpeed has now partitioned the sequential model on both data ranks.
        sharded = [
            p
            for p in eng.module.parameters()
            if hasattr(p, "ds_id")
            and len(p.ds_shape) == 2
            and p.ds_tensor.numel() < p.ds_numel
        ]
        assert sharded, "expected matrices split across data ranks"
        from megatron.model.parameterization import get_param_groups

        audit(eng.module, a, get_param_groups(eng.module, a), name)
    file = path / f"reference-{RANK}.pt"
    if phase == "save":
        initial = snapshot(eng)["weights"]
        first = step(name, a, eng, opt, sched, 1)
        before = snapshot(eng)
        changed = [
            k for k, v in before["weights"].items() if not torch.equal(initial[k], v)
        ]
        if name.startswith("pp2"):
            base = getattr(eng.optimizer, "optimizer", eng.optimizer)
            alignment = {
                "loss": first,
                "changed": changed,
                "param_groups": [len(g["params"]) for g in base.param_groups],
                "master_group_sizes": [
                    len(g["params"]) for g in getattr(base, "param_groups_master", [])
                ],
                "state_entries": len(base.state),
            }
            (path / f"update-rank{RANK}.json").write_text(
                json.dumps(alignment, indent=2)
            )
        assert (
            changed
        ), f"rank {RANK} completed an optimizer step without updating any weights"
        assert any(
            torch.is_tensor(v) and v.numel() and v.count_nonzero().item()
            for v in before["optimizer"].values()
        )
        checkpointing.save_checkpoint(a, 1, eng, opt, sched)
        second = step(name, a, eng, opt, sched, 2)
        torch.save(
            dict(before=before, after=snapshot(eng), losses=[first, second]), file
        )
    else:
        assert a.iteration == 1
        ref = torch.load(file, map_location="cpu")
        if name == "pp2_tied":
            diagnose_tied_table(path, ref, a, eng, opt, sched)
            return
        compare(ref["before"], snapshot(eng))
        loss = step(name, a, eng, opt, sched, 2)
        assert math.isclose(loss, ref["losses"][1], rel_tol=1e-5, abs_tol=1e-6), (
            loss,
            ref["losses"],
        )
        compare(ref["after"], snapshot(eng), exact=False)
    if name == "pp2" and phase == "resume":
        inf = make_args(
            name,
            "module-only",
            no_load_optim=True,
            weight_decay_exclude=["norms", "biases", "output_layer"],
        )
        frozen, _, _ = setup(name, inf)
        frozen.eval()
        assert inf.iteration == 1
        with torch.no_grad():
            loss, _ = training.forward_step(batch(inf, 2), frozen, inf, None)
        assert math.isclose(loss.item(), ref["losses"][1], rel_tol=1e-5)
    dist.barrier()


def diagnose_tied_table(path, ref, args, eng, opt, sched):
    # The output stage uses only word_embeddings for the LM head. Check the
    # checkpoint's copy of the unused position table without hiding discrepancies.
    name = "tied_modules.embed.position_embeddings.weight"
    details = {}

    def check_slice(label, observed, expected, exact):
        left = observed["weights"].copy()
        right = expected["weights"].copy()
        if RANK == 1:
            table = left.pop(name)
            own = right.pop(name)
            details[label + "_output_table_max_abs_diff"] = (
                (table - own).abs().max().item()
            )
            if label == "restore":
                stage0 = torch.load(path / "reference-0.pt", map_location="cpu")[
                    "before"
                ]["weights"][name]
                details["loaded_table_equals_input_stage"] = torch.equal(table, stage0)
        compare(dict(observed, weights=left), dict(expected, weights=right), exact)

    check_slice("restore", snapshot(eng), ref["before"], True)
    loss = step("pp2_tied", args, eng, opt, sched, 2)
    assert math.isclose(loss, ref["losses"][1], rel_tol=1e-5, abs_tol=1e-6)
    check_slice("next_update", snapshot(eng), ref["after"], False)
    details.update(
        loss=loss,
        uninterrupted_loss=ref["losses"][1],
        active_weights_and_optimizer="PASS",
    )
    (path / f"tied-diagnostic-rank{RANK}.json").write_text(
        json.dumps(details, indent=2)
    )
    dist.barrier()
    assert details.get("restore_output_table_max_abs_diff", 0) == 0, details


def main():
    phase, *names = sys.argv[1:]
    first = "default" if phase == "compat" else names[0]
    init = make_args(first, "bootstrap", load=None)
    initialize_megatron(init)
    print(
        "ENV",
        torch.__version__,
        deepspeed.__version__,
        torch.cuda.get_device_name(),
        flush=True,
    )
    if phase.startswith("historical_"):
        from historical import check

        check(phase)
    elif phase == "compat":
        from compatibility import check

        check()
    else:
        failures = []
        for name in names:
            try:
                run(name, phase)
                status = "PASS"
            except Exception:
                status = traceback.format_exc()
                failures.append(name)
            (ROOT / name / f"{phase}-rank{RANK}.txt").write_text(status + "\n")
            print("CASE", phase, name, status, flush=True)
            if failures and WORLD > 1:
                raise RuntimeError(status)
            gc.collect()
        if failures:
            raise RuntimeError(f"Failed {phase}: {failures}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
