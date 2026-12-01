"""Exercise validation through the user-facing YAML configuration reader."""

from copy import deepcopy
import json

import yaml
from megatron.neox_arguments import NeoXArgs
from profiles import BASE, ROOT, COMBOS

folder = ROOT / "validation"
folder.mkdir(exist_ok=True)
tests = {}
for name, cfg in COMBOS.items():
    selected = cfg["weight_decay_exclude"]
    if ("input_embeddings" in selected) != ("output_layer" in selected):
        tests["invalid_tied_" + name] = (
            dict(cfg, no_weight_tying=False),
            "tied embeddings",
        )
assert len(tests) == 64
tests.update(
    {
        "zero_omitted": ({"weight_decay": 0.0}, None),
        "zero_null": ({"weight_decay": 0.0, "weight_decay_exclude": None}, "is 0"),
        "zero_empty": ({"weight_decay": 0.0, "weight_decay_exclude": []}, "is 0"),
        "zero_nonempty": (
            {"weight_decay": 0.0, "weight_decay_exclude": ["biases"]},
            "is 0",
        ),
        "unknown": ({"weight_decay_exclude": ["unknown"]}, "Unknown"),
        "rotary_position": (
            {"pos_emb": "rotary", "weight_decay_exclude": ["position_embeddings"]},
            "requires learned",
        ),
        "sinusoidal_position": (
            {"pos_emb": "sinusoidal", "weight_decay_exclude": ["position_embeddings"]},
            "requires learned",
        ),
        "dense_router": ({"weight_decay_exclude": ["router"]}, "mixture-of-experts"),
    }
)
results = {}
for name, (updates, error) in tests.items():
    cfg = deepcopy(BASE)
    cfg.update(global_num_gpus=1, **updates)
    path = folder / (name + ".yml")
    path.write_text(yaml.safe_dump(cfg))
    try:
        args = NeoXArgs.from_ymls([str(path)])
    except ValueError as exc:
        assert error and error in str(exc), (name, exc)
        results[name] = str(exc)
    else:
        assert error is None and args.weight_decay_exclude is None, name
        results[name] = "accepted"
(folder / "results.json").write_text(json.dumps(results, indent=2))
print(f"{len(results)} YAML validation cases passed")
