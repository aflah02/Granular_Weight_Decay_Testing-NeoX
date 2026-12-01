from itertools import combinations
from pathlib import Path

ROOT = Path("/results")
SELECTORS = [
    "norms",
    "biases",
    "non_matrix",
    "input_embeddings",
    "position_embeddings",
    "output_layer",
    "router",
]
DEFAULT = ["norms", "biases"]
BASE = dict(
    num_layers=2,
    hidden_size=64,
    num_attention_heads=4,
    seq_length=16,
    max_position_embeddings=512,
    attention_config=[[["global"], 2]],
    pos_emb="learned",
    no_weight_tying=True,
    precision="fp32",
    pipe_parallel_size=0,
    model_parallel_size=1,
    tokenizer_type="CharLevelTokenizer",
    user_script="train.py",
    data_path="fixed-token-fixture",
    pack_impl="unpacked",
    optimizer={"type": "Adam", "params": {"lr": 0.002}},
    zero_optimization={"stage": 0},
    weight_decay=0.2,
    train_micro_batch_size_per_gpu=1,
    gradient_accumulation_steps=1,
    train_iters=4,
    extra_save_iters=[1],
    lr_decay_iters=4,
    lr_decay_style="constant",
    warmup=0.0,
    norm="layernorm",
    use_bias_in_norms=True,
    hidden_dropout=0.0,
    attention_dropout=0.0,
    checkpoint_activations=False,
    partition_activations=False,
    scaled_upper_triang_masked_softmax_fusion=False,
    scaled_masked_softmax_fusion=False,
    bias_gelu_fusion=False,
    bias_dropout_fusion=False,
    rope_fusion=False,
    layernorm_fusion=False,
    use_wandb=False,
    seed=1234,
    log_interval=1,
)


def policy(*names, **config):
    return dict(weight_decay_exclude=list(names), **config)


PROFILES = {
    "default": {},
    "zero": {"weight_decay": 0.0},
    "empty": policy(),
    **{s: policy(s) for s in SELECTORS if s != "router"},
    "tied_both": policy("input_embeddings", "output_layer", no_weight_tying=False),
    "tied_neither": policy(no_weight_tying=False),
    "rpe": policy("position_embeddings", pos_emb="rpe"),
    "te_default": {"te_layernorm_mlp": True},
    **{
        "te_" + s: dict(te_layernorm_mlp=True, **policy(*names))
        for s, names in [
            ("empty", []),
            ("norms", ["norms"]),
            ("biases", ["biases"]),
            ("non_matrix", ["non_matrix"]),
        ]
    },
    "rm": policy("output_layer", train_impl="rm", dataset_impl="pairwise"),
    "mup": policy(
        "input_embeddings",
        "non_matrix",
        parameterization="mup",
        mup_base_hidden_size=32,
        mup_independent_weight_decay=True,
    ),
    "completep": policy(
        "output_layer",
        "non_matrix",
        parameterization="completep",
        mup_base_hidden_size=32,
        mup_base_num_layers=1,
        mup_independent_weight_decay=True,
    ),
    "sm3": policy(
        "biases", "output_layer", optimizer={"type": "SM3", "params": {"lr": 0.002}}
    ),
    "sgd": policy(
        "norms",
        "input_embeddings",
        optimizer={"type": "SGD", "params": {"lr": 0.002, "momentum": 0.9}},
    ),
    "router_sinkhorn": policy(
        "router", moe_num_experts=2, moe_router_type="sinkhorn", precision="bfloat16"
    ),
    "router_topk": policy(
        "router", moe_num_experts=2, moe_router_type="topk", precision="bfloat16"
    ),
    "tp2": policy(
        "input_embeddings", "position_embeddings", "non_matrix", model_parallel_size=2
    ),
    "pp2": policy(
        "norms",
        "biases",
        "output_layer",
        pipe_parallel_size=2,
        pipe_partition_method="uniform",
        num_layers=1,
        attention_config=[[["global"], 1]],
        gradient_accumulation_steps=2,
    ),
    "pp2_tied": policy(
        "input_embeddings",
        "output_layer",
        pipe_parallel_size=2,
        no_weight_tying=False,
        gradient_accumulation_steps=2,
    ),
    **{
        "zero"
        + str(stage): policy(
            "non_matrix",
            "input_embeddings",
            zero_optimization={
                "stage": stage,
                "reduce_bucket_size": 100000,
                "allgather_bucket_size": 100000,
            },
            precision="bfloat16",
        )
        for stage in (1, 2, 3)
    },
}
COMBOS = {
    "mask_%03d" % i: policy(*groups, moe_num_experts=2)
    for i, groups in enumerate(
        groups for size in range(8) for groups in combinations(SELECTORS, size)
    )
}
PROFILES["pp2_exempt_adam"] = dict(PROFILES["pp2"])
PROFILES["pp2_exempt_sgd"] = dict(
    PROFILES["pp2"], optimizer={"type": "SGD", "params": {"lr": 0.002, "momentum": 0.9}}
)
PROFILES["pp2"].pop("weight_decay_exclude")
PROFILES["pp2_tied_rotary"] = dict(PROFILES["pp2_tied"], pos_emb="rotary")
PROFILES["zero3"]["zero_optimization"]["stage3_param_persistence_threshold"] = 0


def world(name):
    return (
        2 if name.startswith("pp2") or name in {"tp2", "zero1", "zero2", "zero3"} else 1
    )


# A real two-expert GPT can legally select all seven groups. Tying the tables
# removes the policies that select just one side of the shared parameter.
GPT_MASKS = {}
for key, cfg in COMBOS.items():
    selected = cfg["weight_decay_exclude"]
    common = dict(cfg, precision="bfloat16", moe_router_type="sinkhorn")
    GPT_MASKS["gpt_" + key] = common
    if ("input_embeddings" in selected) == ("output_layer" in selected):
        GPT_MASKS["tied_" + key] = dict(common, no_weight_tying=False)
