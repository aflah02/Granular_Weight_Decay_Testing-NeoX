# Weight decay training and checkpoint tests

This suite checks that GPT-NeoX applies the configured weight decay during training and preserves the association between each parameter and its optimizer state across a checkpoint. It runs the checkout mounted by the launcher. All input batches are generated locally from fixed seeds. The training fixture uses the same model, optimizer, training-step, and checkpoint functions as the NeoX trainer.

## Findings from the H100 run

The runs used commit `01a3f56`, two H100 PCIe GPUs, the `gpt-neox:te` image, PyTorch `2.3.0a0+ebedce2`, DeepSpeed `0.16.5+0c91f204` and Transformer Engine `1.12.0`.

**353 of 356 training cases passed both the save and reload checks.** The passing cases include all 128 selector combinations on the compact model, all 128 untied full-GPT combinations, all 64 legal tied full-GPT combinations, two-rank tensor parallelism and all three tested ZeRO stages. The 37 existing pytest cases, 72 YAML validations and six checkpoint-policy checks also passed. The three failing training cases are described below. The summary uses the final run of each named case and gives the evidence directory for each row. [Training summary](summary.tsv) · [Full GPT runs](runs/20261201T192033Z-7Ub0tW/jobs.json) · [Pytest results](runs/20261201T191218Z-Xvb7MM/unit.log) · [YAML results](runs/20261201T192249Z-e6VFfE/validation/results.json) · [Policy checks](runs/20261201T191307Z-kJ21k0/compatibility.json)

An all-exempt output stage exposed a silent Apex FusedAdam training failure. After a finite loss of 6.281545, none of the three tensors on the last stage changed. DeepSpeed removed the empty first optimizer group. Apex retained master-group sizes of 0 and 3 and paired the remaining three-parameter group with the empty master group. The step created no per-parameter Adam state. On the identical batch, SGD updated all three tensors. Training with the default policy, then loading model-only with all three tensors exempt, succeeded and reproduced the evaluation loss. [FusedAdam state](runs/20261201T192034Z-jp4bx5/pp2_exempt_adam/update-rank1.json) · [SGD control](runs/20261201T192034Z-jp4bx5/pp2_exempt_sgd/update-rank1.json) · [Model-only pipeline load](runs/20261201T192034Z-jp4bx5/pp2/resume-rank1.txt)

Two other checks found checkpoint differences.

- With tied weights across two pipeline stages and learned absolute positions, the output-stage copy of the position table changed by up to `3.33786e-5` on load. The output head reads only the shared token weight. Both ranks’ active weights and optimizer state matched, and the resumed and uninterrupted losses were both `6.22968674`. The strict all-tensors check still fails. The rotary-position control passed. [Per-rank diagnostic](runs/20261201T192205Z-PuYzXE/pp2_tied/tied-diagnostic-rank1.json) · [Rotary control](runs/20261201T192034Z-jp4bx5/pp2_tied_rotary/resume-rank1.txt)
- A real Transformer Engine checkpoint trained on `main` at `a8f321d` with default decay failed optimizer resume. The corrected fused-layer grouping changes the number of parameters in a group, and PyTorch rejects the old optimizer state. Finetuning restored every model weight and completed an update with a fresh optimizer. Dense checkpoints from the same commit resumed with both default and disabled decay. [Fused checkpoint result](runs/20261201T192205Z-PuYzXE/historical_te_default/historical_load.json) · [Dense default](runs/20261201T192205Z-PuYzXE/historical_default/historical_load.json) · [Disabled decay](runs/20261201T192205Z-PuYzXE/historical_zero/historical_load.json)

## Running the suite

From the root of the checkout, run the following with Docker, the local `gpt-neox:te` image, and two CUDA GPUs. The training container runs offline. The [MoE build script](build_moe.sh) installs the optional pinned MoE operators into this directory for the full expert-model profiles. The prepared environment here already contains those operators.

```bash
bash logs/weight_decay_exclude_testing/run.sh
```

A run prints its output directory under `runs/`. Each invocation gets a fresh directory. The launcher mounts the checkout read-only, copies the NeoX Python package into a temporary directory for the dataset helper build, and mounts the results directory read-write. Set `GPU_DEVICES` to select the physical GPUs or `GPT_NEOX_IMAGE` to select a compatible image. The compiled MoE operators must match that image and GPU architecture.

To select a group or an individual full-model case, pass its name. Checkpoint compatibility checks use the files produced by the dense group in the same invocation.

```bash
bash logs/weight_decay_exclude_testing/run.sh dense compat
bash logs/weight_decay_exclude_testing/run.sh masks gpt_masks tied_masks
bash logs/weight_decay_exclude_testing/run.sh pp2 pp2_tied tp2 zero1 zero2 zero3
GPU_DEVICES=1 bash logs/weight_decay_exclude_testing/run.sh te_default
```

To prepare the optional MoE dependencies in a new copy of this directory, run the build in the same image as the tests. This example uses rootless Docker, which maps container UID 0 to the host user. On a rootful daemon pass the host UID and GID. The source build targets H100 compute capability 9.0. The script enables the CUDA extension build on the NVIDIA PyTorch image and uses the equivalent CUDA AMP decorators available in its PyTorch 2.3 build.

```bash
docker run --rm --user 0:0 --gpus '"device=0"' \
  --volume "$PWD/logs/weight_decay_exclude_testing:/suite" --env HOME=/tmp \
  --entrypoint bash gpt-neox:te /suite/build_moe.sh
```

## What gets tested

| Group | Cases and assertions |
| --- | --- |
| `dense` | Small two-layer NeoX models train with the omitted default, zero decay, an empty list, and individual selectors. The fixtures include independent untied token, position and output weights, both legal tied-weight choices, relative-position bias, a reward-model head with paired inputs, µP, CompleteP, SGD, SM3 and Adam. The µP and CompleteP runs check the configured per-group decay scaling. |
| Transformer Engine within `dense` | A real CUDA `TELayerNormMLP` trains and reloads under the default, empty, norm-only, bias-only, and non-matrix policies. The assertions require the fused normalization and projection parameters to be present and check their actual optimizer-group rates. |
| `masks` | All 128 subsets of the seven selectors, including overlapping groups, are exercised on a compact trainable model. It uses NeoX embedding, output and router modules with a normalization scale and offset, an ordinary vector, a zero-dimensional scalar, and an explicitly exempt matrix. The cases alternate both router implementations and both ways of creating token-type embeddings. A zero-gradient Adam step checks the observed numerical decay on every tensor before a fresh model trains on a token prediction loss. |
| `gpt_masks`, `tied_masks` | Full two-expert GPTs train on all 128 selector subsets with untied weights and all 64 legal subsets with tied weights. Each model has learned absolute position embeddings and real expert dispatch. |
| `moe` | Full models with two experts exercise the CUDA expert dispatch and grouped matrix multiplication with Sinkhorn and TopK routers. TopK is included to test its grouping and checkpoint behavior. |
| `pp2`, `pp2_tied`, `tp2` | Two-rank pipeline and tensor-parallel training. The untied pipeline partition places only the final norm and projection on the last stage. The main pipeline case trains with default exclusions, loads model-only with every output-stage tensor exempt, and evaluates a real pipeline batch. The separate `pp2_exempt_adam` and `pp2_exempt_sgd` cases train with all three tensors exempt. Tied runs cover learned and rotary positions. |
| `zero1`, `zero2`, `zero3` | Two data ranks train and restore sharded optimizer state. For stage 3 the suite inspects the original shape of real partitioned matrices and checks parameter groups again after partitioning. |
| `compat` | Equal-shaped token and learned position tables have distinct Adam first moments. Swapping their exclusions on optimizer resume must fail. Finetuning and model-only loading with changed exclusions must load the saved weights. Legacy fixtures are copies of real checkpoints with the exclusion metadata removed. Default and disabled decay may resume and a custom policy must be rejected. |
| `historical` | Trains and saves using the actual pre-feature main commit `a8f321d` in an isolated source directory, then loads those files on the branch with the same batch. Checks dense default, disabled decay and fused Transformer Engine default. If optimizer resume fails, separately tests restoring weights for finetuning. |
| `validation` | Exercises YAML files through `NeoXArgs.from_ymls`, including all 64 subsets that select just one side of a tied weight. Rejected cases must fail with the corresponding validation error. |
| `unit` | Runs the branch’s weight-decay and parameterization pytest files, including invalid inputs that must fail before training. These cover either tied selector in isolation, explicit exclusions at zero decay (including an empty list and null), an unknown group, incompatible positional embeddings and a router selection on a dense model. |

## How the tests decide whether decay is correct

**Actual optimizer groups.** The full-model worker calls NeoX’s `setup_model_and_optimizer`. It observes the groups returned by the real `get_optimizer` before DeepSpeed wraps them. The check walks the model’s named trainable parameters and independently derives their expected rate from the parameter owner, name, original dimensions, architecture and requested selectors. It verifies that every trainable parameter occurs exactly once and that every actual rate equals its expected value. For example, the learned position table in the `input_embeddings` case must retain decay even though the identically shaped token table is exempt. For the fused MLP the check requires that the actual module is a `TELayerNormMLP` and that all four normalization and bias parameters exist. The per-rank `groups-N.json` files show the assignments. [Group assertions](worker.py) · [Example assignments](runs/20261201T191307Z-kJ21k0/input_embeddings/groups-0.json)

**Numerical decay in isolation.** For each of the 128 compact-model cases, the test fills every tensor with `0.75`, sets every gradient to an explicit zero tensor, and calls the real optimizer’s first Adam step. With learning rate `0.002` and weight decay `0.2`, each decayed element must become `0.75 × (1 − 0.002 × 0.2) = 0.7497`. Every exempt element must remain `0.75`. The test compares every element with zero relative tolerance and absolute tolerance `1e-7`. This catches an optimizer that ignores correctly assigned group rates. It then constructs a fresh model and optimizer for training and checkpointing. [Numerical check](components.py)

## How training and loading are compared

1. **Build the control.** A save worker starts a fresh DeepSpeed engine. The default full GPT has two transformer layers, hidden size 64, four heads, a 512-token vocabulary and sequence length 16. For an ordinary language-model update, a CPU generator draws a row of 17 tokens using seed `617 + 13 × step + data_parallel_rank`. The NeoX batch loader shifts the row into 16 inputs and targets. Training uses the real forward pass, language-model loss, backward pass and optimizer step. Dropout is zero. The reward case uses chosen and rejected sequences with one scored position per sequence. The compact model uses sequential token IDs and its own token-prediction loss. [Model configurations](profiles.py) · [Batches and training steps](worker.py)
2. **Save after update 1.** The test checks for finite loss, the expected global step, a changed parameter and nonzero optimizer state on each rank. It records the weights and optimizer state and calls `megatron.checkpointing.save_checkpoint`. DeepSpeed writes `checkpoint/global_step1/`.
3. **Take update 2 without interruption.** The same engine trains on the next fixed batch and records its loss and resulting state as the control. Ordinary Adam snapshots include the first and second moments keyed by parameter name. The snapshot also records group settings and step counters. For ZeRO it records each rank’s local optimizer tensors, master weights exposed by the wrapper, and local parameter shards for stage 3. [Snapshot implementation](worker.py)
4. **Restart and compare before training.** A separate torchrun process builds a new engine and loads step 1 through the NeoX checkpoint loader. It reverses every explicit, nonempty selector list and repeats one entry. The global step and NeoX iteration must both be 1. Every saved weight and optimizer tensor must match exactly, including its shape and dtype. State keys and scalar group settings must also agree. A failed equality check identifies the specific tensor or group entry.
5. **Repeat update 2 after loading.** The resumed worker generates the same second batch and runs the same training step. For loss, `math.isclose` uses relative tolerance `1e-5` and absolute tolerance `1e-6`. For resulting weights and optimizer tensors, `torch.testing.assert_close` uses relative tolerance `3e-5` and absolute tolerance `3e-7`. Both branches must reach global step 2. This checks that the loaded optimizer can continue training. [Save and resume workers](worker.py)

### Worked example from the saved Adam checkpoint

The `input_embeddings` run uses untied input and output weights and learned positions. Its token and position tables are both `512 × 64`. At the same zero-based coordinate in each table, the on-disk Adam first moment identifies which optimizer history belongs to which table. The values below are rounded for display. The tests compare the original tensors.

| Table at row 5, column 36 | Actual decay | Adam first moment on disk at step 1 | Weight after step 1 | Weight after step 2 |
| --- | ---: | ---: | ---: | ---: |
| Token embedding | 0.0 | 0.0 | 0.02477130 | 0.02477130 |
| Learned position embedding | 0.2 | −0.01797642 | −0.01032584 | −0.00911702 |

The control losses were `6.25884342` and `6.20935440`. Loading the same policy restored the complete per-parameter state, and repeating update 2 passed the loss and state checks. The compatibility job then loaded the same file with only `position_embeddings` excluded. It first verified that the two saved first-moment tensors had the same shape and different contents, then required the loader to raise `Cannot resume optimizer state`. It also tested finetuning for one step with a fresh optimizer and model-only loading followed by an evaluation forward pass, checking the restored weights in both cases. [Read these tensors from the checkpoint](inspect_checkpoint.py) · [Resume result](runs/20261201T191307Z-kJ21k0/input_embeddings/resume-rank0.txt) · [Compatibility checks](compatibility.py) · [Observed outcomes](runs/20261201T191307Z-kJ21k0/compatibility.json)

### What each pipeline stage must do

The untied fixture uses one transformer layer and splits its six pipeline operations equally across two GPUs. Stage 1 owns the final norm scale, norm bias and output projection. The first control trains with the default exclusions. A fresh pipeline then loads only the saved model with all three tensors exempt, verifies the dummy optimizer contains one zero-decay parameter on stage 1, and evaluates the same second batch. Its loss must match the uninterrupted training loss. The other two controls train with the whole stage exempt and count changed tensors and optimizer state entries after the first step. Their rank-local JSON records show the exact difference between Adam and SGD. [Adam](runs/20261201T192034Z-jp4bx5/pp2_exempt_adam/update-rank1.json) · [SGD](runs/20261201T192034Z-jp4bx5/pp2_exempt_sgd/update-rank1.json)

An exploratory two-layer configuration used `pipe_partition_method: "type:embeddingpipe|normpipe"`. It made `NormPipe` the first operation on stage 1. The pipeline passed a tuple to that boundary and the first forward pass raised `NormPipe should only receive a single tensor as input`. The one-layer uniform partition above places the post-transformer unpacking operation on stage 1, giving the same three trainable tensors a valid forward input. [Partition and original traceback](runs/20261201T191307Z-kJ21k0/pp2-save.log)

## Reading the results

The published repository contains the suite, case configurations, parameter assignments, tracebacks, per-rank results, and logs. Checkpoints, tensor snapshots and compiled dependencies stay in the local testing directory. A new run regenerates them. To use a standalone clone, place it at `logs/weight_decay_exclude_testing` inside a GPT-NeoX checkout that contains the feature and its pre-feature main commit. [Tested NeoX revision](https://github.com/aflah02/gpt-neox/tree/01a3f56)

Each run contains `commit.txt`, job exit codes and durations in `jobs.json`, and a log per group and phase. Each case saves its configs, parameter rates, a real `checkpoint/global_step1/` directory, the uninterrupted reference for each rank, and `save-rankN.txt` and `resume-rankN.txt`. Successful case files contain `PASS`. Failures retain the Python traceback. The compatibility job writes `compatibility.json`. Pytest writes `unit.xml` and `unit.log`. The launcher returns a nonzero exit code for any failed job, including the reproducible failures above.
