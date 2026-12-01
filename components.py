import json

import deepspeed
import torch
from megatron import checkpointing, mpu, training
from megatron.model.norms import RMSNorm
from megatron.model.router import SinkhornRouter, TopKTokenChoiceRouter
from megatron.model.transformer import ParallelLinear
from megatron.model.word_embeddings import Embedding
from profiles import ROOT


class SelectorModel(torch.nn.Module):
    def __init__(self, args, index):
        super().__init__()
        init = torch.nn.init.xavier_uniform_
        width = args.hidden_size
        self.emb = Embedding(
            args, width, 32, 32, 0.0, init, num_tokentypes=2 if index % 2 == 0 else 0
        )
        if index % 2:
            self.emb.add_tokentype_embeddings(2)
        self.norm = RMSNorm(width, bias=True)
        self.proj = torch.nn.Linear(width, width)
        self.router = (TopKTokenChoiceRouter if index % 2 else SinkhornRouter)(
            args, init
        )
        self.out = ParallelLinear(args, init_method=init)
        self.scalar = torch.nn.Parameter(torch.ones(()))
        self.vector = torch.nn.Parameter(torch.ones(width))
        self.always_exempt = torch.nn.Parameter(torch.eye(width))
        self.always_exempt._no_weight_decay = True

    def forward(self, i):
        ids = (torch.arange(8, device=self.scalar.device) + i)[None, :]
        x = self.emb(ids, ids - 1, ids % 2)
        x = self.norm(x * self.vector + torch.matmul(x, self.always_exempt))
        gates, _ = self.router(x)
        x = self.proj(x) * self.scalar + gates.reshape(1, 8, 1) * x
        logits, _ = self.out(x)
        return torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), (ids + 1).flatten()
        )


def feature_engine(args, name, audit):
    model = SelectorModel(args, int(name.rsplit("_", 1)[1])).cuda()
    probe, groups = training.get_optimizer(model, args)
    rates = audit(model, args, groups, name)
    (ROOT / name / "groups-0.json").write_text(json.dumps(rates, indent=2))
    # An all-zero first gradient isolates decoupled decay from Adam's adaptive update.
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(0.75)
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    probe.step()
    for n, p in model.named_parameters():
        expected = 0.75 * (1 - args.optimizer["params"]["lr"] * rates[n])
        torch.testing.assert_close(p, torch.full_like(p, expected), rtol=0, atol=1e-7)
    # Use independent, nonsymmetric weights and a fresh optimizer for actual training.
    model = SelectorModel(args, int(name.rsplit("_", 1)[1])).cuda()
    opt, _ = training.get_optimizer(model, args)
    sched = training.get_learning_rate_scheduler(opt, args)
    eng, opt, _, sched = deepspeed.initialize(
        model=model,
        optimizer=opt,
        lr_scheduler=sched,
        args=args,
        mpu=mpu,
        dist_init_required=False,
    )
    args.iteration = (
        checkpointing.load_checkpoint(args, eng, opt, sched, iteration=1)
        if args.load
        else 0
    )
    return eng, opt, sched
