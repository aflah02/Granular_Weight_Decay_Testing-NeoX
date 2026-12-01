"""Show the named Adam moments and weights behind the README's worked example."""
import json
from pathlib import Path
import sys

import torch

case = Path(sys.argv[1]) / "input_embeddings"
ref = torch.load(case / "reference-0.pt", map_location="cpu")
saved = torch.load(case / "checkpoint/global_step1/mp_rank_00_model_states.pt", map_location="cpu")
rates = json.loads((case / "groups-0.json").read_text())
print("policy", saved["weight_decay_exclude"], "losses", ref["losses"])
position_name = next(n for n in rates if n.endswith("position_embeddings.weight"))
position_moment = ref["before"]["optimizer"][(position_name, "exp_avg")]
i, j = divmod(int(position_moment.abs().argmax()), position_moment.shape[1])
for name in rates:
    if not name.endswith(("word_embeddings.weight", "position_embeddings.weight")):
        continue
    first = ref["before"]["optimizer"][(name, "exp_avg")]
    on_disk = [s["exp_avg"] for s in saved["optimizer"]["state"].values()
               if "exp_avg" in s and torch.equal(s["exp_avg"], first)]
    assert len(on_disk) == 1
    before = ref["before"]["weights"][name]
    assert torch.equal(before, saved["module"][name])
    after = ref["after"]["weights"][name]
    print(name, tuple(first.shape), "rate", rates[name], "coordinate", (i, j),
          "on_disk_first_moment", on_disk[0][i,j].item(),
          "weight_step1", before[i,j].item(), "weight_step2", after[i,j].item())
