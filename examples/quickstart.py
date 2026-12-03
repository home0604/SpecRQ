"""Quick start: build attention backends by name and run AR + a few spec-dec rounds on one short prompt (1 GPU).

  python examples/quickstart.py                                  # ar, stream512:3, vqph4o4b128kvL1+r128:3, 2k-token prompt
  python examples/quickstart.py --configs ar recent512:3 --attn_module examples/attn_recent.py

What it does (the same library calls as experiments/26_magicvq/e2e_real.py, without its records / options):
  1. load Llama-3.1-8B-Instruct (paths.model) as one tensor-parallel shard (world size 1)
  2. prefill the first --ctx tokens of a PG-19 prompt of the bundle into the bf16 target cache
  3. AR: --gen greedy tokens (the reference output)
  4. per draft config '<name>:<gamma>': specrq.attn.make(name) -> build() from the target cache -> spec-dec loop
     (gamma draft steps, one verify, greedy acceptance); prints tokens / s, tau (tokens per round) and the first token
     where the output differs from AR (None = identical). Greedy spec-dec reproduces AR up to bf16 near-ties: the verify
     (gamma + 1 rows) and the AR step (1 row) can round a near-tie differently (configs/specdec_rules.md)
A short prompt and bf16 draft weights: the speeds here are a smoke test, not the reported numbers (README Results).
"""
import argparse
import json
import os
import socket
import statistics
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

import specrq.attn as A  # noqa: E402
from specrq import paths as SP  # noqa: E402
from specrq.attn.rq import RQCodebook  # noqa: E402
from specrq.specdec import loop as L  # noqa: E402
from specrq.specdec import model as M  # noqa: E402


def main():
    A.load_plugins()  # --attn_module FILE / env SR_ATTN_MODULES
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", default=["ar", "stream512:3", "vqph4o4b128kvL1+r128:3"])
    ap.add_argument("--ctx", type=int, default=2048, help="prompt tokens (first ctx tokens of the prompt)")
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--prompts", default=os.path.join(SP.get("e2e_real"), "prompts_pg19_ctx8192.json"))
    ap.add_argument("--reps", type=int, default=1, help="timed repetitions (after one warm-up)")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    with socket.socket() as s:  # single-process "distributed" group: the loop's collectives become no-ops
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    torch.cuda.set_device(0)

    ids = json.load(open(a.prompts))[0]["ids"][:a.ctx]
    m = L.Shard()  # target weights (bf16); the draft uses the same weights here
    gammas = [int(c.split(":")[1]) for c in a.configs if c != "ar"]
    T = -(-(len(ids) + a.gen + 2 * max(gammas + [1]) + 2) // 64) * 64
    st = L.State(m, 1, T, a.gen, max(gammas + [1]))
    qlast = [[None] for _ in range(M.NL)]  # last prompt queries per layer (SnapKV selection reads them)
    g0 = torch.zeros(1, dtype=torch.int64, device="cuda")
    g0[0] = L.prefill(m, st.tc, 0, torch.tensor(ids, device="cuda"), qlast)
    st.set_prompts([len(ids)], g0)
    cb = RQCodebook(m, os.path.join(SP.get("cb_dir"), "cb_d8K256x2_post_cn_greedy.pt")) \
        if any(c.startswith("vqpL") or c.startswith("hyb") for c in a.configs) else None  # old 'p' drafts only

    ar = None
    for c in a.configs:
        if c == "ar":
            r, out = L.run_ar(m, st, a.reps)
            ar = out[0].tolist()
            print(f"[ar] {statistics.median(x['tok_per_s'] for x in r['runs']):.1f} tok/s", flush=True)
            continue
        name, g = c.split(":")
        d = A.make(name, m, st, cb)  # config name -> attention backend (registry: specrq.attn)
        d.build(st.tc, qlast)  # draft structures from the target cache (selection / VQ codes)
        r, out, _ = L.run_spec(m, st, d, int(g), a.reps, ("all_active",))
        aa = r["all_active"]
        row = aa["out"][0]
        n = min(len(row), len(ar or []))
        div = next((i for i in range(n) if row[i] != ar[i]), None) if ar is not None else "n/a"
        print(f"[{c}] {type(d).__name__} ({d.kind}): {statistics.median(x['tok_per_s'] for x in aa['runs']):.1f} tok/s, "
              f"tau {aa['tau']:.2f}, first divergence vs AR: {div} (of {n} tokens)", flush=True)
        d.free()
    if ar is not None:
        from transformers import AutoTokenizer
        print("AR continuation:", repr(AutoTokenizer.from_pretrained(SP.get("model")).decode(ar)[:300]))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
