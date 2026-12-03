"""Greedy acceptance walk and tau aggregation (moved from experiments/26_magicvq/tau_eval.py walk / main, lb_tau.py and
mt_tau.py agg_turns, restructure step 2c).

walk(matches, gamma, T): rounds of gamma draft steps along the target path; matches[m][i] = draft step m + 1 at query i
equals the target; a round accepts the longest matching prefix a (<= gamma) and emits a + 1 tokens.
Returns (T, rounds, accepted); tau(gamma) = T / rounds (tokens per round).
"""
from __future__ import annotations


def walk(matches, gamma, T):
    i, iters, acc = 0, 0, 0
    while i < T:
        a = 0
        while a < gamma and i + a < T and matches[a][i + a]:
            a += 1
        acc += a; iters += 1; i += a + 1
    return T, iters, acc


def draft_stats(pr, tgt, gammas, N, dump=False, f32=False):
    """per-draft record: match_rate_step [G], (matches [G][N] if dump), g<gamma> walks (and g<gamma>_f32 = the walk
    over the first min(N, 32) positions, multi-turn)"""
    mt = (pr == tgt[None])  # [G, N]
    matches = mt.tolist()
    d = {"match_rate_step": mt.float().mean(1).tolist()}
    if dump:  # per-position step-m matches (for replaying acceptance in the e2e timing loop)
        d["matches"] = [[int(x) for x in row] for row in matches]
    for g in gammas:
        d[f"g{g}"] = walk(matches, g, N)
        if f32:
            d[f"g{g}_f32"] = walk(matches, g, min(N, 32))
    return d


def agg_sets(per_prompt, sets, specs, gammas, G):
    """tau_eval.py: per prompt set -> n_prompts, mean_P / mean_N, alpha_step, tau_g<gamma> (+ per-prompt min / max)"""
    agg = {}
    for sname in sets:
        per = [r for r in per_prompt if r["set"] == sname]
        if not per:
            continue
        agg[sname] = {"n_prompts": len(per), "mean_P": sum(r["P"] for r in per) / len(per),
                      "mean_N": sum(r["N"] for r in per) / len(per),
                      "target_tf_vs_gen": sum(r["target_tf_vs_gen"] for r in per) / len(per), "drafts": {}}
        for n in specs:
            A = {"alpha_step": [sum(r["drafts"][n]["match_rate_step"][m] * r["N"] for r in per) / sum(r["N"] for r in per)
                                for m in range(G)]}
            for g in gammas:
                if g <= G:
                    toks = sum(r["drafts"][n][f"g{g}"][0] for r in per)
                    its = sum(r["drafts"][n][f"g{g}"][1] for r in per)
                    per_tau = [r["drafts"][n][f"g{g}"][0] / r["drafts"][n][f"g{g}"][1] for r in per]
                    A[f"tau_g{g}"] = toks / its
                    A[f"tau_g{g}_per_prompt_min_max"] = [min(per_tau), max(per_tau)]
            agg[sname]["drafts"][n] = A
    return agg


def agg_task(res, specs, gammas, G):
    """lb_tau.py: one task -> n_prompts / n_skipped, mean_P / mean_N, alpha_step, tau_g<gamma> (+ per prompt)"""
    per = res["per_prompt"]
    agg = {"n_prompts": len(per), "n_skipped": len(res["skipped"]), "mean_P": sum(r["P"] for r in per) / max(1, len(per)),
           "mean_N": sum(r["N"] for r in per) / max(1, len(per)), "drafts": {}}
    if per:
        agg["target_tf_vs_gen"] = sum(r["target_tf_vs_gen"] for r in per) / len(per)
        for n in specs:
            A = {"alpha_step": [sum(r["drafts"][n]["match_rate_step"][m] * r["N"] for r in per) / sum(r["N"] for r in per)
                                for m in range(G)]}
            for g in gammas:
                toks = sum(r["drafts"][n][f"g{g}"][0] for r in per)
                its = sum(r["drafts"][n][f"g{g}"][1] for r in per)
                A[f"tau_g{g}"] = toks / its
                A[f"tau_g{g}_per_prompt"] = [r["drafts"][n][f"g{g}"][0] / r["drafts"][n][f"g{g}"][1] for r in per]
            agg["drafts"][n] = A
    return agg


def agg_turns(recs, specs, gammas, G):
    """recs: list of turn records with drafts -> {n_turns, mean_N, target score, drafts: tau_g*, alpha_step}."""
    recs = [r for r in recs if "drafts" in r]
    out = {"n_turns": len(recs)}
    if not recs:
        return out
    out["mean_N"] = sum(r["N"] for r in recs) / len(recs)
    sc = [r["score"] for r in recs if r["score"] is not None]
    out["target_score_mean"] = sum(sc) / len(sc) if sc else None
    out["target_ref_in_pred"] = sum(r["ref_in_pred"] for r in recs) / len(recs)
    out["target_tf_vs_gen"] = sum(r["target_tf_vs_gen"] for r in recs) / len(recs)
    out["drafts"] = {}
    for n in specs:
        A = {"alpha_step": [sum(r["drafts"][n]["match_rate_step"][m] * r["N"] for r in recs) / sum(r["N"] for r in recs)
                            for m in range(G)]}
        for g in gammas:
            for suf in ("", "_f32"):
                toks = sum(r["drafts"][n][f"g{g}{suf}"][0] for r in recs)
                its = sum(r["drafts"][n][f"g{g}{suf}"][1] for r in recs)
                A[f"tau_g{g}{suf}"] = toks / its
            # cap = tau of a draft that matches everywhere (rounds are cut at the end of each short answer)
            A[f"tau_g{g}_cap"] = sum(r["N"] for r in recs) / sum(-(-r["N"] // (g + 1)) for r in recs)
        out["drafts"][n] = A
    return out
