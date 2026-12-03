"""SCBench per-turn scorers for the target's answers (pure python; no import of the official code).

Functions copied verbatim from github.com/microsoft/MInference @ eaa226e scbench/compute_scores.py (the per-turn task
-> scorer map of compute_scores(): Multiturnbench_to_Infinitebench + get_score_one's NAME_TO_SCORE_GETTER). Tasks
whose official scorer needs extra packages are NOT scored here (score None): scbench_summary (rougeLsum via
`evaluate`), scbench_repoqa (repo_qa_utils.compute_score: tree_sitter + needle similarity), and those subtasks of the
mixed tasks. pred = the official prediction text: tokenizer.decode of the generated ids up to (excluding) the first end
token, at most the official max_new_tokens of the (sub)task (greedy, so a prefix of a longer generation).
"""
import re

# ---- verbatim from compute_scores.py @ eaa226e


def string_match_all(pred, ref, model_name=""):
    score = sum([1.0 if r.lower() in pred.lower() else 0.0 for r in ref]) / len(ref)
    return round(score, 2)


def first_int_match(prediction):
    pred_list = re.split("[^0-9]", prediction)
    pred_value = ""
    for item in pred_list:
        if item != "":
            pred_value = item
            break
    return pred_value


def get_score_one_kv_retrieval(pred, label, model_name: str) -> bool:
    # for c in ["\n", ":", '"', "'", ".", ",", "?", "!", "{", "}", "</s>", "The", "To"]:
    #     pred = pred.replace(c, " ")
    # words = pred.split()
    return label in pred


def get_score_one_passkey(pred, label, model_name: str) -> bool:
    if isinstance(label, list):
        label = label[0]
    return label == first_int_match(pred)


def get_score_one_math_find(pred, label, model_name: str) -> bool:
    if isinstance(label, list):
        # In math_find, there is always only one label.
        label = label[0]
    if isinstance(label, int):
        # Find first int or float
        first_num = re.search(r"\d+\.\d+|\d+", pred)
        if first_num is None:
            return False
        first_num = first_num.group(0).strip()
        return int(float(first_num)) == label
    elif isinstance(label, float):
        # Find first float or int
        first_float = re.search(r"\d+\.\d+|\d+", pred)
        if first_float is None:
            return False
        first_float = first_float.group(0).strip()
        return float(first_float) == label
    else:
        raise TypeError(f"Expected int or float, got {type(label)}")


def get_score_one_longdialogue_qa_eng(pred, label, model_name: str) -> bool:
    pred = pred.strip()
    pred = pred.upper()
    for item in label:
        if item.upper() in pred:
            return 1
    return 0


def get_score_one_longbook_choice_eng(pred, label, model_name: str) -> bool:
    # Just use the first letter as the prediction
    pred = pred.strip()
    if pred == "":
        return False
    if pred[0] in "ABCD":
        return pred[0] in label
    if pred in label:
        return True
    # Find a answer prefix
    for c in ["\n", '"', "'", ".", ",", "?", "!", "{", "}"]:
        pred = pred.replace(c, " ")
    while "  " in pred:
        pred = pred.replace("  ", " ")
    ans_prefixes = [
        "answer is:",
        "answer:",
        "answer is",
        "option is",
    ]
    for prefix in ans_prefixes:
        idx = pred.find(prefix)
        if idx == -1:
            continue
        # The prediction ends with this prefix
        if len(pred) < idx + len(prefix) + 1:
            return False
        after_prefix = pred[idx + len(prefix) + 1 :]
        for s in label:
            if after_prefix.startswith(s):
                return True
        return False

    # Finally, just find the first occurrence of A, B, C, or D.
    words = pred.split()
    for word in words:
        if word in "ABCD":
            return word in label
    return False

# ---- end verbatim


SCORER = {  # (sub)task -> official scorer (compute_scores.py dispatch); None = needs packages we do not install
    "scbench_kv": get_score_one_kv_retrieval, "scbench_prefix_suffix": get_score_one_kv_retrieval,
    "scbench_vt": string_match_all, "scbench_qa_eng": get_score_one_longdialogue_qa_eng,
    "scbench_many_shot": get_score_one_longdialogue_qa_eng, "scbench_choice_eng": get_score_one_longbook_choice_eng,
    "scbench_mf": get_score_one_math_find, "scbench_passkey": get_score_one_passkey,
    "scbench_summary": None, "scbench_repoqa": None,
}
NAME = {"scbench_kv": "kv_retrieval", "scbench_prefix_suffix": "kv_retrieval", "scbench_vt": "string_match_all",
        "scbench_qa_eng": "longdialogue_qa_eng", "scbench_many_shot": "longdialogue_qa_eng",
        "scbench_choice_eng": "longbook_choice_eng", "scbench_mf": "math_find", "scbench_passkey": "passkey",
        "scbench_summary": "rougeLsum (not scored)", "scbench_repoqa": "repoqa pass@1 (not scored)"}


def score(subtask, pred, ref):
    fn = SCORER.get(subtask)
    return None if fn is None else float(fn(pred, ref, "llama"))


def official_pred(tok, path, max_new, eos):
    """official prediction text from our greedy path (list of ids, may end with an end token)."""
    out = []
    for t in path[:max_new]:
        if t in eos:
            break
        out.append(t)
    return tok.decode(out), len(out)


if __name__ == "__main__":  # self-check on hand examples
    assert score("scbench_kv", "The value is abc-1.", "abc-1") == 1.0
    assert score("scbench_vt", "A, b", ["a", "B", "c", "d"]) == 0.5
    assert score("scbench_choice_eng", "B. Snowfield", ["Snowfield", "B"]) == 1.0
    assert score("scbench_mf", "891", 891) == 1.0 and score("scbench_mf", "89", 891) == 0.0
    assert score("scbench_passkey", " 76442.", "76442") == 1.0
    assert score("scbench_summary", "x", "y") is None
    print("scb_score self-check OK")
