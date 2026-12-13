# %%writefile dataset_cfg.py
import random
from itertools import product
from typing import List, Tuple, Dict

# 1. Grammar Definitions (Section 5.1)
PRIMITIVES = {
    "walk": ["W"],
    "jump": ["J"],
    "run": ["R_ACT"],
    "look": ["L_ACT"],
}

DIRECTIONS = {
    "": [],
    "left": ["L_TURN"],
    "right": ["R_TURN"],
    "opposite": ["TURN", "TURN"],
    "around": "AROUND",  # Special macro: (TURN + ACTION) x 4
}

MULTIPLIERS = {
    "": 1,
    "twice": 2,
    "thrice": 3,
}

CONJUNCTIONS = ["and", "after"]


def execute_atomic(prim: str, direction: str, mult: str) -> List[str]:
    act = PRIMITIVES[prim]
    if direction == "":
        base = act
    elif direction == "around":
        base = (["TURN"] + act) * 4
    else:
        base = DIRECTIONS[direction] + act
    return base * MULTIPLIERS[mult]


def build_atomic_templates() -> List[Tuple[str, Tuple[str, ...]]]:
    """Generates all 4 x 5 x 3 = 60 unique atomic command templates."""
    templates = []
    for prim, direction, mult in product(PRIMITIVES, DIRECTIONS, MULTIPLIERS):
        tokens = [prim]
        if direction:
            tokens.append(direction)
        if mult:
            tokens.append(mult)
        cmd_str = " ".join(tokens)
        action_seq = tuple(execute_atomic(prim, direction, mult))
        templates.append((cmd_str, action_seq))
    return templates


def generate_recursive_command(
    atomic_pool: List[Tuple[str, Tuple[str, ...]]],
    max_depth: int,
    exact_depth: int = None,
) -> Tuple[str, List[str], int]:
    """Recursively builds compound commands up to max_depth (or exact_depth)."""
    target_depth = exact_depth if exact_depth is not None else random.randint(1, max_depth)

    def _build(d: int) -> Tuple[str, List[str]]:
        if d == 1:
            cmd, act = random.choice(atomic_pool)
            return cmd, list(act)
        left_d = random.randint(1, d - 1)
        right_d = d - left_d
        cmd_l, act_l = _build(left_d)
        cmd_r, act_r = _build(right_d)
        conj = random.choice(CONJUNCTIONS)
        if conj == "and":
            return f"{cmd_l} and {cmd_r}", act_l + act_r
        else:  # "after" -> inverted execution: B then A
            return f"{cmd_l} after {cmd_r}", act_r + act_l

    cmd, act = _build(target_depth)
    return cmd, act, target_depth


def generate_all_splits(seed: int = 42) -> Dict[str, List[Tuple[str, List[str]]]]:
    random.seed(seed)
    all_atomics = build_atomic_templates()
    random.shuffle(all_atomics)

    # Split 60 atomics: 48 seen (80%), 12 held-out OOD-Comb (20%)
    seen_80 = all_atomics[:48]
    seen_20 = all_atomics[:12]       # Subset for Low-Diversity regimes A & C
    unseen_20 = all_atomics[48:]     # Held-out for OOD-Comb

    def sample_dataset(pool, size, max_d=2, min_len=0, max_len=999, exact_d=None):
        data, seen_cmds = [], set()
        attempts = 0
        while len(data) < size and attempts < size * 50:
            attempts += 1
            cmd, act, _ = generate_recursive_command(pool, max_d, exact_depth=exact_d)
            if min_len <= len(act) <= max_len and cmd not in seen_cmds:
                seen_cmds.add(cmd)
                data.append((cmd, act))
        # Allow controlled repetition if combinatorial space is smaller than sample size (e.g., Dataset A)
        while len(data) < size:
            cmd, act, _ = generate_recursive_command(pool, max_d, exact_depth=exact_d)
            if min_len <= len(act) <= max_len:
                data.append((cmd, act))
        return data

    # Training Regimes (Section 5.2)
    # Max training sequence length capped at 24 tokens to enable OOD-Length testing
    datasets = {
        "Dataset_A": sample_dataset(seen_20, size=10000, max_d=3, max_len=24),
        "Dataset_B": sample_dataset(seen_80, size=5000, max_d=3, max_len=24),
        "Dataset_C": sample_dataset(seen_20, size=5000, max_d=3, max_len=24),
        "Dataset_D": sample_dataset(seen_80, size=5000, max_d=2, max_len=24),
    }

    # Evaluation Splits (Section 5.3)
    train_cmds_b = {c for c, _ in datasets["Dataset_B"]}
    id_val = [x for x in sample_dataset(seen_80, size=1000, max_d=2, max_len=24) if x[0] not in train_cmds_b][:500]
    ood_comb = sample_dataset(unseen_20, size=500, max_d=2, max_len=24)
    ood_struct = sample_dataset(seen_80, size=500, max_d=4, exact_d=3, max_len=36)
    ood_length = sample_dataset(seen_80, size=500, max_d=4, min_len=25, max_len=48)

    datasets.update({
        "ID-Val": id_val,
        "OOD-Comb": ood_comb,
        "OOD-Struct": ood_struct,
        "OOD-Length": ood_length,
    })
    return datasets
