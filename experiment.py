# Experiment
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset_cfg import generate_all_splits
from models import Seq2SeqTransformer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SRC_VOCAB = ["<PAD>", "<BOS>", "<EOS>", "walk", "jump", "run", "look", "left", "right", "opposite", "around", "twice", "thrice", "and", "after"]
TGT_VOCAB = ["<PAD>", "<BOS>", "<EOS>", "W", "J", "R_ACT", "L_ACT", "L_TURN", "R_TURN", "TURN"]

src2idx = {w: i for i, w in enumerate(SRC_VOCAB)}
tgt2idx = {w: i for i, w in enumerate(TGT_VOCAB)}


def collate_fn(batch):
    src_seqs = [[src2idx["<BOS>"]] + [src2idx[t] for t in cmd.split()] + [src2idx["<EOS>"]] for cmd, _ in batch]
    tgt_seqs = [[tgt2idx["<BOS>"]] + [tgt2idx[t] for t in act] + [tgt2idx["<EOS>"]] for _, act in batch]

    max_s = max(len(s) for s in src_seqs)
    max_t = max(len(t) for t in tgt_seqs)

    src_pad = torch.tensor([s + [0] * (max_s - len(s)) for s in src_seqs], dtype=torch.long)
    tgt_pad = torch.tensor([t + [0] * (max_t - len(t)) for t in tgt_seqs], dtype=torch.long)
    return src_pad, tgt_pad


@torch.no_grad()
def evaluate_metrics(model, split_data, max_gen_len: int = 60):
    """Computes Exact Sequence Match Accuracy (EMA), Prefix Accuracy, and Cross-Attention Entropy."""
    model.eval()
    loader = DataLoader(split_data, batch_size=64, collate_fn=collate_fn)
    exact_matches, prefix_ratios, entropies, total = 0, 0.0, [], 0

    for src, tgt in loader:
        src = src.to(DEVICE)
        src_mask = src == 0
        memory = model.encode(src, src_mask)

        B = src.size(0)
        ys = torch.full((B, 1), tgt2idx["<BOS>"], dtype=torch.long, device=DEVICE)
        finished = torch.zeros(B, dtype=torch.bool, device=DEVICE)

        for _ in range(max_gen_len):
            logits = model.decode(ys, memory, src_mask, ys == 0)
            next_tok = logits[:, -1, :].argmax(dim=-1)
            ys = torch.cat([ys, next_tok.unsqueeze(1)], dim=1)
            finished |= next_tok == tgt2idx["<EOS>"]
            if finished.all():
                break

        # Cross-attention entropy from final decoder layer
        attn = model.decoder[-1].cross_attn.last_attn_weights  # [B, H, T_tgt, T_src]
        ent = -(attn * (attn + 1e-9).log()).sum(dim=-1).mean().item()
        entropies.append(ent)

        for i in range(B):
            pred = ys[i, 1:].tolist()
            if tgt2idx["<EOS>"] in pred:
                pred = pred[: pred.index(tgt2idx["<EOS>"])]
            gold = tgt[i, 1:].tolist()
            gold = gold[: gold.index(tgt2idx["<EOS>"])]

            if pred == gold:
                exact_matches += 1

            match_len = 0
            for p_tok, g_tok in zip(pred, gold):
                if p_tok == g_tok:
                    match_len += 1
                else:
                    break
            prefix_ratios += match_len / max(len(gold), 1)
            total += 1

    return {
        "EMA": (exact_matches / total) * 100.0,
        "Prefix_Acc": (prefix_ratios / total) * 100.0,
        "Attn_Entropy": sum(entropies) / len(entropies),
    }


def train_and_evaluate(regime: str = "Dataset_B", scale: str = "small", pos_type: str = "rope", seed: int = 42, epochs: int = 35):
    torch.manual_seed(seed)
    splits = generate_all_splits(seed=seed)
    train_loader = DataLoader(splits[regime], batch_size=64, shuffle=True, collate_fn=collate_fn)

    model = Seq2SeqTransformer(len(SRC_VOCAB), len(TGT_VOCAB), scale=scale, pos_type=pos_type).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(ignore_index=0, label_smoothing=0.1)

    for epoch in range(1, epochs + 1):
        model.train()
        for src, tgt in train_loader:
            src, tgt = src.to(DEVICE), tgt.to(DEVICE)
            tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]
            logits = model.decode(tgt_in, model.encode(src, src == 0), src == 0, tgt_in == 0)
            loss = criterion(logits.reshape(-1, len(TGT_VOCAB)), tgt_out.reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

    results = {name: evaluate_metrics(model, splits[name]) for name in ["ID-Val", "OOD-Comb", "OOD-Struct", "OOD-Length"]}
    results["Delta_gen_Comb"] = results["ID-Val"]["EMA"] - results["OOD-Comb"]["EMA"]
    return results


if __name__ == "__main__":
    # Example single-seed execution comparing Low-Diversity High-Volume vs. High-Diversity Low-Volume
    for regime in ["Dataset_A", "Dataset_B", "Dataset_C", "Dataset_D"]:
        res = train_and_evaluate(regime=regime, scale="small", pos_type="rope", seed=42)
        print(f"=== {regime} ===")
        for split, metrics in res.items():
            print(f"  {split}: {metrics}")
