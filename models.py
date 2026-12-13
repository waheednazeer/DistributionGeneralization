#Tiny & Small Transformer Models with Sinusoidal vs. RoPE
# %%writefile models.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class RotaryPositionalEmbedding(nn.Module):
    """Applies Rotary Position Embeddings (RoPE) to Q and K tensors."""
    def __init__(self, head_dim: int, max_len: int = 512):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_len, dtype=torch.float)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos", emb.cos()[None, None, :, :])
        self.register_buffer("sin", emb.sin()[None, None, :, :])

    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def forward(self, q: torch.Tensor, k: torch.Tensor):
        seq_len_q, seq_len_k = q.size(2), k.size(2)
        q_rot = (q * self.cos[:, :, :seq_len_q, :]) + (self._rotate_half(q) * self.sin[:, :, :seq_len_q, :])
        k_rot = (k * self.cos[:, :, :seq_len_k, :]) + (self._rotate_half(k) * self.sin[:, :, :seq_len_k, :])
        return q_rot, k_rot


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, use_rope: bool = False):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.rope = RotaryPositionalEmbedding(self.head_dim) if use_rope else None
        self.last_attn_weights = None  # Saved for Cross-Attention Alignment Entropy

    def forward(self, q, k, v, attn_mask=None, key_padding_mask=None):
        B, T_q, D = q.shape
        T_k = k.size(1)

        Q = self.q_proj(q).view(B, T_q, self.n_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(k).view(B, T_k, self.n_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(v).view(B, T_k, self.n_heads, self.head_dim).transpose(1, 2)

        if self.rope is not None:
            Q, K = self.rope(Q, K)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask.unsqueeze(1).unsqueeze(2), float("-inf"))

        weights = F.softmax(scores, dim=-1)
        self.last_attn_weights = weights.detach()
        out = torch.matmul(weights, V).transpose(1, 2).contiguous().view(B, T_q, D)
        return self.out_proj(out)


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, use_rope: bool):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, use_rope=use_rope)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)

    def forward(self, x, src_pad_mask):
        x = self.norm1(x + self.self_attn(x, x, x, key_padding_mask=src_pad_mask))
        return self.norm2(x + self.ffn(x))


class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, use_rope: bool):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, use_rope=use_rope)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, use_rope=False)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(d_model), nn.LayerNorm(d_model), nn.LayerNorm(d_model)

    def forward(self, tgt, memory, causal_mask, tgt_pad_mask, src_pad_mask):
        tgt = self.norm1(tgt + self.self_attn(tgt, tgt, tgt, attn_mask=causal_mask, key_padding_mask=tgt_pad_mask))
        tgt = self.norm2(tgt + self.cross_attn(tgt, memory, memory, key_padding_mask=src_pad_mask))
        return self.norm3(tgt + self.ffn(tgt))


class Seq2SeqTransformer(nn.Module):
    def __init__(self, src_vocab: int, tgt_vocab: int, scale: str = "tiny", pos_type: str = "rope"):
        super().__init__()
        cfg = (
            {"layers": 2, "d_model": 128, "heads": 4, "d_ff": 512}
            if scale == "tiny"
            else {"layers": 4, "d_model": 256, "heads": 8, "d_ff": 1024}
        )
        use_rope = pos_type.lower() == "rope"
        self.src_emb = nn.Embedding(src_vocab, cfg["d_model"])
        self.tgt_emb = nn.Embedding(tgt_vocab, cfg["d_model"])
        self.pos_enc = None if use_rope else SinusoidalPositionalEncoding(cfg["d_model"])

        self.encoder = nn.ModuleList([
            EncoderLayer(cfg["d_model"], cfg["heads"], cfg["d_ff"], use_rope) for _ in range(cfg["layers"])
        ])
        self.decoder = nn.ModuleList([
            DecoderLayer(cfg["d_model"], cfg["heads"], cfg["d_ff"], use_rope) for _ in range(cfg["layers"])
        ])
        self.fc_out = nn.Linear(cfg["d_model"], tgt_vocab)

    def encode(self, src, src_pad_mask):
        x = self.src_emb(src)
        if self.pos_enc is not None:
            x = self.pos_enc(x)
        for layer in self.encoder:
            x = layer(x, src_pad_mask)
        return x

    def decode(self, tgt, memory, src_pad_mask, tgt_pad_mask):
        T = tgt.size(1)
        causal_mask = torch.triu(torch.ones((T, T), device=tgt.device, dtype=torch.bool), diagonal=1)
        x = self.tgt_emb(tgt)
        if self.pos_enc is not None:
            x = self.pos_enc(x)
        for layer in self.decoder:
            x = layer(x, memory, causal_mask, tgt_pad_mask, src_pad_mask)
        return self.fc_out(x)
