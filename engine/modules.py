
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class Embedding:
    def __init__(self, weight):
        self.weight = weight

    def forward(self, input_ids):
        return F.embedding(input_ids, self.weight)


class RMSNorm:
    def __init__(self, weight, eps=1e-6):
        self.weight = weight
        self.eps = eps

    def forward(self, x):
        input_dtype = x.dtype

        variance = x.float().pow(2).mean(
            dim=-1, keepdim=True
        )

        x = x.float() * torch.rsqrt(variance + self.eps)

        return (x * self.weight.float()).to(input_dtype)


class Linear:
    def __init__(self, weight, bias=None):
        self.weight = weight
        self.bias = bias

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


class Attention:
    def __init__(self):
        self.projections = {}

        self.num_heads = 14
        self.num_kv_heads = 2
        self.head_dim = 64
        self.rope_theta = 1_000_000.0

    def add_projection(self, projection, parameter, tensor):
        if projection not in self.projections:
            self.projections[projection] = {}

        self.projections[projection][parameter] = tensor

    def _linear(self, name, x):
        params = self.projections[name]

        return F.linear(
            x,
            params["weight"],
            params.get("bias")
        )

    def apply_rope(self, q, k, position_ids):
        batch, heads, seq_len, dim = q.shape

        inv_freq = 1.0 / (
            self.rope_theta **
            (torch.arange(0, dim, 2, device=q.device).float() / dim)
        )

        freqs = torch.einsum(
            "i,j->ij",
            position_ids.float(),
            inv_freq
        )

        emb = torch.cat((freqs, freqs), dim=-1)

        cos = emb.cos()[None, None, :, :].to(q.dtype)
        sin = emb.sin()[None, None, :, :].to(q.dtype)

        def rotate_half(x):
            x1 = x[..., :dim // 2]
            x2 = x[..., dim // 2:]
            return torch.cat((-x2, x1), dim=-1)

        q = (q * cos) + (rotate_half(q) * sin)
        k = (k * cos) + (rotate_half(k) * sin)

        return q, k

    def forward(self, x):
        batch, seq_len, hidden_size = x.shape

        q = self._linear("q_proj", x)
        k = self._linear("k_proj", x)
        v = self._linear("v_proj", x)

        q = q.view(
            batch, seq_len, self.num_heads, self.head_dim
        ).transpose(1, 2)

        k = k.view(
            batch, seq_len, self.num_kv_heads, self.head_dim
        ).transpose(1, 2)

        v = v.view(
            batch, seq_len, self.num_kv_heads, self.head_dim
        ).transpose(1, 2)

        position_ids = torch.arange(seq_len, device=x.device)
        q, k = self.apply_rope(q, k, position_ids)

        # Expand the 2 KV heads to 14 attention heads.
        groups = self.num_heads // self.num_kv_heads

        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)

        output = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=True
        )

        output = output.transpose(1, 2).contiguous()
        output = output.view(batch, seq_len, hidden_size)

        return self._linear("o_proj", output)


class MLP:
    def __init__(self):
        self.projections = {}

    def add_projection(self, projection, tensor):
        self.projections[projection] = tensor

    def forward(self, x):
        gate = F.linear(x, self.projections["gate_proj"])
        up = F.linear(x, self.projections["up_proj"])

        return F.linear(
            F.silu(gate) * up,
            self.projections["down_proj"]
        )


class TransformerBlock:
    def __init__(self):
        self.input_norm = None
        self.post_attention_norm = None

        self.attention = Attention()
        self.mlp = MLP()

    def forward(self, x):
        residual = x
        x = self.input_norm.forward(x)
        x = self.attention.forward(x)
        x = residual + x

        residual = x
        x = self.post_attention_norm.forward(x)
        x = self.mlp.forward(x)
        x = residual + x

        return x


class LMHead:
    def __init__(self, weight):
        self.weight = weight

    def forward(self, x):
        return F.linear(x, self.weight)
