from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x_float = x.float()
        rms = torch.rsqrt(x_float.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_float * rms).to(dtype) * self.weight


class RotaryEmbedding(nn.Module):
    def __init__(
        self,
        dim: int,
        max_position_embeddings: int,
        theta: float = 10000.0,
    ):
        super().__init__()

        if dim % 2:
            raise ValueError("RoPE dimension must be even.")

        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.theta = theta

        inv_freq = 1.0 / (
            theta ** (
                torch.arange(0, dim, 2, dtype=torch.float32) / dim
            )
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_position_embeddings)

    def _build_cache(self, seq_len: int):
        positions = torch.arange(
            seq_len,
            dtype=torch.float32,
            device=self.inv_freq.device,
        )
        freqs = torch.outer(positions, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)

        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(
        self,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
        position_offset: int = 0,
    ):
        required = position_offset + seq_len

        if required > self.cos_cached.size(0):
            self._build_cache(required)

        cos = self.cos_cached[position_offset:required].to(
            device=device,
            dtype=dtype,
        )
        sin = self.sin_cached[position_offset:required].to(
            device=device,
            dtype=dtype,
        )
        return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rotary_embedding(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
):
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)

    return (
        q * cos + rotate_half(q) * sin,
        k * cos + rotate_half(k) * sin,
    )


class CausalSelfAttention(nn.Module):
    def __init__(
        self,
        n_embed: int,
        n_head: int,
        block_size: int,
        dropout: float,
        use_rope: bool = True,
        rope_theta: float = 10000.0,
        use_gqa: bool = False,
        n_kv_head: Optional[int] = None,
        bias: bool = False,
        use_sdpa: bool = True,
    ):
        super().__init__()

        if n_embed % n_head:
            raise ValueError("n_embed must be divisible by n_head.")

        self.n_embed = n_embed
        self.n_head = n_head
        self.head_size = n_embed // n_head
        self.block_size = block_size
        self.dropout = dropout
        self.use_rope = use_rope
        self.use_gqa = use_gqa
        self.use_sdpa = use_sdpa

        if use_rope and self.head_size % 2:
            raise ValueError("Attention head dimension must be even for RoPE.")

        if use_gqa:
            n_kv_head = n_head if n_kv_head is None else n_kv_head
            if n_kv_head <= 0 or n_head % n_kv_head:
                raise ValueError("n_head must be divisible by n_kv_head.")
        else:
            n_kv_head = n_head

        self.n_kv_head = n_kv_head

        q_dim = n_head * self.head_size
        kv_dim = n_kv_head * self.head_size

        self.qkv_proj = nn.Linear(
            n_embed,
            q_dim + kv_dim + kv_dim,
            bias=bias,
        )
        self.out_proj = nn.Linear(n_embed, n_embed, bias=bias)
        self.resid_dropout = nn.Dropout(dropout)

        self.rope = (
            RotaryEmbedding(
                dim=self.head_size,
                max_position_embeddings=block_size,
                theta=rope_theta,
            )
            if use_rope
            else None
        )

        mask = torch.tril(
            torch.ones(block_size, block_size, dtype=torch.bool)
        )
        self.register_buffer(
            "mask",
            mask.view(1, 1, block_size, block_size),
            persistent=False,
        )

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_kv_head == self.n_head:
            return x

        return x.repeat_interleave(
            self.n_head // self.n_kv_head,
            dim=1,
        )

    def forward(
        self,
        x: torch.Tensor,
        past_key_value: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ):
        batch, seq_len, channels = x.shape

        qkv = self.qkv_proj(x)

        q_dim = self.n_head * self.head_size
        kv_dim = self.n_kv_head * self.head_size

        q = qkv[..., :q_dim]
        k = qkv[..., q_dim:q_dim + kv_dim]
        v = qkv[..., q_dim + kv_dim:]

        q = q.view(
            batch, seq_len, self.n_head, self.head_size
        ).transpose(1, 2)

        k = k.view(
            batch, seq_len, self.n_kv_head, self.head_size
        ).transpose(1, 2)

        v = v.view(
            batch, seq_len, self.n_kv_head, self.head_size
        ).transpose(1, 2)

        past_len = 0 if past_key_value is None else past_key_value[0].size(-2)

        if self.rope is not None:
            cos, sin = self.rope(
                seq_len,
                x.device,
                q.dtype,
                position_offset=past_len,
            )
            q, k = apply_rotary_embedding(q, k, cos, sin)

        if past_key_value is not None:
            past_k, past_v = past_key_value
            k = torch.cat([past_k, k], dim=-2)
            v = torch.cat([past_v, v], dim=-2)

        present = (k, v) if use_cache else None

        # Keep cached tensors in their compact KV-head representation.
        k_attn = self._repeat_kv(k)
        v_attn = self._repeat_kv(v)

        dropout_p = self.dropout if self.training else 0.0

        if past_len == 0:
            # Standard full-sequence causal attention.
            if self.use_sdpa:
                out = F.scaled_dot_product_attention(
                    q,
                    k_attn,
                    v_attn,
                    dropout_p=dropout_p,
                    is_causal=True,
                )
            else:
                scores = (q @ k_attn.transpose(-2, -1)) / math.sqrt(
                    self.head_size
                )
                scores = scores.masked_fill(
                    ~self.mask[:, :, :seq_len, :seq_len],
                    float("-inf"),
                )
                weights = F.softmax(scores, dim=-1)
                if dropout_p:
                    weights = F.dropout(
                        weights,
                        p=dropout_p,
                        training=True,
                    )
                out = weights @ v_attn
        else:
            # Cached queries must see all previous keys, plus only
            # current-sequence keys up to their own position.
            key_len = k_attn.size(-2)
            query_positions = past_len + torch.arange(
                seq_len, device=x.device
            )
            key_positions = torch.arange(key_len, device=x.device)
            allowed = key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)

            if self.use_sdpa:
                out = F.scaled_dot_product_attention(
                    q,
                    k_attn,
                    v_attn,
                    attn_mask=allowed,
                    dropout_p=dropout_p,
                    is_causal=False,
                )
            else:
                scores = (q @ k_attn.transpose(-2, -1)) / math.sqrt(
                    self.head_size
                )
                scores = scores.masked_fill(
                    ~allowed.view(1, 1, seq_len, key_len),
                    float("-inf"),
                )
                weights = F.softmax(scores, dim=-1)
                if dropout_p:
                    weights = F.dropout(
                        weights,
                        p=dropout_p,
                        training=True,
                    )
                out = weights @ v_attn

        out = out.transpose(1, 2).contiguous().view(
            batch, seq_len, channels
        )
        out = self.resid_dropout(self.out_proj(out))

        return (out, present) if use_cache else out


class SwiGLU(nn.Module):
    def __init__(
        self,
        n_embed: int,
        hidden_size: int,
        dropout: float,
        bias: bool = False,
    ):
        super().__init__()
        self.w1 = nn.Linear(n_embed, hidden_size, bias=bias)
        self.w3 = nn.Linear(n_embed, hidden_size, bias=bias)
        self.w2 = nn.Linear(hidden_size, n_embed, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.w1(x)) * self.w3(x)
        return self.dropout(self.w2(x))


class TransformerBlock(nn.Module):
    def __init__(
        self,
        n_embed: int,
        n_head: int,
        block_size: int,
        dropout: float,
        use_rmsnorm: bool = True,
        use_rope: bool = True,
        rope_theta: float = 10000.0,
        use_swiglu: bool = True,
        mlp_ratio: float = 2.6666667,
        mlp_hidden_size: Optional[int] = 1728,
        use_gqa: bool = False,
        n_kv_head: Optional[int] = None,
        bias: bool = False,
        use_sdpa: bool = True,
    ):
        super().__init__()

        norm_cls = RMSNorm if use_rmsnorm else nn.LayerNorm
        self.use_rmsnorm = use_rmsnorm
        self.use_swiglu = use_swiglu

        self.ln1 = norm_cls(n_embed)
        self.attn = CausalSelfAttention(
            n_embed=n_embed,
            n_head=n_head,
            block_size=block_size,
            dropout=dropout,
            use_rope=use_rope,
            rope_theta=rope_theta,
            use_gqa=use_gqa,
            n_kv_head=n_kv_head,
            bias=bias,
            use_sdpa=use_sdpa,
        )
        self.ln2 = norm_cls(n_embed)

        if use_swiglu:
            hidden_size = (
                mlp_hidden_size
                if mlp_hidden_size is not None
                else int(n_embed * mlp_ratio)
            )
            if hidden_size <= 0:
                raise ValueError("mlp_hidden_size must be greater than zero.")
            self.ff = SwiGLU(n_embed, hidden_size, dropout, bias)
        else:
            self.ff = nn.Sequential(
                nn.Linear(n_embed, 4 * n_embed, bias=bias),
                nn.GELU(approximate="tanh"),
                nn.Linear(4 * n_embed, n_embed, bias=bias),
                nn.Dropout(dropout),
            )

    def forward(
        self,
        x: torch.Tensor,
        past_key_value=None,
        use_cache: bool = False,
    ):
        if use_cache:
            attn_out, present = self.attn(
                self.ln1(x),
                past_key_value=past_key_value,
                use_cache=True,
            )
            x = x + attn_out
            x = x + self.ff(self.ln2(x))
            return x, present

        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class OrangeGlassesGPT(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        n_embed: int,
        n_head: int,
        n_layer: int,
        block_size: int,
        dropout: float = 0.0,
        bias: bool = False,
        use_rmsnorm: bool = True,
        use_rope: bool = True,
        rope_theta: float = 10000.0,
        use_swiglu: bool = True,
        mlp_ratio: float = 2.6666667,
        mlp_hidden_size: Optional[int] = 1728,
        use_gqa: bool = False,
        n_kv_head: Optional[int] = None,
        use_sdpa: bool = True,
    ):
        super().__init__()

        if n_embed % n_head:
            raise ValueError("n_embed must be divisible by n_head.")
        if n_layer <= 0:
            raise ValueError("n_layer must be greater than zero.")
        if block_size <= 0:
            raise ValueError("block_size must be greater than zero.")

        if n_kv_head is None:
            n_kv_head = n_head

        if use_swiglu and mlp_hidden_size is not None and mlp_hidden_size <= 0:
            raise ValueError("mlp_hidden_size must be greater than zero.")

        self.vocab_size = vocab_size
        self.n_embed = n_embed
        self.n_head = n_head
        self.n_layer = n_layer
        self.block_size = block_size
        self.dropout_rate = dropout
        self.bias = bias
        self.use_rmsnorm = use_rmsnorm
        self.use_rope = use_rope
        self.rope_theta = rope_theta
        self.use_swiglu = use_swiglu
        self.mlp_ratio = mlp_ratio
        self.mlp_hidden_size = mlp_hidden_size
        self.use_gqa = use_gqa
        self.n_kv_head = n_kv_head
        self.use_sdpa = use_sdpa

        self.token_embedding = nn.Embedding(vocab_size, n_embed)
        self.embedding_dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(
                n_embed=n_embed,
                n_head=n_head,
                block_size=block_size,
                dropout=dropout,
                use_rmsnorm=use_rmsnorm,
                use_rope=use_rope,
                rope_theta=rope_theta,
                use_swiglu=use_swiglu,
                mlp_ratio=mlp_ratio,
                mlp_hidden_size=mlp_hidden_size,
                use_gqa=use_gqa,
                n_kv_head=n_kv_head,
                bias=bias,
                use_sdpa=use_sdpa,
            )
            for _ in range(n_layer)
        ])

        norm_cls = RMSNorm if use_rmsnorm else nn.LayerNorm
        self.ln_final = norm_cls(n_embed)
        self.lm_head = nn.Linear(n_embed, vocab_size, bias=False)

        self.apply(self._init_weights)
        self.lm_head.weight = self.token_embedding.weight
        self._init_residual_projections()

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _init_residual_projections(self):
        residual_std = 0.02 / math.sqrt(2.0 * self.n_layer)

        for block in self.blocks:
            nn.init.normal_(
                block.attn.out_proj.weight,
                mean=0.0,
                std=residual_std,
            )
            ff_projection = (
                block.ff.w2
                if isinstance(block.ff, SwiGLU)
                else block.ff[2]
            )
            nn.init.normal_(
                ff_projection.weight,
                mean=0.0,
                std=residual_std,
            )

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        past_key_values=None,
        use_cache: bool = False,
    ):
        if idx.dim() != 2:
            raise ValueError("Input idx must have shape [batch, sequence].")

        _, seq_len = idx.shape

        past_len = (
            0
            if past_key_values is None
            else past_key_values[0][0].size(-2)
        )

        if past_len + seq_len > self.block_size:
            raise ValueError(
                f"Sequence length {past_len + seq_len} exceeds "
                f"block_size {self.block_size}."
            )

        x = self.token_embedding(idx)
        x = self.embedding_dropout(x)

        presents = [] if use_cache else None

        for i, block in enumerate(self.blocks):
            past = None if past_key_values is None else past_key_values[i]

            if use_cache:
                x, present = block(
                    x,
                    past_key_value=past,
                    use_cache=True,
                )
                presents.append(present)
            else:
                x = block(x)

        x = self.ln_final(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )

        if use_cache:
            return logits, loss, tuple(presents)

        return logits, loss

    @torch.inference_mode()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        eos_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        was_training = self.training
        self.eval()

        try:
            temperature = max(float(temperature), 1e-5)
            max_new_tokens = max(int(max_new_tokens), 0)

            if idx.dim() != 2:
                raise ValueError("Input idx must have shape [batch, sequence].")

            if idx.size(1) == 0:
                raise ValueError("Input sequence cannot be empty.")

            if max_new_tokens == 0:
                return idx

            # Prefill: process the prompt once and cache every layer's K/V.
            context = idx[:, -self.block_size:]
            logits, _, cache = self(context, use_cache=True)
            logits = logits[:, -1, :] / temperature

            for step in range(max_new_tokens):
                if top_k is not None:
                    k = min(max(int(top_k), 1), logits.size(-1))
                    values = torch.topk(logits, k, dim=-1).values
                    logits = logits.masked_fill(
                        logits < values[:, [-1]],
                        float("-inf"),
                    )

                if top_p is not None and 0.0 < top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(
                        logits,
                        descending=True,
                        dim=-1,
                    )
                    sorted_probs = F.softmax(sorted_logits, dim=-1)
                    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

                    remove = cumulative_probs > float(top_p)
                    remove[:, 1:] = remove[:, :-1].clone()
                    remove[:, 0] = False

                    remove_mask = torch.zeros_like(logits, dtype=torch.bool)
                    remove_mask.scatter_(1, sorted_indices, remove)
                    logits = logits.masked_fill(remove_mask, float("-inf"))

                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                idx = torch.cat([idx, next_token], dim=1)

                if (
                    eos_token_id is not None
                    and torch.all(next_token == eos_token_id)
                ):
                    break

                if step + 1 < max_new_tokens:
                    # Process only the new token and reuse cached K/V.
                    logits, _, cache = self(
                        next_token,
                        past_key_values=cache,
                        use_cache=True,
                    )
                    logits = logits[:, -1, :] / temperature

        finally:
            if was_training:
                self.train()

        return idx

    def num_params(self, non_embedding: bool = False) -> int:
        total = sum(p.numel() for p in self.parameters())
        if not non_embedding:
            return total
        return total - self.token_embedding.weight.numel()

    def get_config(self) -> dict:
        return {
            "vocab_size": self.vocab_size,
            "n_embed": self.n_embed,
            "n_head": self.n_head,
            "n_layer": self.n_layer,
            "block_size": self.block_size,
            "dropout": self.dropout_rate,
            "bias": self.bias,
            "use_rmsnorm": self.use_rmsnorm,
            "use_rope": self.use_rope,
            "rope_theta": self.rope_theta,
            "use_swiglu": self.use_swiglu,
            "mlp_ratio": self.mlp_ratio,
            "mlp_hidden_size": self.mlp_hidden_size,
            "use_gqa": self.use_gqa,
            "n_kv_head": self.n_kv_head,
            "use_sdpa": self.use_sdpa,
        }


GreenGlassesGPT = OrangeGlassesGPT


def _get_config_value(
    config: dict,
    lowercase_name: str,
    uppercase_name: Optional[str] = None,
    default=None,
):
    if lowercase_name in config:
        return config[lowercase_name]
    if uppercase_name is not None and uppercase_name in config:
        return config[uppercase_name]
    return default


def create_model_from_config(model_config: dict) -> OrangeGlassesGPT:
    if not isinstance(model_config, dict):
        raise TypeError("model_config must be a dictionary.")

    required = [
        "vocab_size",
        "n_embed",
        "n_head",
        "n_layer",
        "block_size",
        "dropout",
    ]

    normalized = {}
    missing = []

    for key in required:
        value = _get_config_value(model_config, key, key.upper())
        if value is None:
            missing.append(key)
        else:
            normalized[key] = value

    if missing:
        raise ValueError(
            "Model config missing required fields: " + str(missing)
        )

    defaults = {
        "bias": ("USE_BIAS", False),
        "use_rmsnorm": ("USE_RMSNORM", True),
        "use_rope": ("USE_ROPE", True),
        "rope_theta": ("ROPE_THETA", 10000.0),
        "use_swiglu": ("USE_SWIGLU", True),
        "mlp_ratio": ("MLP_RATIO", 2.6666667),
        "mlp_hidden_size": ("MLP_HIDDEN_SIZE", 1728),
        "use_gqa": ("USE_GQA", False),
        "n_kv_head": ("N_KV_HEAD", normalized["n_head"]),
        "use_sdpa": ("USE_SDPA", True),
    }

    for key, (upper, default) in defaults.items():
        normalized[key] = _get_config_value(
            model_config,
            key,
            upper,
            default,
        )

    return OrangeGlassesGPT(**normalized)


if __name__ == "__main__":
    config = {
        "vocab_size": 4099,
        "n_embed": 640,
        "n_head": 8,
        "n_layer": 12,
        "block_size": 512,
        "dropout": 0.05,
        "bias": False,
        "use_rmsnorm": True,
        "use_rope": True,
        "rope_theta": 10000.0,
        "use_swiglu": True,
        "mlp_ratio": 2.6666667,
        "mlp_hidden_size": 1728,
        "use_gqa": False,
        "n_kv_head": 8,
        "use_sdpa": True,
    }

    model = create_model_from_config(config)
    print(f"Parameters: {model.num_params():,}")
    print("Model self-test passed.")