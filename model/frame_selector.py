"""
Attention-based Frame Selector.

Scores every frame of a long video with respect to a text query, so that the
most query-relevant frames can be selected for a downstream video-LLM.

Pipeline (per video, per query):
    1. Causal Window Attention   - each frame attends to itself and the previous
                                   ``window_size - 1`` frames (RoPE positions).
    2. Query-Guided Evidence Gating (QGEG)
                                 - g_i = sigmoid(W_h h_i + W_q q + b),  u_i = h_i * g_i
    3. Multi-Head Scaled Cosine Estimator
                                 - per-head cosine(u_i, q) / gamma_k, averaged over heads
    4. Score Fusion              - final = lambda * clip_cos + (1 - lambda) * model_score
                                   lambda = sigmoid(logit) is learnable (default) or fixed.

Example:
    model = AttentionFrameSelector(num_layers=1, window_size=4, pe_type="rope")
    scores = model(vision_features, text_features)  # [T]
"""

import copy
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ======================================================================
# Rotary Position Embedding
# ======================================================================

def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embeddings.

    Args:
        x:   [B, nhead, T, head_dim]
        cos: [T, head_dim // 2]
        sin: [T, head_dim // 2]
    """
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack([out1, out2], dim=-1).flatten(-2)


class RotaryPositionEmbedding(nn.Module):
    """Precomputes cos / sin frequency tables for RoPE."""

    def __init__(self, head_dim: int, max_seq_len: int = 8192, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int):
        t = torch.arange(seq_len, dtype=self.inv_freq.dtype, device=self.inv_freq.device)
        freqs = torch.outer(t, self.inv_freq)
        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)

    def forward(self, positions: torch.Tensor):
        max_pos = positions.max().item() + 1
        if max_pos > self.cos_cached.shape[0]:
            self._build_cache(max_pos)
        return self.cos_cached[positions], self.sin_cached[positions]


# ======================================================================
# Transformer block / encoder (pre-norm, supports cosine PE and RoPE)
# ======================================================================

class CustomTransformerBlock(nn.Module):
    """Pre-norm transformer block:
        x -> LN -> MHA -> Dropout -> +res -> LN -> FFN -> Dropout -> +res
    With ``pe_type="rope"`` rotary embeddings are applied to Q and K.
    """

    def __init__(
        self,
        model_dim: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float = 0.1,
        pe_type: str = "cosine",
        rope_base: float = 10000.0,
    ):
        super().__init__()
        self.model_dim = model_dim
        self.nhead = nhead
        self.head_dim = model_dim // nhead
        self.pe_type = pe_type

        self.q_proj = nn.Linear(model_dim, model_dim)
        self.k_proj = nn.Linear(model_dim, model_dim)
        self.v_proj = nn.Linear(model_dim, model_dim)
        self.out_proj = nn.Linear(model_dim, model_dim)

        if pe_type == "rope":
            self.rope = RotaryPositionEmbedding(self.head_dim, base=rope_base)

        self.norm1 = nn.LayerNorm(model_dim)
        self.norm2 = nn.LayerNorm(model_dim)

        self.ffn = nn.Sequential(
            nn.Linear(model_dim, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, model_dim),
        )

        self.attn_dropout_p = dropout
        self.resid_dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        positions: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x:         [B, S, D]
            positions: [S] int64 position indices (RoPE only)
            attn_mask: [S, S] additive float mask (0 = attend, -inf = block)
        """
        residual = x
        x_norm = self.norm1(x)
        B, S, D = x_norm.shape

        q = self.q_proj(x_norm).reshape(B, S, self.nhead, self.head_dim).transpose(1, 2)
        k = self.k_proj(x_norm).reshape(B, S, self.nhead, self.head_dim).transpose(1, 2)
        v = self.v_proj(x_norm).reshape(B, S, self.nhead, self.head_dim).transpose(1, 2)

        if self.pe_type == "rope" and positions is not None:
            cos, sin = self.rope(positions)
            q = apply_rotary_emb(q, cos, sin)
            k = apply_rotary_emb(k, cos, sin)

        mask = attn_mask
        if mask is not None:
            mask = mask.unsqueeze(0).unsqueeze(0)  # [1, 1, S, S]

        attn_out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=mask,
            dropout_p=self.attn_dropout_p if self.training else 0.0,
        )
        attn_out = attn_out.transpose(1, 2).reshape(B, S, D)
        attn_out = self.out_proj(attn_out)
        x = residual + self.resid_dropout(attn_out)

        residual = x
        x = residual + self.resid_dropout(self.ffn(self.norm2(x)))
        return x


class CustomTransformerEncoder(nn.Module):
    """Stack of transformer blocks followed by a final LayerNorm."""

    def __init__(self, block: CustomTransformerBlock, num_layers: int, model_dim: int):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(block) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(model_dim)

    def forward(
        self,
        x: torch.Tensor,
        positions: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, positions=positions, attn_mask=attn_mask)
        return self.final_norm(x)


# ======================================================================
# Query-Guided Evidence Gating (QGEG)
# ======================================================================

class QueryGuidedEvidenceGating(nn.Module):
    """Query-conditioned channel-wise gating:
        g_i = sigmoid(W_h h_i + W_q q + b),   u_i = h_i * g_i
    """

    def __init__(self, model_dim: int):
        super().__init__()
        self.w_h = nn.Linear(model_dim, model_dim)
        self.w_q = nn.Linear(model_dim, model_dim)

    def forward(self, visual_tokens: torch.Tensor, query_token: torch.Tensor) -> torch.Tensor:
        gate = torch.sigmoid(self.w_h(visual_tokens) + self.w_q(query_token))
        return visual_tokens * gate


# ======================================================================
# Multi-Head Scaled Cosine Estimator
# ======================================================================

class MultiHeadScaledCosineEstimator(nn.Module):
    """Multi-head scaled cosine similarity between frames and the query."""

    def __init__(self, model_dim: int, num_heads: int):
        super().__init__()
        assert model_dim % num_heads == 0, \
            f"model_dim ({model_dim}) must be divisible by num_heads ({num_heads})"
        self.num_heads = num_heads
        self.d_k = model_dim // num_heads

        self.visual_proj = nn.Linear(model_dim, model_dim, bias=False)
        self.query_proj = nn.Linear(model_dim, model_dim, bias=False)
        self.log_gamma = nn.Parameter(torch.zeros(num_heads))

    def forward(self, visual_features: torch.Tensor, query_features: torch.Tensor) -> torch.Tensor:
        B, T, _ = visual_features.shape
        K, d_k = self.num_heads, self.d_k

        z_v = F.normalize(self.visual_proj(visual_features).view(B, T, K, d_k), p=2, dim=-1)
        z_q = F.normalize(self.query_proj(query_features).view(B, 1, K, d_k), p=2, dim=-1)

        cos_sim = (z_v * z_q).sum(dim=-1)                  # [B, T, K]
        gamma = self.log_gamma.exp().unsqueeze(0).unsqueeze(0)
        return (cos_sim / gamma).sum(dim=-1) / K           # [B, T]


# ======================================================================
# AttentionFrameSelector
# ======================================================================

class AttentionFrameSelector(nn.Module):

    def __init__(
        self,
        vision_dim: int = 768,
        text_dim: int = 768,
        model_dim: int = 768,
        nhead: int = 4,
        num_layers: int = 1,
        window_size: int = 4,
        num_cosine_heads: int = 4,
        pe_type: str = "rope",
        rope_base: float = 10000.0,
        dropout: float = 0.1,
        learnable_lambda: bool = True,
        init_lambda: float = 0.0,
        **kwargs,
    ):
        """
        Args:
            learnable_lambda: If True, lambda = sigmoid(logit) is learned.
                              If False, lambda is a fixed constant.
            init_lambda:      learnable_lambda=True  -> initial logit (0.0 -> lambda=0.5).
                              learnable_lambda=False -> the lambda value in [0, 1].
        """
        super().__init__()
        self.model_dim = model_dim
        self.pe_type = pe_type
        self.window_size = window_size
        self.learnable_lambda_mode = learnable_lambda

        # ---- feature projections (identity init when dims match) ----
        self.vision_projection = nn.Linear(vision_dim, model_dim)
        self.text_projection = nn.Linear(text_dim, model_dim)
        if vision_dim == model_dim:
            nn.init.eye_(self.vision_projection.weight)
            nn.init.zeros_(self.vision_projection.bias)
        if text_dim == model_dim:
            nn.init.eye_(self.text_projection.weight)
            nn.init.zeros_(self.text_projection.bias)

        # ---- learnable modality embeddings ----
        self.modality_embed = nn.Embedding(2, model_dim)
        nn.init.zeros_(self.modality_embed.weight)

        # ---- Stage 1: Causal Window Attention ----
        block = CustomTransformerBlock(
            model_dim=model_dim,
            nhead=nhead,
            dim_feedforward=model_dim * 4,
            dropout=dropout,
            pe_type=pe_type,
            rope_base=rope_base,
        )
        self.causal_encoder = CustomTransformerEncoder(block, num_layers=num_layers, model_dim=model_dim)

        # ---- Stage 2: QGEG ----
        self.evidence_gating = QueryGuidedEvidenceGating(model_dim=model_dim)

        # ---- Stage 3: Multi-Head Scaled Cosine Estimator ----
        self.cosine_estimator = MultiHeadScaledCosineEstimator(model_dim=model_dim, num_heads=num_cosine_heads)

        # ---- Stage 4: Score Fusion ----
        if learnable_lambda:
            self.logit_lambda = nn.Parameter(torch.tensor(float(init_lambda)))
        else:
            self.register_buffer("fixed_lambda_val", torch.tensor(float(init_lambda)).clamp(0.0, 1.0))

    @property
    def fusion_lambda(self) -> torch.Tensor:
        """Current fusion weight lambda in [0, 1]."""
        if self.learnable_lambda_mode:
            return torch.sigmoid(self.logit_lambda)
        return self.fixed_lambda_val

    @staticmethod
    def _sinusoidal_pe(T: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        position = torch.arange(T, device=device, dtype=dtype).unsqueeze(1) / max(T, 1)
        div_term = torch.exp(
            torch.arange(0, dim, 2, device=device, dtype=dtype) * (-math.log(10000.0) / dim)
        )
        pe = torch.zeros(1, T, dim, device=device, dtype=dtype)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        return pe

    @staticmethod
    def _build_causal_window_mask(T: int, window_size: int, device: torch.device) -> torch.Tensor:
        idx = torch.arange(T, device=device)
        row, col = idx.unsqueeze(1), idx.unsqueeze(0)
        attend = (col <= row) & (col >= row - window_size + 1)
        return torch.where(
            attend,
            torch.tensor(0.0, device=device),
            torch.tensor(float("-inf"), device=device),
        )

    @staticmethod
    def compute_clip_cosine_similarity(vision_features: torch.Tensor, text_features: torch.Tensor) -> torch.Tensor:
        """Per-frame cosine similarity between raw vision and text features.

        Args:
            vision_features: [T, D] or [B, T, D]
            text_features:   [D], [1, D], or [B, 1, D]
        Returns:
            [T] or [B, T]
        """
        if vision_features.ndim == 2:
            if text_features.ndim == 1:
                text_features = text_features.unsqueeze(0)
            if text_features.ndim == 3:
                text_features = text_features.squeeze(0)
            return F.cosine_similarity(
                vision_features, text_features.expand(vision_features.shape[0], -1), dim=-1
            )
        if text_features.ndim == 1:
            text_features = text_features.unsqueeze(0).unsqueeze(0)
        elif text_features.ndim == 2:
            text_features = text_features.unsqueeze(1)
        return F.cosine_similarity(vision_features, text_features, dim=-1)

    def forward(
        self,
        vision_features: torch.Tensor,
        text_features: torch.Tensor,
        clip_scores: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            vision_features: [T, D] (or [1, T, D])
            text_features:   [D], [1, D], or [1, 1, D]
            clip_scores:     [T] CLIP cosine similarity; computed from the raw
                             features if None.
        Returns:
            scores: [T] fused per-frame relevance scores.
        """
        if clip_scores is None:
            clip_scores = self.compute_clip_cosine_similarity(vision_features, text_features)

        if vision_features.ndim == 2:
            vision_features = vision_features.unsqueeze(0)
        if text_features.ndim == 1:
            text_features = text_features.unsqueeze(0).unsqueeze(0)
        elif text_features.ndim == 2:
            text_features = text_features.unsqueeze(0)
        if clip_scores.ndim == 1:
            clip_scores = clip_scores.unsqueeze(0)

        _, T, _ = vision_features.shape
        device, dtype = vision_features.device, vision_features.dtype

        vis = self.vision_projection(vision_features) + self.modality_embed.weight[0]
        txt = self.text_projection(text_features) + self.modality_embed.weight[1]

        # Stage 1: Causal Window Attention
        if self.pe_type == "cosine":
            vis = vis + self._sinusoidal_pe(T, self.model_dim, device, dtype)
            positions = None
        else:
            positions = torch.arange(T, device=device)
        attn_mask = self._build_causal_window_mask(T, self.window_size, device)
        vis = self.causal_encoder(vis, positions=positions, attn_mask=attn_mask)

        # Stage 2: QGEG
        vis = self.evidence_gating(vis, txt)

        # Stage 3: Multi-Head Scaled Cosine Estimator
        model_scores = self.cosine_estimator(vis, txt)  # [B, T]

        # Stage 4: Score Fusion
        lam = self.fusion_lambda
        scores = lam * clip_scores + (1.0 - lam) * model_scores
        return scores.squeeze(0)


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AttentionFrameSelector().to(device).eval()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    with torch.no_grad():
        for T in (32, 180, 512):
            s = model(torch.randn(T, 768, device=device), torch.randn(1, 768, device=device))
            print(f"T={T:4d}  output={tuple(s.shape)}  params={n_params:,}  lambda={model.fusion_lambda.item():.4f}")
