import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class DeStationaryAttention(nn.Module):
    """Menghitung attention pada deret yang distasionerkan dengan penskalaan tau dan pergeseran delta."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model harus habis dibagi n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries, keys, values, tau=None, delta=None, attn_mask=None):
        B, L_q, _ = queries.shape
        _, L_k, _ = keys.shape
        H, d_k = self.n_heads, self.d_k

        Q = self.q_proj(queries).view(B, L_q, H, d_k).transpose(1, 2)
        K = self.k_proj(keys).view(B, L_k, H, d_k).transpose(1, 2)
        V = self.v_proj(values).view(B, L_k, H, d_k).transpose(1, 2)

        scale = 1.0 / math.sqrt(d_k)
        scores = torch.matmul(Q, K.transpose(-2, -1))

        if tau is not None:
            tau_exp = tau.view(B, 1, 1, 1)
            scores = scores * tau_exp

        if delta is not None:
            if delta.shape[-1] == L_k:
                delta_exp = delta.view(B, 1, 1, L_k)
                scores = scores + delta_exp

        scores = scores * scale
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask == 0, float("-inf"))

        attn_weights = self.dropout(F.softmax(scores, dim=-1))
        context = torch.matmul(attn_weights, V)
        context = context.transpose(1, 2).contiguous().view(B, L_q, self.d_model)
        return self.out_proj(context)


class Projector(nn.Module):
    """MLP 2 lapis untuk memprediksi log(tau) dan delta dari statistik data mentah x."""

    def __init__(self, seq_len: int, n_vars: int, hidden_dim: int = 128, out_len: int = 96):
        super().__init__()
        in_features = seq_len * n_vars
        self.tau_mlp = nn.Sequential(
            nn.Linear(in_features + n_vars, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.delta_mlp = nn.Sequential(
            nn.Linear(in_features + n_vars, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_len),
        )

    def forward(self, raw_x: torch.Tensor, mean_x: torch.Tensor, std_x: torch.Tensor):
        B = raw_x.shape[0]
        flat_x = raw_x.reshape(B, -1)
        std_feat = std_x.squeeze(1)
        mean_feat = mean_x.squeeze(1)

        log_tau = self.tau_mlp(torch.cat([flat_x, std_feat], dim=-1)).clamp(min=-5.0, max=5.0)
        tau = torch.exp(log_tau)

        delta = self.delta_mlp(torch.cat([flat_x, mean_feat], dim=-1))
        return tau, delta


class EncoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.attn = DeStationaryAttention(d_model, n_heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, tau, delta):
        attn_out = self.attn(x, x, x, tau=tau, delta=delta)
        x = self.norm1(x + self.dropout(attn_out))
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))
        return x


class DecoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = DeStationaryAttention(d_model, n_heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.cross_attn = DeStationaryAttention(d_model, n_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, dec_inp, enc_out, tau, delta):
        s_out = self.self_attn(dec_inp, dec_inp, dec_inp, tau=tau, delta=delta)
        x = self.norm1(dec_inp + self.dropout(s_out))
        c_out = self.cross_attn(x, enc_out, enc_out, tau=tau, delta=None)
        x = self.norm2(x + self.dropout(c_out))
        f_out = self.ffn(x)
        x = self.norm3(x + self.dropout(f_out))
        return x


class NonStationaryTransformer(nn.Module):
    """Wrapper Series Stationarization + Projector + Encoder-Decoder De-stationary Transformer."""

    def __init__(
        self,
        n_vars: int,
        seq_len: int = 96,
        pred_len: int = 96,
        d_model: int = 128,
        n_heads: int = 4,
        e_layers: int = 2,
        d_layers: int = 1,
        d_ff: int = 256,
        proj_hidden: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len

        self.enc_embedding = nn.Linear(n_vars, d_model)
        self.dec_embedding = nn.Linear(n_vars, d_model)
        self.pos_emb_enc = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        self.pos_emb_dec = nn.Parameter(torch.randn(1, pred_len, d_model) * 0.02)

        self.projector = Projector(
            seq_len=seq_len,
            n_vars=n_vars,
            hidden_dim=proj_hidden,
            out_len=seq_len,
        )

        self.encoder = nn.ModuleList(
            [EncoderBlock(d_model, n_heads, d_ff, dropout=dropout) for _ in range(e_layers)]
        )
        self.decoder = nn.ModuleList(
            [DecoderBlock(d_model, n_heads, d_ff, dropout=dropout) for _ in range(d_layers)]
        )
        self.projection = nn.Linear(d_model, n_vars)

    def forward(self, x: torch.Tensor):
        B, S, C = x.shape

        # 1. Normalization per window
        mean_x = x.mean(dim=1, keepdim=True)
        std_x = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_norm = (x - mean_x) / std_x

        # 2. Prediksi faktor non-stasioner tau dan delta dari data mentah
        tau, delta = self.projector(x, mean_x, std_x)

        # 3. Encoder & Decoder
        enc_x = self.enc_embedding(x_norm) + self.pos_emb_enc[:, :S, :]
        for layer in self.encoder:
            enc_x = layer(enc_x, tau=tau, delta=delta)

        # Token decoder berbasis rata-rata window ternormalisasi (0 per channel setelah normalisasi)
        mean_norm = torch.zeros(B, self.pred_len, C, device=x.device, dtype=x.dtype)
        dec_x = self.dec_embedding(mean_norm) + self.pos_emb_dec[:, : self.pred_len, :]
        for layer in self.decoder:
            dec_x = layer(dec_x, enc_x, tau=tau, delta=None)

        y_norm = self.projection(dec_x)

        # 4. De-normalization ke skala input window
        y_hat = y_norm * std_x + mean_x
        return y_hat