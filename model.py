import torch
from torch import nn


class SelfAttnBlock(nn.Module):
    def __init__(self, d_in, d_model, nhead=4, dropout=0.1):
        super().__init__()

        self.proj = nn.Linear(d_in, d_model)
        self.attn = nn.MultiheadAttention(
            d_model, nhead, batch_first=True, dropout=dropout
        )
        self.norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        """
        x: (B, L, d_in)
        """
        x = self.proj(x)
        attn_out, _ = self.attn(x, x, x)
        x = self.norm(x + attn_out)
        return self.ffn(x)

class CrossAttnBlock(nn.Module):
    def __init__(self, d_model, nhead=4, dropout=0.1):
        super().__init__()

        self.attn = nn.MultiheadAttention(
            d_model, nhead, batch_first=True, dropout=dropout
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, q, kv):
        """
        q  : (B, L, d_model)  ProtT5
        kv : (B, L, d_model)  PSSM or AAindex
        """
        out, attn = self.attn(q, kv, kv)
        return self.norm(q + out), attn


class TriModalModel(nn.Module):
    def __init__(
        self,
        d_t5=1024,
        d_pssm=20,
        d_aa=100,
        d_model=256,
        nhead=4,
        window=31
    ):
        super().__init__()

        # ---------- self-attention ----------
        self.t5_self = SelfAttnBlock(d_t5, d_model, nhead)
        self.pssm_self = SelfAttnBlock(d_pssm, d_model, nhead)
        self.aa_self = SelfAttnBlock(d_aa, d_model, nhead)

        # ---------- cross-attention ----------
        self.cross_t5_pssm = CrossAttnBlock(d_model, nhead)
        self.cross_t5_aa = CrossAttnBlock(d_model, nhead)

        # ---------- fusion ----------
        self.fuse = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        # ---------- classifier ----------
        self.cls = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1)
        )

        self.center = window // 2

    def forward(self, xt5, xpssm, xaa):
        # ----- self attention -----
        t5 = self.t5_self(xt5)
        pssm = self.pssm_self(xpssm)
        aa = self.aa_self(xaa)

        # ----- cross attention -----
        t5_pssm, _ = self.cross_t5_pssm(t5, pssm)
        t5_aa, _ = self.cross_t5_aa(t5, aa)

        # ----- center residue -----
        c = self.center
        z = torch.cat(
            [t5[:, c], t5_pssm[:, c], t5_aa[:, c]],
            dim=-1
        )

        z = self.fuse(z)
        return self.cls(z).squeeze(-1)
