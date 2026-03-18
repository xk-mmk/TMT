import pandas as pd
import numpy as np
import os
import torch
from torch.utils.data import Dataset
from until import *

AA_ORDER = ['A','R','N','D','C','Q','E','G','H','I',
            'L','K','M','F','P','S','T','W','Y','V','X']




class PTMDataset(Dataset):
    def __init__(
        self,
        csv_path,
        aaindex_path,
        protT5_dir,
        pssm_dir,
        fasta_dir,
        window=31
    ):
        self.df = pd.read_csv(csv_path)
        self.window = window
        self.half = window // 2

        self.aaindex_df = load_and_normalize_aaindex(aaindex_path)

        self.protT5_dir = protT5_dir
        self.pssm_dir = pssm_dir
        self.fasta_dir = fasta_dir

        # 🔥 cache（非常重要）
        self._seq_cache = {}
        self._aaindex_cache = {}

    def __len__(self):
        return len(self.df)

    def _get_sequence(self, uniprot):
        if uniprot not in self._seq_cache:
            fasta_path = os.path.join(self.fasta_dir, f"{uniprot}.fasta")
            seq = read_single_fasta(fasta_path)
            self._seq_cache[uniprot] = seq
        return self._seq_cache[uniprot]

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # ---------- parse unique_id ----------
        uid = row['unique_id']
        uniprot, site, _, label = uid.split(';')
        site = int(site) - 1
        label = int(label)

        # ---------- load ProtT5 & PSSM ----------
        protT5 = np.load(os.path.join(self.protT5_dir, f"{uniprot}.npy"))
        pssm = load_pssm(os.path.join(self.pssm_dir, f"{uniprot}.pssm"))

        # ---------- load sequence ----------
        seq = self._get_sequence(uniprot)

        # ---------- AAindex (cached) ----------
        if uniprot not in self._aaindex_cache:
            aaindex_full = self.aaindex_df[list(seq)].T.values.astype(np.float32)
            self._aaindex_cache[uniprot] = aaindex_full
        else:
            aaindex_full = self._aaindex_cache[uniprot]

        # ---------- window slicing ----------
        start = site - self.half
        end = site + self.half + 1

        def crop(feat):
            if start < 0 or end > feat.shape[0]:
                out = np.zeros((self.window, feat.shape[1]), dtype=np.float32)
                s = max(0, start)
                e = min(end, feat.shape[0])
                out[(s-start):(s-start)+(e-s)] = feat[s:e]
                return out
            return feat[start:end]

        xt5 = torch.tensor(crop(protT5), dtype=torch.float32)
        xps = torch.tensor(crop(pssm), dtype=torch.float32)
        xa  = torch.tensor(crop(aaindex_full), dtype=torch.float32)
        y   = torch.tensor(label, dtype=torch.float32)

        return xt5, xps, xa, y
