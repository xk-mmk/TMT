import numpy as np
import pandas as pd

AA_ORDER = ['A','R','N','D','C','Q','E','G','H','I',
            'L','K','M','F','P','S','T','W','Y','V','X']


def read_pssm(pssm_file):
    """
    return: (L, 20) numpy array
    """
    matrix = []

    with open(pssm_file) as f:
        for line in f:
            if line.strip() == "":
                continue
            parts = line.split()
            if len(parts) != 44:
                continue  # 跳过 header / footer

            try:
                int(parts[0])  # residue index
            except ValueError:
                continue

            scores = list(map(int, parts[2:22]))
            matrix.append(scores)

    return np.array(matrix, dtype=np.float32)

def load_pssm(pssm_file, normalize=True):
    pssm = read_pssm(pssm_file)

    if normalize:
        pssm = 1 / (1 + np.exp(-pssm))  # sigmoid

    return pssm

def load_and_normalize_aaindex(path):
    df = pd.read_csv(path, sep='\t', index_col=0)
    df = df[AA_ORDER]

    mean = df.mean(axis=1)
    std = df.std(axis=1) + 1e-8
    df = df.sub(mean, axis=0).div(std, axis=0)

    return df

def read_single_fasta(path):
    seq = []
    with open(path) as f:
        for line in f:
            if not line.startswith(">"):
                seq.append(line.strip())
    return "".join(seq)
