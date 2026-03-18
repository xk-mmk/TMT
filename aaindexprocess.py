import pandas as pd
import numpy as np

AA_ORDER = ['A','R','N','D','C','Q','E','G','H','I',
            'L','K','M','F','P','S','T','W','Y','V','X']


def load_and_normalize_aaindex(aaindex_path):
    """
    返回:
        df_norm: DataFrame (index=properties, columns=AA)
    """
    df = pd.read_csv(aaindex_path, sep='\t', index_col=0)

    # 保证 AA 顺序一致
    df = df[AA_ORDER]

    # z-score 按“属性维度”（行）
    mean = df.mean(axis=1)
    std = df.std(axis=1) + 1e-8
    df_norm = df.sub(mean, axis=0).div(std, axis=0)

    return df_norm

def seq_to_aaindex_embedding(seq, aaindex_df):
    """
    seq: protein sequence (str)
    aaindex_df: normalized AAindex DataFrame
    return: np.ndarray (L, 100)
    """
    # 非标准氨基酸 → X
    seq = [aa if aa in aaindex_df.columns else 'X' for aa in seq]

    # 直接列索引 + 转置
    emb = aaindex_df[seq].T.values.astype(np.float32)
    return emb

if __name__ == "__main__":
    aaindex_path = "aaindex_100.tsv"
    seq = "ACDEFGHIKLMNPQRSTVWY"

    aaindex_df = load_and_normalize_aaindex(aaindex_path)
    emb = seq_to_aaindex_embedding(seq, aaindex_df)

    print("Embedding shape:", emb.shape)  # (L, 100)
    np.save("aaindex_L100.npy", emb)
