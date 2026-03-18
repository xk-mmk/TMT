import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedKFold
import numpy as np
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

def compute_binary_metrics(y_true, y_prob, threshold=0.5):
    """
    y_true: (N,) numpy array, {0,1}
    y_prob: (N,) numpy array, [0,1]
    """
    y_pred = (y_prob >= threshold).astype(int)

    TP = np.sum((y_pred == 1) & (y_true == 1))
    TN = np.sum((y_pred == 0) & (y_true == 0))
    FP = np.sum((y_pred == 1) & (y_true == 0))
    FN = np.sum((y_pred == 0) & (y_true == 1))

    eps = 1e-8

    acc = (TP + TN) / (TP + TN + FP + FN + eps)
    sn = TP / (TP + FN + eps)   # Sensitivity / Recall
    sp = TN / (TN + FP + eps)   # Specificity

    mcc = (TP * TN - FP * FN) / np.sqrt(
        (TP + FP) * (TP + FN) * (TN + FP) * (TN + FN) + eps
    )

    auc = roc_auc_score(y_true, y_prob)
    auprc = average_precision_score(y_true, y_prob)

    return {
        "ACC": acc,
        "Sn": sn,
        "Sp": sp,
        "MCC": mcc,
        "AUC": auc,
        "AUPRC": auprc
    }


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0

    for xt5, xpssm, xaa, y in loader:
        xt5 = xt5.to(device)
        xpssm = xpssm.to(device)
        xaa = xaa.to(device)
        y = y.to(device)

        optimizer.zero_grad()
        logits = model(xt5, xpssm, xaa)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * y.size(0)

    return total_loss / len(loader.dataset)

@torch.no_grad()
def eval_one_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    probs, labels = [], []

    for xt5, xpssm, xaa, y in loader:
        xt5 = xt5.to(device)
        xpssm = xpssm.to(device)
        xaa = xaa.to(device)
        y = y.to(device)

        logits = model(xt5, xpssm, xaa)
        loss = criterion(logits, y)

        total_loss += loss.item() * y.size(0)
        probs.append(torch.sigmoid(logits).cpu())
        labels.append(y.cpu())

    probs = torch.cat(probs).numpy()
    labels = torch.cat(labels).numpy()

    metrics = compute_binary_metrics(labels, probs)

    return total_loss / len(loader.dataset), metrics

def run_5fold_cv(
    dataset,
    model_fn,
    device,
    batch_size=16,
    epochs=20,
    lr=1e-4,
    num_workers=4
):
    labels = dataset.df['unique_id'].apply(
        lambda x: int(x.split(';')[-1])
    ).values

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(labels)), labels)):
        print(f"\n===== Fold {fold+1}/5 =====")

        train_set = Subset(dataset, train_idx)
        val_set = Subset(dataset, val_idx)

        train_loader = DataLoader(
            train_set, batch_size=batch_size,
            shuffle=True, num_workers=num_workers, pin_memory=True
        )
        val_loader = DataLoader(
            val_set, batch_size=batch_size,
            shuffle=False, num_workers=num_workers, pin_memory=True
        )

        model = model_fn().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        criterion = torch.nn.BCEWithLogitsLoss()

        best_auc = 0.0

        for epoch in range(1, epochs + 1):
            train_loss = train_one_epoch(
                model, train_loader, optimizer, criterion, device
            )

            val_loss, metrics = eval_one_epoch(
                model, val_loader, criterion, device
            )

            print(
                f"Epoch {epoch:02d} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"AUC: {metrics['AUC']:.4f} | "
                f"AUPRC: {metrics['AUPRC']:.4f} | "
                f"ACC: {metrics['ACC']:.4f} | "
                f"MCC: {metrics['MCC']:.4f} | "
                f"Sn: {metrics['Sn']:.4f} | "
                f"Sp: {metrics['Sp']:.4f}"
            )

            # 仍然用 AUC 或 MCC 作为 early stopping 标准（推荐 MCC）
            if metrics['MCC'] > best_mcc:
                best_mcc = metrics['MCC']
                torch.save(model.state_dict(), f"best_model_fold{fold}.pt")

        fold_results.append(best_auc)
        print(f"[Fold {fold}] Best AUC = {best_auc:.4f}")

    print("\n===== 5-Fold CV Result =====")
    print("AUCs:", fold_results)
    print("Mean AUC:", np.mean(fold_results))
    print("Std  AUC:", np.std(fold_results))




if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = PTMDataset(
        csv_path="data.csv",
        aaindex_path="aaindex.tsv",
        protT5_dir="protT5/",
        pssm_dir="pssm/",
        window=31
    )

    def build_model():
        return TriModalHierarchicalAttn(
            d_t5=1024,
            d_pssm=20,
            d_aa=100,
            d_model=256,
            nhead=4,
            window=31
        )

    run_5fold_cv(
        dataset=dataset,
        model_fn=build_model,
        device=device,
        batch_size=8,      # ProtT5 建议小 batch
        epochs=20,
        lr=1e-4
    )
