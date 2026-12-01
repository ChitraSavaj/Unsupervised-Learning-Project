"""COMP 257 - Final Project, Section 5: Supervised Neural Network Classifier (PyTorch ANN)."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import scipy.io
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix, ConfusionMatrixDisplay
)

OUT = Path("plots")
MODELS = Path("models")
OUT.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# --- 1. Load & Preprocess (exact same split/pipeline as Checkpoint #1) ---
mat = scipy.io.loadmat("umist_cropped.mat")
facedat = mat["facedat"][0]
names = [str(n[0]) for n in mat["dirnames"][0]]

X = np.vstack([imgs.transpose(2, 0, 1).reshape(imgs.shape[2], -1) for imgs in facedat]).astype(np.float32)
y = np.concatenate([[i] * imgs.shape[2] for i, imgs in enumerate(facedat)])

X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)

scaler = MinMaxScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

# PCA 95% (99 comps): supervised ANN leverages fine facial detail without Euclidean clustering noise
pca = PCA(n_components=0.95, random_state=SEED)
X_train_pca = pca.fit_transform(X_train_s)
X_val_pca = pca.transform(X_val_s)
X_test_pca = pca.transform(X_test_s)

# --- 2. Optional Cluster Features: K-Means Centroid Distances (k=25 from Elbow knee, fit on train only) ---
km = KMeans(n_clusters=25, n_init=20, random_state=SEED).fit(X_train_pca)
dist_scaler = MinMaxScaler()
d_train = dist_scaler.fit_transform(km.transform(X_train_pca))
d_val = dist_scaler.transform(km.transform(X_val_pca))
d_test = dist_scaler.transform(km.transform(X_test_pca))

X_train_enh = np.hstack([X_train_pca, d_train]).astype(np.float32)
X_val_enh = np.hstack([X_val_pca, d_val]).astype(np.float32)
X_test_enh = np.hstack([X_test_pca, d_test]).astype(np.float32)
print(f"Features -> PCA only: {X_train_pca.shape[1]}, PCA + Cluster Distances: {X_train_enh.shape[1]}")

# --- 3. Neural Network (ANN) & Training Loop ---
def build_ann(in_dim, dropout=0.3):
    return nn.Sequential(
        nn.Linear(in_dim, 128), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(64, 20),
    )

def train_ann(X_tr, y_tr, X_va, y_va, lr=3e-3, batch_size=32, dropout=0.3, weight_decay=1e-4, epochs=120):
    torch.manual_seed(SEED)
    model = build_ann(X_tr.shape[1], dropout=dropout)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    loader = DataLoader(
        TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.long)),
        batch_size=batch_size, shuffle=True,
    )
    x_tr_t, y_tr_t = torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.long)
    x_va_t, y_va_t = torch.tensor(X_va, dtype=torch.float32), torch.tensor(y_va, dtype=torch.long)

    hist = {"tr_loss": [], "va_loss": [], "tr_acc": [], "va_acc": []}
    best_state, best_va_loss = None, float("inf")
    for _ in range(epochs):
        model.train()
        for bx, by in loader:
            opt.zero_grad()
            loss_fn(model(bx), by).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            tr_out, va_out = model(x_tr_t), model(x_va_t)
            tr_l, va_l = loss_fn(tr_out, y_tr_t).item(), loss_fn(va_out, y_va_t).item()
            hist["tr_loss"].append(tr_l)
            hist["va_loss"].append(va_l)
            hist["tr_acc"].append((tr_out.argmax(1) == y_tr_t).float().mean().item())
            hist["va_acc"].append((va_out.argmax(1) == y_va_t).float().mean().item())
            if va_l < best_va_loss:
                best_va_loss = va_l
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, hist

def evaluate(model, X_ev, y_ev):
    model.eval()
    with torch.no_grad():
        preds = model(torch.tensor(X_ev, dtype=torch.float32)).argmax(1).numpy()
    acc = accuracy_score(y_ev, preds)
    p, r, f1, _ = precision_recall_fscore_support(y_ev, preds, average="macro", zero_division=0)
    return {"acc": acc, "prec": p, "rec": r, "f1": f1, "preds": preds}

# --- 4. Hyperparameter Tuning on Validation Set ---
print("\nHyperparameter tuning (validation accuracy, PCA + Cluster features):")
configs = [
    {"lr": 1e-3, "batch_size": 32, "dropout": 0.2, "weight_decay": 1e-4},
    {"lr": 3e-3, "batch_size": 32, "dropout": 0.3, "weight_decay": 1e-4},
    {"lr": 3e-3, "batch_size": 16, "dropout": 0.3, "weight_decay": 1e-3},
    {"lr": 5e-3, "batch_size": 32, "dropout": 0.4, "weight_decay": 1e-3},
]
best_cfg, best_va_acc = None, -1.0
for cfg in configs:
    m, _ = train_ann(X_train_enh, y_train, X_val_enh, y_val, **cfg)
    va = evaluate(m, X_val_enh, y_val)
    print(f"  {cfg} -> val_acc={va['acc']:.3f}, val_f1={va['f1']:.3f}")
    if va["acc"] > best_va_acc:
        best_va_acc, best_cfg = va["acc"], cfg
print(f"Best config: {best_cfg}")

# --- 5. Impact of Cluster Features: PCA-only vs. PCA + K-Means Distances ---
m_pca, hist_pca = train_ann(X_train_pca.astype(np.float32), y_train, X_val_pca.astype(np.float32), y_val, **best_cfg)
m_enh, hist_enh = train_ann(X_train_enh, y_train, X_val_enh, y_val, **best_cfg)

print(f"\n{'Model':<26} {'Split':<6} {'Acc':>6} {'Prec':>6} {'Rec':>6} {'F1':>6}")
results = {}
for label, model, xv, xt in [
    ("ANN (PCA only)", m_pca, X_val_pca.astype(np.float32), X_test_pca.astype(np.float32)),
    ("ANN (PCA + Cluster Dist)", m_enh, X_val_enh, X_test_enh),
]:
    for sname, xs, ys in [("Val", xv, y_val), ("Test", xt, y_test)]:
        r = evaluate(model, xs, ys)
        results[(label, sname)] = r
        print(f"{label:<26} {sname:<6} {r['acc']:6.3f} {r['prec']:6.3f} {r['rec']:6.3f} {r['f1']:6.3f}")

# Pick final model by validation F1 (tie-break: simpler PCA-only model, Occam's razor)
use_enh = results[("ANN (PCA + Cluster Dist)", "Val")]["f1"] > results[("ANN (PCA only)", "Val")]["f1"]
final_name = "ANN (PCA + Cluster Dist)" if use_enh else "ANN (PCA only)"
final_model = m_enh if use_enh else m_pca
final_hist = hist_enh if use_enh else hist_pca
test_res = results[(final_name, "Test")]
print(f"\nSelected final model: {final_name} (Test Acc={test_res['acc']:.3f}, Macro F1={test_res['f1']:.3f})")

# --- 6. Save Trained Model & Preprocessing Pipeline ---
torch.save({
    "state_dict": final_model.state_dict(),
    "in_dim": X_train_enh.shape[1] if use_enh else X_train_pca.shape[1],
    "use_cluster_features": use_enh,
    "config": best_cfg,
    "names": names,
}, MODELS / "face_classifier.pt")
joblib.dump({"scaler": scaler, "pca": pca, "kmeans": km, "dist_scaler": dist_scaler}, MODELS / "preprocessors.joblib")

# --- 7. Plots: Training Curves, Confusion Matrix & Sample Predictions ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(final_hist["tr_loss"], label="Train Loss")
axes[0].plot(final_hist["va_loss"], label="Val Loss")
axes[0].set(title=f"Loss Curves — {final_name}", xlabel="Epoch", ylabel="Cross-Entropy Loss")
axes[0].legend()
axes[1].plot(final_hist["tr_acc"], label="Train Acc")
axes[1].plot(final_hist["va_acc"], label="Val Acc")
axes[1].set(title=f"Accuracy Curves — {final_name}", xlabel="Epoch", ylabel="Accuracy")
axes[1].legend()
fig.tight_layout()
fig.savefig(OUT / "06_training_curves.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 8))
ConfusionMatrixDisplay(confusion_matrix(y_test, test_res["preds"]), display_labels=names).plot(
    ax=ax, cmap="Blues", colorbar=False, xticks_rotation=45
)
ax.set_title(f"Test Confusion Matrix — {final_name} (Acc={test_res['acc']:.1%})")
fig.tight_layout()
fig.savefig(OUT / "07_confusion_matrix.png", dpi=150)
plt.close(fig)

# 12 sample test images (include any misclassified ones first so errors are visible too)
preds = test_res["preds"]
wrong = np.where(preds != y_test)[0]
right = np.where(preds == y_test)[0]
sample_idx = np.concatenate([wrong[:4], right[: 12 - min(4, len(wrong))]])
fig, axes = plt.subplots(3, 4, figsize=(10, 8))
for ax, i in zip(axes.flat, sample_idx):
    ax.imshow(X_test[i].reshape(112, 92), cmap="gray")
    ok = preds[i] == y_test[i]
    ax.set_title(f"True: {names[y_test[i]]} | Pred: {names[preds[i]]}", color="green" if ok else "crimson", fontsize=9)
    ax.axis("off")
fig.suptitle(f"Sample Test Predictions — {final_name}")
fig.tight_layout()
fig.savefig(OUT / "08_sample_predictions.png", dpi=150)
plt.close(fig)

# --- Sanity checks ---
assert test_res["acc"] > 0.85, f"Unexpectedly low test accuracy: {test_res['acc']}"
assert (MODELS / "face_classifier.pt").exists() and (MODELS / "preprocessors.joblib").exists()
assert all((OUT / f).exists() for f in ["06_training_curves.png", "07_confusion_matrix.png", "08_sample_predictions.png"])
print("All checks passed. Models saved to models/ and plots to plots/")
