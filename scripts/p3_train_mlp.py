"""
Train an action classifier on the windows from p2_create_dataset.py.

    python scripts/p3_train_mlp.py --data refined_body --model mlp            # train fold!=0, val fold 0, save checkpoint
    python scripts/p3_train_mlp.py --data refined_eng --model cnn --cv       # 5-fold video cross-validation
    python scripts/p3_train_mlp.py --data refined_eng --model cnn --augment  # random yaw rotation while training

--model  mlp : template MLP (flatten -> 128 -> 64)
         cnn : 1D temporal CNN over the 30 frames
         gru : 1-layer GRU
--augment rotates the 33 joints around the vertical axis by a random angle per
          window, so the model cannot use the camera direction (squat/lunge are
          filmed from the side, jumping jacks from the front).

Features are standardised with the training-set mean/std; both are stored in
the checkpoint so p4_predict.py applies the same scaling.
"""

from pathlib import Path
import argparse
import json

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results" / "classification"

BATCH_SIZE = 32
EPOCHS = 40
LEARNING_RATE = 1e-3
SEED = 42


# ----------------------------------------------------------------- models
class ActionMLP(nn.Module):
    def __init__(self, seq_len=30, n_features=99, num_classes=3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(seq_len * n_features, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x)


class ActionCNN(nn.Module):
    """Temporal 1D convolution: looks at short joint-movement patterns over time."""

    def __init__(self, seq_len=30, n_features=99, num_classes=3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_features, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, num_classes))

    def forward(self, x):                       # x (B, T, F)
        return self.head(self.conv(x.transpose(1, 2)))


class ActionGRU(nn.Module):
    def __init__(self, seq_len=30, n_features=99, num_classes=3):
        super().__init__()
        self.gru = nn.GRU(n_features, 64, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(64, num_classes))

    def forward(self, x):
        _, h = self.gru(x)
        return self.head(h[-1])


MODELS = {"mlp": ActionMLP, "cnn": ActionCNN, "gru": ActionGRU}


def build_model(kind, seq_len, n_features, num_classes):
    return MODELS[kind](seq_len=seq_len, n_features=n_features, num_classes=num_classes)


# ------------------------------------------------------------ augmentation
def random_yaw(X):
    """Rotate the first 99 features (33 joints x xyz) around the y axis."""
    B, T, _ = X.shape
    th = torch.rand(B, device=X.device) * 2 * np.pi
    c, s = torch.cos(th), torch.sin(th)
    R = torch.zeros(B, 3, 3, device=X.device)
    R[:, 0, 0], R[:, 0, 2], R[:, 1, 1], R[:, 2, 0], R[:, 2, 2] = c, s, 1, -s, c
    j = X[:, :, :99].reshape(B, T, 33, 3)
    j = torch.einsum("bij,btkj->btki", R, j)
    return torch.cat([j.reshape(B, T, 99), X[:, :, 99:]], dim=2)


# ---------------------------------------------------------------- training
def train_one(X_tr, y_tr, X_va, y_va, kind, num_classes, augment, device, verbose=True):
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # augmentation must see unscaled joints, so it rotates before standardising
    mean = X_tr.reshape(-1, X_tr.shape[2]).mean(0)
    std = X_tr.reshape(-1, X_tr.shape[2]).std(0) + 1e-6
    if augment:   # rotation mixes x and z, so they must share one scale
        xyz_std = std[:99].reshape(33, 3)
        xyz_std[:, [0, 2]] = xyz_std[:, [0, 2]].mean(1, keepdims=True)
        xyz_mean = mean[:99].reshape(33, 3)
        xyz_mean[:, [0, 2]] = 0.0
        std[:99], mean[:99] = xyz_std.ravel(), xyz_mean.ravel()
    mean_t = torch.tensor(mean, dtype=torch.float32, device=device)
    std_t = torch.tensor(std, dtype=torch.float32, device=device)

    tr = DataLoader(TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr)),
                    batch_size=BATCH_SIZE, shuffle=True)
    va_X = torch.tensor(X_va, device=device)
    va_y = torch.tensor(y_va, device=device)

    model = build_model(kind, X_tr.shape[1], X_tr.shape[2], num_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    best = (-1.0, None, None)
    for epoch in range(EPOCHS):
        model.train()
        tot, correct, n = 0.0, 0, 0
        for X, y in tr:
            X, y = X.to(device), y.to(device)
            if augment:
                X = random_yaw(X)
            logits = model((X - mean_t) / std_t)
            loss = loss_fn(logits, y)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(y); correct += (logits.argmax(1) == y).sum().item(); n += len(y)

        model.eval()
        with torch.no_grad():
            logits = model((va_X - mean_t) / std_t)
            va_loss = loss_fn(logits, va_y).item()
            pred = logits.argmax(1)
            prob = torch.softmax(logits, 1)
            va_acc = (pred == va_y).float().mean().item()
        if verbose:
            print(f"Epoch {epoch + 1:02d}/{EPOCHS} | Train Loss {tot / n:.4f} Acc {correct / n:.3f} "
                  f"| Val Loss {va_loss:.4f} Acc {va_acc:.3f}")
        if va_acc > best[0]:
            best = (va_acc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    pred.cpu().numpy())

    train_one.last_prob = prob.cpu().numpy()      # last-epoch probabilities (for smoothing)
    last_pred = pred.cpu().numpy()
    return model, best, last_pred, mean, std


def confusion(y_true, y_pred, n):
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def print_cm(cm, names):
    w = max(len(s) for s in names) + 2
    print(" " * w + "".join(f"{s[:10]:>12}" for s in names) + "   <- predicted")
    for i, s in enumerate(names):
        print(f"{s:<{w}}" + "".join(f"{v:>12d}" for v in cm[i]) + f"   recall {cm[i, i] / max(cm[i].sum(), 1):.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="refined_body", help="folder name under data/dataset/")
    ap.add_argument("--model", default="mlp", choices=list(MODELS))
    ap.add_argument("--cv", action="store_true", help="5-fold cross-validation by video")
    ap.add_argument("--augment", action="store_true", help="random yaw rotation")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    global SEED
    SEED = args.seed

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = DATA_ROOT / args.data
    d = np.load(data_dir / "all.npz")
    X, y, video, fold = d["X"], d["y"], d["video"], d["fold"]
    labels = json.loads((data_dir / "labels.json").read_text())
    names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    tag = f"{args.data}_{args.model}" + ("_aug" if args.augment else "") + (f"_s{args.seed}" if args.seed != 42 else "")
    print(f"Device: {device} | data {args.data} {X.shape} | model {args.model} | augment {args.augment}")

    if args.cv:
        # Report the last-epoch prediction of each fold: picking the best epoch on
        # the held-out fold would leak test information into the CV score.
        y_all, p_all, rows = [], [], []
        prob_all = np.zeros((len(y), len(labels)), np.float32)
        for k in sorted(np.unique(fold)):
            te = fold == k
            _, _, pred, _, _ = train_one(X[~te], y[~te], X[te], y[te], args.model,
                                         len(labels), args.augment, device, verbose=False)
            prob_all[te] = train_one.last_prob
            acc = (pred == y[te]).mean()
            print(f"fold {k}: window acc {acc:.3f}  held-out videos {sorted(map(str, set(video[te])))}")
            for v in sorted(set(video[te])):
                m = video[te] == v
                rows.append({"fold": int(k), "video": str(v), "label": names[y[te][m][0]],
                             "window_acc": float((pred[m] == y[te][m]).mean()),
                             "video_pred": names[np.bincount(pred[m], minlength=len(names)).argmax()]})
            y_all.append(y[te]); p_all.append(pred)
        y_all, p_all = np.concatenate(y_all), np.concatenate(p_all)
        cm = confusion(y_all, p_all, len(names))
        acc = float((y_all == p_all).mean())
        vid_acc = float(np.mean([r["label"] == r["video_pred"] for r in rows]))
        print(f"\n5-fold CV  window accuracy {acc:.3f}  |  video accuracy (majority vote) {vid_acc:.3f}")
        print_cm(cm, names)
        for r in rows:
            if r["window_acc"] < 0.8:
                print(f"  weak: {r['video']:<16} window acc {r['window_acc']:.2f} -> video pred {r['video_pred']}")

        RESULT_DIR.mkdir(parents=True, exist_ok=True)
        (RESULT_DIR / f"cv_{tag}.json").write_text(json.dumps(
            {"data": args.data, "model": args.model, "augment": args.augment, "seed": args.seed,
             "window_acc": acc, "video_acc": vid_acc, "confusion": cm.tolist(),
             "labels": names, "videos": rows}, indent=2))
        # held-out window probabilities, for evaluating temporal smoothing (p5_smoothing.py)
        np.savez(RESULT_DIR / f"cvprob_{tag}.npz", prob=prob_all, y=y, video=video, fold=fold,
                 start=d["start"] if "start" in d.files else np.zeros(len(y), np.int64))
        return

    tr = fold != 0
    _, (best_acc, state, pred), _, mean, std = train_one(
        X[tr], y[tr], X[~tr], y[~tr], args.model, len(labels), args.augment, device)
    print(f"\nBest validation accuracy: {best_acc:.3f}  (val videos {sorted(map(str, set(video[~tr])))})")
    print_cm(confusion(y[~tr], pred, len(names)), names)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = MODEL_DIR / f"best_{tag}.pth"
    meta = json.loads((data_dir / "meta.json").read_text())
    torch.save({"state_dict": state, "model": args.model, "labels": labels,
                "mean": mean, "std": std, "meta": meta,
                "seq_len": int(X.shape[1]), "n_features": int(X.shape[2])}, ckpt)
    print(f"Saved {ckpt}")


if __name__ == "__main__":
    main()
