"""Reusable training loop: optimiser/scheduler factories, class weights, early stopping, checkpointing."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

from src.utils.common import get_logger

log = get_logger("trainer")


def get_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def make_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool, seed: int, num_workers: int = 0) -> DataLoader:
    ds = TensorDataset(torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)), torch.from_numpy(y.astype(np.int64)))
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g if shuffle else None,
                      num_workers=num_workers)


def _optimizer(model, c: dict):
    n, lr, wd = c["name"], c["lr"], c.get("weight_decay", 0.0)
    if n == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    if n == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    return torch.optim.SGD(model.parameters(), lr=lr, momentum=c.get("momentum", 0.9), weight_decay=wd)


def _scheduler(opt, c: dict, epochs: int, mode: str):
    n = c["name"]
    if n == "none":
        return None
    if n == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    if n == "step":
        return torch.optim.lr_scheduler.StepLR(opt, step_size=c.get("step_size", 20), gamma=c.get("gamma", 0.5))
    return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode=mode, factor=c.get("factor", 0.5),
                                                      patience=c.get("patience", 5))


def augment_batch(x: torch.Tensor, c: dict) -> torch.Tensor:
    """Train-only SpecAugment-style masking plus Gaussian noise on (B, T, D) standardised features."""
    B, T, D = x.shape
    x = x + c.get("noise_std", 0.05) * torch.randn_like(x)
    for size, max_frac, dim in ((T, c.get("time_mask", 0.15), 1), (D, c.get("feature_mask", 0.15), 2)):
        width = (torch.rand(B, device=x.device) * max_frac * size).long()
        start = (torch.rand(B, device=x.device) * (size - width).float()).long()
        pos = torch.arange(size, device=x.device)[None]
        mask = (pos >= start[:, None]) & (pos < (start + width)[:, None])
        x = x.masked_fill(mask.unsqueeze(3 - dim), 0.0)
    return x


@torch.no_grad()
def predict_proba(model: nn.Module, X: np.ndarray, device: torch.device, batch_size: int = 128) -> np.ndarray:
    model.eval()
    out = []
    for s in range(0, len(X), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(X[s:s + batch_size], dtype=np.float32)).to(device)
        out.append(torch.softmax(model(xb), dim=1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0), dtype=np.float32)


def train_model(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, y_train: np.ndarray,
                num_classes: int, tcfg: dict, ckpt_path: Path, device: torch.device) -> dict:
    model.to(device)
    epochs = tcfg["epochs"]
    es = tcfg["early_stopping"]
    sign = 1.0 if es["mode"] == "max" else -1.0

    weights = None
    if tcfg.get("class_weights") == "balanced":
        w = compute_class_weight("balanced", classes=np.arange(num_classes), y=y_train)
        weights = torch.tensor(w, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=tcfg.get("label_smoothing", 0.0))
    opt = _optimizer(model, tcfg["optimizer"])
    sched = _scheduler(opt, tcfg["scheduler"], epochs, es["mode"])

    hist = {k: [] for k in ["train_loss", "val_loss", "train_acc", "val_acc", "val_macro_f1", "lr", "epoch_time_sec"]}
    best, best_epoch, wait = -np.inf, -1, 0
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    for epoch in range(epochs):
        t_epoch = time.perf_counter()
        model.train()
        tl = tc = tn = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            if tcfg.get("augment", {}).get("enabled"):
                xb = augment_batch(xb, tcfg["augment"])
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            if tcfg.get("grad_clip", 0) > 0:
                nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
            opt.step()
            tl += loss.item() * len(yb); tc += (logits.argmax(1) == yb).sum().item(); tn += len(yb)

        model.eval()
        vl = vc = vn = 0
        preds, trues = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                vl += criterion(logits, yb).item() * len(yb)
                p = logits.argmax(1)
                vc += (p == yb).sum().item(); vn += len(yb)
                preds.append(p.cpu().numpy()); trues.append(yb.cpu().numpy())
        val_f1 = f1_score(np.concatenate(trues), np.concatenate(preds), average="macro", zero_division=0)

        row = {"train_loss": tl / tn, "val_loss": vl / vn, "train_acc": tc / tn, "val_acc": vc / vn,
               "val_macro_f1": float(val_f1), "lr": opt.param_groups[0]["lr"]}
        row["epoch_time_sec"] = time.perf_counter() - t_epoch
        for k, v in row.items():
            hist[k].append(v)

        monitored = row[es["monitor"]]
        if sched is not None:
            sched.step(monitored) if tcfg["scheduler"]["name"] == "plateau" else sched.step()
        if sign * monitored > best + es.get("min_delta", 0.0):
            best, best_epoch, wait = sign * monitored, epoch, 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            wait += 1
        if epoch == 0 or (epoch + 1) % 5 == 0:
            log.info("epoch %3d | train loss %.4f acc %.3f | val loss %.4f acc %.3f macroF1 %.3f | lr %.2e",
                     epoch + 1, row["train_loss"], row["train_acc"], row["val_loss"], row["val_acc"],
                     row["val_macro_f1"], row["lr"])
        if wait >= es["patience"]:
            log.info("early stopping at epoch %d (best epoch %d)", epoch + 1, best_epoch + 1)
            break

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    hist["best_epoch"] = best_epoch + 1
    hist["train_time_sec"] = time.perf_counter() - t0
    hist["epochs_run"] = len(hist["train_loss"])
    ep = hist["epoch_time_sec"]
    hist["time_to_best_sec"] = float(sum(ep[:best_epoch + 1]))        # training time until the best checkpoint
    hist["mean_epoch_sec"] = float(np.mean(ep))
    hist["time_after_best_sec"] = float(sum(ep[best_epoch + 1:]))     # early-stopping patience cost
    return hist
