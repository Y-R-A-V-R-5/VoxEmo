"""Architecture profile: parameters, size and latency measured ONCE per architecture.

Parameters and inference latency are properties of the architecture (at a given input size), not of an experiment,
so they are measured here under identical conditions (same input, 1 CPU thread, warm-up, many repeats, median)
instead of being re-measured, with noise, inside every run.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src.feature_engineering.spec import BASE_FEATURES
from src.utils.config import resolve


def profile_architectures(cfg: dict, save: bool = True) -> pd.DataFrame:
    import torch
    from src.models.architectures import build_model, count_parameters
    pp, hop = cfg["preprocessing"], cfg["features"]["params"]["hop_length"]
    T = 1 + int(round(pp["sample_rate"] * pp["duration"]["target_sec"])) // hop
    from src.feature_engineering.spec import specs_from_cfg
    D = sum(s.hi - s.lo if s.sliced else {"spectral": 4 + cfg["features"]["params"]["contrast_bands"] + 1,
                                          "energy": 2, "pitch": 2, "voice_quality": 3}[s.name]
            for s in specs_from_cfg({**cfg["features"], "groups": BASE_FEATURES}))
    n_cls = len(cfg["data"]["label_set"])
    lat = cfg["evaluation"]["latency"]
    torch.set_num_threads(1)
    rows = []
    for name, p in cfg["models"]["presets"].items():
        torch.manual_seed(0)
        model = build_model(cfg["models"], name, D, n_cls).eval()
        x = torch.randn(1, T, D)
        with torch.no_grad():
            for _ in range(max(lat["warmup"], 20)):
                model(x)
            times = []
            for _ in range(max(lat["runs"], 100)):
                t0 = time.perf_counter(); model(x); times.append((time.perf_counter() - t0) * 1000)
        n = count_parameters(model)
        rows.append({"model": name, "cell": p["rnn_type"], "bidirectional": p.get("bidirectional", False),
                     "rnn_layers": p["num_layers"], "hidden_size": p["hidden_size"], "cnn": bool(p.get("cnn_channels")),
                     "input_dim": D, "frames": T, "n_params": n, "size_mb": round(n * 4 / 1e6, 3),
                     "latency_cpu_ms": float(np.median(times)), "latency_cpu_p95_ms": float(np.percentile(times, 95))})
    df = pd.DataFrame(rows)
    if save:
        out = resolve("reports") / "model_comparison"
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "architecture_profile.csv", index=False)
    return df
