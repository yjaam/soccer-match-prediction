#!/usr/bin/env python3
"""Train one longitudinal LSTM on all available feature modules jointly.

Run a_prepare_data.py first. Inputs are inner-joined by game_id before history
is built, so each history step describes the same match across all modules.
Only games present in every selected module are retained, including in history.
The upstream train-only standardization is reused; PCA initialization is fit
on the fit subset only. Outputs are separate from the multimodal artifacts.

Example: python 4_neural_network/b3_LSTM_unimodal.py --epochs 100
"""

from __future__ import annotations

import argparse
import importlib
import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from b3_RNN_LSTM import (
    BaselineConfig, FINAL_DATA_DIR, MISC_DIR, RESULT_DATA_DIR, SequenceRateModel,
    collate_simple_batch, compute_metrics, poisson_nll_loss, set_seed,
)
from pcs_init import pca_projection

preparation = importlib.import_module("a2_prepare_lstm_data")
input_preparation = importlib.import_module("a_prepare_data")
MODULES = ("lineup", "player_stats", "skill_matchups", "match_stats",
           "league", "season", "matchup")
MODEL_PATH = RESULT_DATA_DIR / "lstm_unimodal_model.pt"
PRED_PATH = RESULT_DATA_DIR / "lstm_unimodal_predictions.csv"
TRAIN_PRED_PATH = RESULT_DATA_DIR / "lstm_unimodal_train_predictions.csv"
SUMMARY_PATH = RESULT_DATA_DIR / "lstm_unimodal_summary.json"


@dataclass
class UnimodalConfig(BaselineConfig):
    modules: tuple[str, ...] = MODULES
    seq_len: int = preparation.SEQ_LEN


def load_merged_split(split, modules, metadata, data_dir=FINAL_DATA_DIR, goals=None):
    """Load standardized features and use the pipeline's shared goals source."""
    if not modules or len(set(modules)) != len(modules):
        raise ValueError("Select at least one module, without duplicates.")
    merged = None
    feature_cols = []
    for name in modules:
        if name not in metadata:
            raise KeyError(f"Module {name!r} missing from nn_module_metadata.json")
        info = metadata[name]
        if info["key_col"] != "game_id":
            raise ValueError(f"{name} does not use game_id as its key")
        cols = info["feature_cols"]
        if not cols or len(set(cols)) != len(cols):
            raise ValueError(f"{name} has no features or duplicate feature names")
        path = data_dir / f"nn_input_{name}_{split}.csv"
        frame = pd.read_csv(path, usecols=["game_id", "HG", "AG", *cols],
                            dtype={"game_id": str})
        if frame["game_id"].isna().any() or frame["game_id"].duplicated().any():
            raise ValueError(f"{name} {split} contains missing or duplicate game_id values")
        if frame[["HG", "AG"]].isna().any().any():
            raise ValueError(f"{name} {split} contains missing goals")
        renamed = {col: f"{name}__{col}" for col in cols}
        renamed.update({"HG": f"{name}__HG", "AG": f"{name}__AG"})
        frame = frame.rename(columns=renamed)
        feature_cols.extend(f"{name}__{col}" for col in cols)
        if merged is None:
            merged = frame
        else:
            merged = merged.merge(frame, on="game_id", how="inner", validate="one_to_one")
        print(f"  {split} {name}: {len(frame):,} rows, {len(merged):,} shared")
    if merged.empty:
        raise ValueError(f"No shared games in {split}")
    if goals is None:
        goals = input_preparation._goals_frame()
    merged = merged.merge(goals[["game_id", "HG", "AG"]], on="game_id", how="left",
                          validate="one_to_one")
    if merged[["HG", "AG"]].isna().any().any():
        raise ValueError(f"Shared goals source has missing labels for {split} games")
    for name in modules:
        disagree = (~merged[f"{name}__HG"].eq(merged["HG"]) |
                    ~merged[f"{name}__AG"].eq(merged["AG"])).sum()
        if disagree:
            print(f"  WARNING: {split} {name} disagrees with shared goals for {disagree:,} games")
        merged = merged.drop(columns=[f"{name}__HG", f"{name}__AG"])
    merged[feature_cols] = merged[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return merged.reset_index(drop=True), feature_cols


class JointSequenceDataset(Dataset):
    """Generate aligned histories on demand instead of storing a huge flat CSV."""

    def __init__(self, frame, feature_cols, seq_len):
        if seq_len < 1:
            raise ValueError("seq_len must be positive")
        self.features = frame[feature_cols].to_numpy(dtype=np.float32)
        self.ids = frame["game_id"].astype(str).to_numpy()
        self.hg = frame["HG"].to_numpy(dtype=np.float32)
        self.ag = frame["AG"].to_numpy(dtype=np.float32)
        self.seq_len = seq_len
        dates, self.home, self.away = preparation._parse_ids(frame["game_id"])
        self.day = (dates.astype("int64") // 86_400_000_000_000).to_numpy()
        season = preparation._season_of(dates)
        order = np.lexsort((self.ids, self.day))
        teams, pairs = {}, {}
        for i in order:
            teams.setdefault(self.home[i], []).append(i)
            teams.setdefault(self.away[i], []).append(i)
            pairs.setdefault(tuple(sorted((self.home[i], self.away[i]))), []).append(i)
        teams = {key: np.asarray(value) for key, value in teams.items()}
        pairs = {key: np.asarray(value) for key, value in pairs.items()}
        self.history = np.full((len(frame), len(preparation.SERIES), seq_len), -1, dtype=np.int32)
        for i in range(len(frame)):
            for s, team in ((0, self.home[i]), (1, self.away[i])):
                candidates = teams[team]
                prior = candidates[self.day[candidates] < self.day[i]]
                self._store(i, s, prior)
                self._store(i, s + 2, prior[season[prior] == season[i]])
            candidates = pairs[tuple(sorted((self.home[i], self.away[i])))]
            self._store(i, 4, candidates[self.day[candidates] < self.day[i]])

    def _store(self, i, series, indices):
        indices = indices[-self.seq_len:]
        if len(indices):
            self.history[i, series, -len(indices):] = indices

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        n_features = self.features.shape[1]
        seq = np.zeros((len(preparation.SERIES), self.seq_len,
                        n_features + len(preparation.CONTEXT_DIMS)), dtype=np.float32)
        for s, indices in enumerate(self.history[i]):
            valid = indices >= 0
            rows = indices[valid]
            team = self.away[i] if s in (1, 3) else self.home[i]
            is_home = self.home[rows] == team
            seq[s, valid, :n_features] = self.features[rows]
            seq[s, valid, n_features] = is_home
            seq[s, valid, n_features + 1] = np.where(is_home, self.hg[rows], self.ag[rows])
            seq[s, valid, n_features + 2] = np.where(is_home, self.ag[rows], self.hg[rows])
            seq[s, valid, n_features + 3] = np.log1p(self.day[i] - self.day[rows]) / 8.0
            seq[s, valid, n_features + 4] = 1.0
        return {"game_id": self.ids[i],
                "x": torch.from_numpy(np.concatenate((self.features[i], seq.ravel()))),
                "HG": torch.tensor(self.hg[i]), "AG": torch.tensor(self.ag[i]),
                "outcome": torch.tensor(0 if self.hg[i] > self.ag[i] else
                                        1 if self.hg[i] == self.ag[i] else 2)}


def make_loader(dataset, indices, config, shuffle=False):
    return DataLoader(Subset(dataset, indices), batch_size=config.batch_size, shuffle=shuffle,
                      collate_fn=collate_simple_batch)


def fit_model(dataset, fit_indices, val_indices, config, device):
    """Fit the existing sequence architecture on the joint feature vector."""
    train_loader = make_loader(dataset, fit_indices, config, shuffle=True)
    val_loader = make_loader(dataset, val_indices, config)
    n_current = dataset.features.shape[1]
    weights = None
    if config.use_pcsinit:
        weights = pca_projection(dataset.features[fit_indices], config.pcsinit_variance,
                                 config.pcsinit_subset_fraction, config.seed)
    model = SequenceRateModel(
        n_current, len(preparation.SERIES), config.seq_len,
        n_current + len(preparation.CONTEXT_DIMS),
        float(dataset.hg[fit_indices].mean()), float(dataset.ag[fit_indices].mean()),
        proj=config.seq_proj, hidden=config.seq_hidden, num_layers=config.seq_layers,
        cur_hidden=config.cur_hidden, dropout=config.module_dropout,
        pca_weights=weights, pca_activation=config.pcsinit_activation,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                  weight_decay=config.weight_decay)
    frozen = weights is not None and config.pcsinit_frozen_epochs > 0
    model.set_pca_frozen(frozen)
    best_loss, best_state, best_epoch, patience = float("inf"), None, 0, 0
    for epoch in range(1, config.epochs + 1):
        if frozen and epoch > config.pcsinit_frozen_epochs:
            model.set_pca_frozen(False)
            frozen, patience = False, 0
        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            lh, la = model(batch["x"].to(device))
            loss = poisson_nll_loss(lh, la, batch["HG"].to(device), batch["AG"].to(device))
            loss.backward()
            optimizer.step()
        metrics = compute_metrics(model, val_loader, device, config.max_goals)
        if metrics["loss"] < best_loss:
            best_loss, best_epoch, patience = metrics["loss"], epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
        if epoch == 1 or epoch % 10 == 0:
            print(f"  Epoch {epoch:03d} | Val loss {metrics['loss']:.4f} | Acc {metrics['accuracy']:.3f}")
        if not frozen and patience >= config.patience:
            print(f"  Early stopping at epoch {epoch}")
            break
    if best_state is None:
        raise RuntimeError("Training produced no finite validation loss")
    model.load_state_dict(best_state)
    return model, best_epoch


def prediction_frame(model, loader, device):
    model.eval()
    rows = []
    with torch.no_grad():
        for batch in loader:
            lh, la = model(batch["x"].to(device))
            lh, la = lh.cpu().numpy(), la.cpu().numpy()
            for i, game_id in enumerate(batch["game_id"]):
                rows.append({"game_id": game_id, "HG": float(batch["HG"][i]),
                             "AG": float(batch["AG"][i]), "lambda_home": float(lh[i]),
                             "lambda_away": float(la[i]), "expected_goal_diff": float(lh[i] - la[i])})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modules", nargs="+", default=list(MODULES), choices=MODULES)
    parser.add_argument("--epochs", type=int, default=BaselineConfig.epochs)
    parser.add_argument("--batch-size", type=int, default=BaselineConfig.batch_size)
    parser.add_argument("--seq-len", type=int, default=preparation.SEQ_LEN)
    args = parser.parse_args()
    config = UnimodalConfig(modules=tuple(args.modules), epochs=args.epochs,
                            batch_size=args.batch_size, seq_len=args.seq_len)
    if config.epochs < 1 or config.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    metadata = json.loads((MISC_DIR / "nn_module_metadata.json").read_text(encoding="utf-8"))["modules"]
    train, feature_cols = load_merged_split("TRAIN", config.modules, metadata)
    test, test_cols = load_merged_split("TEST", config.modules, metadata)
    if feature_cols != test_cols:
        raise ValueError("Train and test feature ordering differs")
    if train["game_id"].isin(test["game_id"]).any():
        raise ValueError("Train and test contain overlapping game_id values")
    full = pd.concat([train, test], ignore_index=True)
    dataset = JointSequenceDataset(full, feature_cols, config.seq_len)
    n_train = len(train)
    n_val = int(n_train * config.val_ratio)
    if n_val < 1 or n_val >= n_train:
        raise ValueError("Not enough shared training games for a validation split")
    indices = np.random.default_rng(config.seed).permutation(n_train)
    val_indices, fit_indices = indices[:n_val], indices[n_val:]
    print(f"Device: {device}; joint features: {len(feature_cols)}; "
          f"fit/val/test: {len(fit_indices)}/{len(val_indices)}/{len(test)}")
    model, best_epoch = fit_model(dataset, fit_indices, val_indices, config, device)
    val_metrics = compute_metrics(model, make_loader(dataset, val_indices, config), device, config.max_goals)
    test_loader = make_loader(dataset, np.arange(n_train, len(full)), config)
    test_metrics = compute_metrics(model, test_loader, device, config.max_goals)
    print(f"  Test | Loss {test_metrics['loss']:.4f} | Acc {test_metrics['accuracy']:.3f}")
    RESULT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    prediction_frame(model, make_loader(dataset, np.arange(n_train), config), device).to_csv(TRAIN_PRED_PATH, index=False)
    prediction_frame(model, test_loader, device).to_csv(PRED_PATH, index=False)
    torch.save({"state_dict": model.state_dict(), "config": asdict(config),
                "feature_cols": feature_cols, "series": preparation.SERIES,
                "context_dims": preparation.CONTEXT_DIMS,
                "n_current": len(feature_cols), "n_series": len(preparation.SERIES),
                "step_dim": len(feature_cols) + len(preparation.CONTEXT_DIMS),
                "pcsinit_components": model.pca_layer.out_features if model.pca_layer is not None else None,
                "best_epoch": best_epoch}, MODEL_PATH)
    SUMMARY_PATH.write_text(json.dumps({"config": asdict(config), "best_epoch": best_epoch,
                                        "rows": {"fit": len(fit_indices), "val": len(val_indices), "test": len(test)},
                                        "validation_metrics": val_metrics, "test_metrics": test_metrics}, indent=2),
                            encoding="utf-8")
    print(f"Saved model, predictions, and summary to {RESULT_DATA_DIR}")


if __name__ == "__main__":
    main()