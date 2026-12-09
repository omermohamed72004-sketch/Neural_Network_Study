#!/usr/bin/env python3
"""Phase 3 v2 — Script 05: Calibration-Paired Siamese Nested 5-Fold Training & OOF Export.

Supports models:
  - zero_drift        (analytic baseline: pred=0, sigma=0, no GPU training)
  - tabular_drug_only (TabularContextMLP on paired [ctx_t, ctx_t - ctx_0])
  - vanilla_sensor    (Siamese ResNet1DFiLM on [ECG, PPG] + sensor & BP_0 ONLY; zero drug leakage)
  - film_vaso         (Siamese ResNet1DFiLM on [ECG, PPG] + sensor + BP_0 + drug features)
  - all               (runs all 4 models sequentially from a single RAM load)

Nested 5-fold CV protocol for outer test_fold = k:
  - val_fold = (k + 1) % 5  (strictly for early stopping & checkpoint selection)
  - train_folds = remaining 3 folds (ContextScaler fit strictly on train_idx only)
  - Hard assertion of zero subjectid overlap across train, val, and test
  - PerCaseBalancedSampler caps training windows per case per epoch (default 64)
  - Two-stage loss: Smooth-L1 + log_var anchor during warmup epochs, then beta-NLL
  - Selects best checkpoint by case-macro val_map_mae strictly after warmup epochs
  - Best checkpoint evaluated ONCE on untouched test_fold = k
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset import (
    ContextScaler,
    PerCaseBalancedSampler,
    VitalWindowDataset,
    load_processed_dataset_to_ram,
)
from src.losses import (
    beta_nll_loss,
    compute_case_macro_map_mae,
    compute_clinical_metrics,
    warmup_mae_loss,
)
from src.models import build_model, count_trainable_parameters
from src.vitaldb_utils import load_config

ALL_MODELS: tuple[str, ...] = (
    "zero_drift",
    "tabular_drug_only",
    "vanilla_sensor",
    "film_vaso",
)


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device_and_amp(use_amp: bool = True) -> tuple[torch.device, torch.dtype, bool, bool]:
    """Return (device, amp_dtype, amp_enabled, use_grad_scaler).

    Uses bfloat16 on Ampere/A100+ GPUs, float16 + GradScaler on older CUDA GPUs,
    and float32 on CPU.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        if not use_amp:
            return device, torch.float32, False, False
        if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
            return device, torch.bfloat16, True, False
        return device, torch.float16, True, True
    return torch.device("cpu"), torch.float32, False, False


def get_nested_fold_indices(
    folds: np.ndarray,
    subjectids: np.ndarray,
    test_fold: int,
    n_splits: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, list[int]]:
    """Split indices into train/val/test using strict nested subject-disjoint folds."""
    val_fold = (int(test_fold) + 1) % int(n_splits)
    train_folds = [f for f in range(n_splits) if f not in (int(test_fold), val_fold)]

    test_mask = folds == int(test_fold)
    val_mask = folds == val_fold
    train_mask = np.isin(folds, train_folds)

    train_idx = np.flatnonzero(train_mask)
    val_idx = np.flatnonzero(val_mask)
    test_idx = np.flatnonzero(test_mask)

    if train_idx.size == 0 or val_idx.size == 0 or test_idx.size == 0:
        raise ValueError(
            f"Empty split for test_fold={test_fold}: "
            f"train={train_idx.size}, val={val_idx.size}, test={test_idx.size}."
        )

    # Hard assertion: zero subjectid leakage across train, val, and test
    s_train = set(subjectids[train_idx].tolist())
    s_val = set(subjectids[val_idx].tolist())
    s_test = set(subjectids[test_idx].tolist())

    if s_train & s_val:
        raise AssertionError(f"Subject leakage between train and val: {sorted(s_train & s_val)[:5]}")
    if s_train & s_test:
        raise AssertionError(f"Subject leakage between train and test: {sorted(s_train & s_test)[:5]}")
    if s_val & s_test:
        raise AssertionError(f"Subject leakage between val and test: {sorted(s_val & s_test)[:5]}")

    return train_idx, val_idx, test_idx, val_fold, train_folds


def get_selected_features_for_model(
    model_name: str,
    config: Mapping[str, Any],
) -> list[str]:
    """Return exact feature columns allowed for `model_name`, enforcing zero drug leakage in vanilla_sensor."""
    feat_cfg = config["features"]
    sensor_feats = [str(f) for f in feat_cfg["sensor_features"]]
    drug_feats = [str(f) for f in feat_cfg["drug_features"]]

    if model_name == "vanilla_sensor":
        overlap = set(sensor_feats) & set(drug_feats)
        if overlap:
            raise AssertionError(f"Drug feature leakage detected in sensor_features: {overlap}")
        return sensor_feats

    if model_name in {"film_vaso", "tabular_drug_only"}:
        return sensor_feats + drug_feats

    if model_name == "zero_drift":
        return []

    raise ValueError(f"Unsupported model_name: {model_name}")


def _forward_model(
    model: torch.nn.Module,
    model_name: str,
    wf_t: torch.Tensor,
    wf_0: torch.Tensor,
    ctx_t: torch.Tensor,
    ctx_0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if model_name == "tabular_drug_only":
        return model(ctx_t, ctx_0)
    return model(wf_t, wf_0, ctx_t, ctx_0)


def _compute_stage_loss(
    mu: torch.Tensor,
    log_var: torch.Tensor,
    target: torch.Tensor,
    is_warmup: bool,
    beta_nll: float,
    target_weights: Sequence[float] | None,
    smooth_l1_beta: float,
    log_var_anchor: float,
    log_var_weight: float,
) -> torch.Tensor:
    if is_warmup:
        return warmup_mae_loss(
            mu,
            log_var,
            target,
            smooth_l1_beta=smooth_l1_beta,
            log_var_anchor=log_var_anchor,
            log_var_weight=log_var_weight,
            target_weights=target_weights,
        )
    return beta_nll_loss(mu, log_var, target, beta=beta_nll, target_weights=target_weights)


@torch.no_grad()
def predict_loader(
    model: torch.nn.Module,
    model_name: str,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype,
    amp_enabled: bool,
    is_warmup: bool,
    beta_nll: float,
    target_weights: Sequence[float] | None,
    smooth_l1_beta: float = 2.0,
    log_var_anchor: float = 2.0,
    log_var_weight: float = 0.01,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate model on a DataLoader and return (mean_loss, mu, sigma, targets)."""
    model.eval()
    total_loss = 0.0
    total_n = 0
    mus, sigmas, tgts = [], [], []

    for wf_t, wf_0, ctx_t, ctx_0, tgt in loader:
        ctx_t = ctx_t.to(device, non_blocking=True)
        ctx_0 = ctx_0.to(device, non_blocking=True)
        tgt = tgt.to(device, non_blocking=True)
        if model_name != "tabular_drug_only":
            wf_t = wf_t.to(device, non_blocking=True)
            wf_0 = wf_0.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            mu, log_var = _forward_model(model, model_name, wf_t, wf_0, ctx_t, ctx_0)
            loss = _compute_stage_loss(
                mu=mu,
                log_var=log_var,
                target=tgt,
                is_warmup=is_warmup,
                beta_nll=beta_nll,
                target_weights=target_weights,
                smooth_l1_beta=smooth_l1_beta,
                log_var_anchor=log_var_anchor,
                log_var_weight=log_var_weight,
            )

        bs = int(tgt.shape[0])
        total_loss += float(loss.item()) * bs
        total_n += bs

        mus.append(mu.float().cpu().numpy())
        sigmas.append(torch.exp(0.5 * log_var.float()).cpu().numpy())
        tgts.append(tgt.float().cpu().numpy())

    mean_loss = total_loss / max(1, total_n)
    return (
        mean_loss,
        np.concatenate(mus, axis=0),
        np.concatenate(sigmas, axis=0),
        np.concatenate(tgts, axis=0),
    )


def save_oof_parquet(
    oof_path: Path,
    ram_data: Mapping[str, Any],
    test_idx: np.ndarray,
    mu_pred: np.ndarray,
    sigma_pred: np.ndarray,
) -> None:
    """Write out-of-fold predictions with exact required Phase 3 schema."""
    oof_path.parent.mkdir(parents=True, exist_ok=True)
    y_true = ram_data["targets"][test_idx]
    df = pd.DataFrame(
        {
            "caseid": ram_data["caseid"][test_idx].astype(np.int32),
            "subjectid": ram_data["subjectid"][test_idx].astype(np.int64),
            "fold": ram_data["fold"][test_idx].astype(np.int8),
            "t_start_sec": ram_data["t_start_sec"][test_idx].astype(np.int32),
            "vaso_active": ram_data["vaso_active"][test_idx].astype(bool),
            "abs_map": ram_data["abs_map"][test_idx].astype(np.float32),
            "true_dmap": y_true[:, 0].astype(np.float32),
            "pred_dmap": mu_pred[:, 0].astype(np.float32),
            "sigma_dmap": sigma_pred[:, 0].astype(np.float32),
            "true_dsbp": y_true[:, 1].astype(np.float32),
            "pred_dsbp": mu_pred[:, 1].astype(np.float32),
            "sigma_dsbp": sigma_pred[:, 1].astype(np.float32),
            "true_ddbp": y_true[:, 2].astype(np.float32),
            "pred_ddbp": mu_pred[:, 2].astype(np.float32),
            "sigma_ddbp": sigma_pred[:, 2].astype(np.float32),
        }
    )
    df.to_parquet(oof_path, index=False)


def train_and_evaluate_fold(
    model_name: str,
    test_fold: int,
    ram_data: Mapping[str, Any],
    config: Mapping[str, Any],
    artifacts_dir: Path,
    epochs_override: int | None = None,
    batch_size_override: int | None = None,
    warmup_epochs_override: int | None = None,
    fusion_mode_override: str | None = None,
) -> dict[str, Any]:
    """Run one outer fold of strict nested 5-fold CV for a given model."""
    train_cfg = config["training"]
    feat_cfg = config["features"]
    eval_cfg = config["evaluation"]
    aug_cfg = config["augmentation"]

    checkpoints_dir = artifacts_dir / "checkpoints"
    oof_dir = artifacts_dir / "oof"
    logs_dir = artifacts_dir / "train_logs"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    oof_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    train_idx, val_idx, test_idx, val_fold, train_folds = get_nested_fold_indices(
        folds=ram_data["fold"],
        subjectids=ram_data["subjectid"],
        test_fold=test_fold,
        n_splits=5,
    )

    oof_path = oof_dir / f"{model_name}_fold{test_fold}.parquet"
    log_path = logs_dir / f"{model_name}_fold{test_fold}.json"

    # Analytic zero-drift baseline: pred = 0, sigma = 0 (no GPU training needed)
    if model_name == "zero_drift":
        n_test = int(test_idx.size)
        mu_test = np.zeros((n_test, 3), dtype=np.float32)
        sigma_test = np.zeros((n_test, 3), dtype=np.float32)
        y_test = ram_data["targets"][test_idx]
        test_metrics = compute_clinical_metrics(
            y_true=y_test,
            mu_pred=mu_test,
            sigma_pred=sigma_test,
            caseids=ram_data["caseid"][test_idx],
            vaso_active=ram_data["vaso_active"][test_idx],
            abs_map=ram_data["abs_map"][test_idx],
            large_error_threshold_mmhg=float(eval_cfg["large_error_threshold_mmhg"]),
            selective_coverage=float(eval_cfg["selective_coverage"]),
            hypotensive_map_threshold_mmhg=float(eval_cfg["hypotensive_map_threshold_mmhg"]),
        )
        save_oof_parquet(oof_path, ram_data, test_idx, mu_test, sigma_test)
        payload = {
            "model_name": model_name,
            "test_fold": int(test_fold),
            "val_fold": int(val_fold),
            "train_folds": train_folds,
            "trainable_params": 0,
            "best_epoch": 0,
            "best_val_case_map_mae": None,
            "best_val_map_mae": None,
            "n_train_windows": int(train_idx.size),
            "n_val_windows": int(val_idx.size),
            "n_test_windows": n_test,
            "test_metrics": test_metrics,
            "history": [],
        }
        with log_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        map_mae = test_metrics["overall"]["map"]["window_level"]["mae"]
        macro_mae = test_metrics["overall"]["map"]["case_macro"]["mae"]
        print(
            f"[{model_name} | fold {test_fold}] Test MAP MAE={map_mae:.3f} mmHg "
            f"(case-macro={macro_mae:.3f}) -> {oof_path.name}"
        )
        return payload

    # PyTorch model training
    seed = int(train_cfg["seed"]) + int(test_fold)
    set_reproducible_seed(seed)

    device, amp_dtype, amp_enabled, use_grad_scaler = select_device_and_amp(
        use_amp=bool(train_cfg.get("use_amp", True))
    )

    selected_features = get_selected_features_for_model(model_name, config)
    scaler = ContextScaler(
        all_feature_names=ram_data["feature_names"],
        selected_features=selected_features,
        log1p_features=feat_cfg.get("log1p_features"),
        clip_min=float(feat_cfg.get("scale_clip_min", -10.0)),
        clip_max=float(feat_cfg.get("scale_clip_max", 10.0)),
    )
    # Fit strictly on train_idx ONLY, then transform both window features and cal_features
    scaler.fit(ram_data["features"], train_indices=train_idx)
    scaled_context = scaler.transform(ram_data["features"])
    scaled_cal_context = scaler.transform(ram_data["cal_features"])

    wf_ref = None if model_name == "tabular_drug_only" else ram_data["waveforms"]
    cal_wf_ref = None if model_name == "tabular_drug_only" else ram_data["cal_waveforms"]
    crop_samples = int(aug_cfg.get("crop_samples", 1000))

    train_ds = VitalWindowDataset(
        waveforms=wf_ref,
        cal_waveforms=cal_wf_ref,
        context_features=scaled_context,
        cal_context_features=scaled_cal_context,
        targets=ram_data["targets"],
        case_local_idx=ram_data["case_local_idx"],
        indices=train_idx,
        augment=True,
        crop_samples=crop_samples,
        ecg_flip_prob=float(aug_cfg.get("ecg_flip_prob", 0.5)),
        noise_std=float(aug_cfg.get("noise_std", 0.02)),
        scale_min=float(aug_cfg.get("scale_min", 0.9)),
        scale_max=float(aug_cfg.get("scale_max", 1.1)),
    )
    val_ds = VitalWindowDataset(
        waveforms=wf_ref,
        cal_waveforms=cal_wf_ref,
        context_features=scaled_context,
        cal_context_features=scaled_cal_context,
        targets=ram_data["targets"],
        case_local_idx=ram_data["case_local_idx"],
        indices=val_idx,
        augment=False,
        crop_samples=crop_samples,
    )
    test_ds = VitalWindowDataset(
        waveforms=wf_ref,
        cal_waveforms=cal_wf_ref,
        context_features=scaled_context,
        cal_context_features=scaled_cal_context,
        targets=ram_data["targets"],
        case_local_idx=ram_data["case_local_idx"],
        indices=test_idx,
        augment=False,
        crop_samples=crop_samples,
    )

    batch_size = int(batch_size_override or train_cfg["batch_size"])
    eval_batch_size = int(batch_size_override or train_cfg.get("eval_batch_size", 512))
    num_workers = int(train_cfg.get("num_workers", 2)) if device.type == "cuda" else 0
    pin_memory = bool(train_cfg.get("pin_memory", True)) and device.type == "cuda"
    max_per_case = int(train_cfg.get("max_windows_per_case_per_epoch", 64))

    train_sampler = PerCaseBalancedSampler(
        caseids=ram_data["caseid"][train_idx],
        max_windows_per_case=max_per_case,
        seed=seed,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    model = build_model(
        model_name=model_name,
        cond_dim=len(selected_features),
        model_config=config["model"],
        fusion_mode_override=fusion_mode_override,
        verbose=True,
    ).to(device)
    n_params = count_trainable_parameters(model)

    epochs = int(epochs_override or train_cfg["epochs"])
    warmup_epochs = int(
        warmup_epochs_override
        if warmup_epochs_override is not None
        else train_cfg.get("warmup_mae_epochs", 5)
    )
    patience = int(train_cfg["early_stopping_patience"])
    lr = float(train_cfg["lr"])
    weight_decay = float(train_cfg["weight_decay"])
    grad_clip_norm = float(train_cfg["grad_clip_norm"])
    beta_nll = float(train_cfg["beta_nll"])
    target_weights = train_cfg.get("target_weights", [2.0, 1.0, 1.0])
    smooth_l1_beta = float(train_cfg.get("warmup_smooth_l1_beta", 2.0))
    log_var_anchor = float(train_cfg.get("warmup_log_var_anchor", 2.0))
    log_var_weight = float(train_cfg.get("warmup_log_var_weight", 0.01))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    grad_scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    ckpt_path = checkpoints_dir / f"{model_name}_fold{test_fold}.pt"
    val_caseids = ram_data["caseid"][val_idx]

    # Checkpoint selection strictly after warmup unless total epochs <= warmup_epochs
    post_warmup_only = epochs > warmup_epochs
    best_val_case_map_mae = float("inf")
    best_val_map_mae = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    history: list[dict[str, Any]] = []

    print(
        f"\nTraining [{model_name} | fold {test_fold}] on {device} (amp={amp_dtype}) | "
        f"train_epoch_samples={len(train_sampler):,} (from {train_idx.size:,}), "
        f"val={val_idx.size:,}, test={test_idx.size:,} | warmup={warmup_epochs}ep"
    )

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        is_warmup = epoch <= warmup_epochs
        train_sampler.set_epoch(epoch)
        model.train()
        running_loss = 0.0
        running_n = 0

        for wf_t, wf_0, ctx_t, ctx_0, tgt in train_loader:
            ctx_t = ctx_t.to(device, non_blocking=True)
            ctx_0 = ctx_0.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)
            if model_name != "tabular_drug_only":
                wf_t = wf_t.to(device, non_blocking=True)
                wf_0 = wf_0.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                mu, log_var = _forward_model(model, model_name, wf_t, wf_0, ctx_t, ctx_0)
                loss = _compute_stage_loss(
                    mu=mu,
                    log_var=log_var,
                    target=tgt,
                    is_warmup=is_warmup,
                    beta_nll=beta_nll,
                    target_weights=target_weights,
                    smooth_l1_beta=smooth_l1_beta,
                    log_var_anchor=log_var_anchor,
                    log_var_weight=log_var_weight,
                )

            if use_grad_scaler:
                grad_scaler.scale(loss).backward()
                grad_scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                grad_scaler.step(optimizer)
                grad_scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                optimizer.step()

            bs = int(tgt.shape[0])
            running_loss += float(loss.item()) * bs
            running_n += bs

        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()

        train_loss = running_loss / max(1, running_n)
        val_loss, val_mu, _, val_tgt = predict_loader(
            model=model,
            model_name=model_name,
            loader=val_loader,
            device=device,
            amp_dtype=amp_dtype,
            amp_enabled=amp_enabled,
            is_warmup=is_warmup,
            beta_nll=beta_nll,
            target_weights=target_weights,
            smooth_l1_beta=smooth_l1_beta,
            log_var_anchor=log_var_anchor,
            log_var_weight=log_var_weight,
        )
        val_map_mae = float(np.mean(np.abs(val_mu[:, 0] - val_tgt[:, 0])))
        val_case_map_mae = compute_case_macro_map_mae(val_tgt[:, 0], val_mu[:, 0], val_caseids)
        elapsed = time.perf_counter() - t0
        stage_tag = "warmup" if is_warmup else "beta-nll"

        history.append(
            {
                "epoch": epoch,
                "stage": stage_tag,
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_map_mae": round(val_map_mae, 4),
                "val_case_map_mae": round(val_case_map_mae, 4),
                "lr": current_lr,
                "epoch_sec": round(elapsed, 2),
            }
        )
        print(
            f"  Epoch {epoch:02d}/{epochs:02d} [{stage_tag:<8}] | train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | val_case_MAE={val_case_map_mae:.3f} "
            f"(win_MAE={val_map_mae:.3f}) | lr={current_lr:.2e} | {elapsed:.1f}s"
        )

        # Evaluate checkpoint selection & early stopping strictly post-warmup (unless epochs <= warmup)
        eligible_for_ckpt = (not post_warmup_only) or (not is_warmup)
        if eligible_for_ckpt:
            if val_case_map_mae < best_val_case_map_mae:
                best_val_case_map_mae = val_case_map_mae
                best_val_map_mae = val_map_mae
                best_epoch = epoch
                epochs_no_improve = 0
                torch.save(
                    {
                        "model_name": model_name,
                        "fusion_mode": fusion_mode_override
                        or config["model"]["resnet"].get("fusion_mode", "film"),
                        "model_state_dict": model.state_dict(),
                        "selected_features": selected_features,
                        "scaler_state": scaler.to_dict(),
                        "config": dict(config),
                        "test_fold": int(test_fold),
                        "val_fold": int(val_fold),
                        "train_folds": train_folds,
                        "best_epoch": best_epoch,
                        "best_val_case_map_mae": best_val_case_map_mae,
                        "best_val_map_mae": best_val_map_mae,
                        "trainable_params": n_params,
                    },
                    ckpt_path,
                )
            else:
                epochs_no_improve += 1
                if not is_warmup and epochs_no_improve >= patience:
                    print(
                        f"  Early stopping at epoch {epoch} "
                        f"(best epoch {best_epoch}, val_case_MAP_MAE={best_val_case_map_mae:.3f} mmHg)"
                    )
                    break

    # Evaluate best checkpoint ONCE on untouched test_fold = k
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])

    test_loss, mu_test, sigma_test, y_test = predict_loader(
        model=model,
        model_name=model_name,
        loader=test_loader,
        device=device,
        amp_dtype=amp_dtype,
        amp_enabled=amp_enabled,
        is_warmup=False,
        beta_nll=beta_nll,
        target_weights=target_weights,
    )
    test_metrics = compute_clinical_metrics(
        y_true=y_test,
        mu_pred=mu_test,
        sigma_pred=sigma_test,
        caseids=ram_data["caseid"][test_idx],
        vaso_active=ram_data["vaso_active"][test_idx],
        abs_map=ram_data["abs_map"][test_idx],
        large_error_threshold_mmhg=float(eval_cfg["large_error_threshold_mmhg"]),
        selective_coverage=float(eval_cfg["selective_coverage"]),
        hypotensive_map_threshold_mmhg=float(eval_cfg["hypotensive_map_threshold_mmhg"]),
    )
    save_oof_parquet(oof_path, ram_data, test_idx, mu_test, sigma_test)

    payload = {
        "model_name": model_name,
        "fusion_mode": best_ckpt["fusion_mode"],
        "test_fold": int(test_fold),
        "val_fold": int(val_fold),
        "train_folds": train_folds,
        "selected_features": selected_features,
        "trainable_params": n_params,
        "device": str(device),
        "amp_dtype": str(amp_dtype),
        "warmup_mae_epochs": warmup_epochs,
        "target_weights": list(target_weights) if target_weights is not None else None,
        "best_epoch": best_epoch,
        "best_val_case_map_mae": round(best_val_case_map_mae, 4),
        "best_val_map_mae": round(best_val_map_mae, 4),
        "test_loss": round(test_loss, 5),
        "n_train_windows": int(train_idx.size),
        "n_train_epoch_samples": int(len(train_sampler)),
        "n_val_windows": int(val_idx.size),
        "n_test_windows": int(test_idx.size),
        "checkpoint_path": str(ckpt_path.as_posix()),
        "oof_path": str(oof_path.as_posix()),
        "test_metrics": test_metrics,
        "history": history,
    }
    with log_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    t_mae = test_metrics["overall"]["map"]["window_level"]["mae"]
    t_macro = test_metrics["overall"]["map"]["case_macro"]["mae"]
    auroc = test_metrics["decoupling_map"]["auroc_large_error_gt10"]
    print(
        f"[{model_name} | fold {test_fold}] TEST MAP MAE={t_mae:.3f} mmHg "
        f"(case-macro={t_macro:.3f}) | AUROC(|err|>10)={auroc} | saved -> {oof_path.name}"
    )
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 3 v2 calibration-paired nested 5-fold training and OOF export."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(REPO_ROOT / "configs" / "phase3.yaml"),
        help="Path to phase3.yaml configuration file.",
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["zero_drift", "tabular_drug_only", "vanilla_sensor", "film_vaso", "all"],
        help="Model architecture to train/evaluate, or 'all'.",
    )
    parser.add_argument(
        "--folds",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3, 4],
        help="Outer test fold indices to run (e.g., --folds 0 or --folds 0 1 2 3 4).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional override for number of training epochs.",
    )
    parser.add_argument(
        "--warmup-epochs",
        type=int,
        default=None,
        help="Optional override for warmup_mae_epochs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Optional override for training/eval batch size.",
    )
    parser.add_argument(
        "--fusion-mode",
        type=str,
        default=None,
        choices=["film", "concat"],
        help="Optional override for ResNet1DFiLM fusion mode (film vs late-fusion concat).",
    )
    parser.add_argument(
        "--processed-dir",
        type=str,
        default=None,
        help="Optional override for processed dataset directory.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=str,
        default=None,
        help="Optional override for output artifacts directory.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_config(args.config)

    processed_dir = (
        Path(args.processed_dir)
        if args.processed_dir is not None
        else REPO_ROOT / config["paths"]["processed_dir"]
    )
    artifacts_dir = (
        Path(args.artifacts_dir)
        if args.artifacts_dir is not None
        else REPO_ROOT / config["paths"]["artifacts_dir"]
    )

    n_cal = int(config["features"].get("n_cal_windows", 3))
    cache_filename = str(config["paths"].get("ram_cache_filename", "ram_cache_v2.npz"))

    print(f"Loading Phase 3 v2 calibration-paired dataset from {processed_dir} into RAM ...")
    t0 = time.perf_counter()
    ram_data = load_processed_dataset_to_ram(
        processed_dir,
        n_cal=n_cal,
        cache_filename=cache_filename,
        use_cache=True,
    )
    wf_gb = (ram_data["waveforms"].nbytes + ram_data["cal_waveforms"].nbytes) / (1024 ** 3)
    print(
        f"Loaded {ram_data['waveforms'].shape[0]:,} post-cal windows "
        f"({ram_data['cal_waveforms'].shape[0]} cases, {len(np.unique(ram_data['subjectid']))} subjects) "
        f"in {time.perf_counter() - t0:.1f}s | waveforms RAM={wf_gb:.2f} GB ({ram_data['waveforms'].dtype})"
    )

    models_to_run = list(ALL_MODELS) if args.model == "all" else [args.model]
    for model_name in models_to_run:
        for test_fold in args.folds:
            if test_fold not in {0, 1, 2, 3, 4}:
                raise ValueError(f"Invalid fold index {test_fold}; expected 0..4.")
            train_and_evaluate_fold(
                model_name=model_name,
                test_fold=test_fold,
                ram_data=ram_data,
                config=config,
                artifacts_dir=artifacts_dir,
                epochs_override=args.epochs,
                batch_size_override=args.batch_size,
                warmup_epochs_override=args.warmup_epochs,
                fusion_mode_override=args.fusion_mode,
            )


if __name__ == "__main__":
    main()
