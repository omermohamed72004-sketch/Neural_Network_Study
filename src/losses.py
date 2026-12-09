"""Phase 3 v2 Two-Stage Losses (Warmup Smooth-L1 + Heteroscedastic Beta-NLL) and
Clinical / Uncertainty Evaluation Metrics.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


def _prepare_target_weights(
    target_weights: Sequence[float] | torch.Tensor | None,
    n_targets: int,
    device: torch.device,
) -> torch.Tensor | None:
    """Normalize target weights so their mean equals 1.0."""
    if target_weights is None:
        return None
    w = (
        target_weights.detach().to(device=device, dtype=torch.float32)
        if isinstance(target_weights, torch.Tensor)
        else torch.tensor(list(target_weights), device=device, dtype=torch.float32)
    )
    if w.numel() != n_targets:
        raise ValueError(f"Expected {n_targets} target weights, got {w.numel()}.")
    w_mean = w.mean()
    if float(w_mean.item()) <= 0.0:
        raise ValueError("target_weights must have positive mean.")
    return (w / w_mean).view(1, n_targets)


def warmup_mae_loss(
    mu: torch.Tensor,
    log_var: torch.Tensor,
    target: torch.Tensor,
    smooth_l1_beta: float = 2.0,
    log_var_anchor: float = 2.0,
    log_var_weight: float = 0.01,
    target_weights: Sequence[float] | torch.Tensor | None = None,
) -> torch.Tensor:
    """Stage-1 warmup loss: target-weighted Smooth-L1 on mu + gentle log_var anchor.

    Allows `mu` to converge cleanly before heteroscedastic variance weighting activates.
    """
    mu_f = mu.float()
    lv_f = log_var.float()
    tgt_f = target.float()

    elem = F.smooth_l1_loss(mu_f, tgt_f, beta=float(smooth_l1_beta), reduction="none")
    w = _prepare_target_weights(target_weights, elem.shape[-1], elem.device)
    if w is not None:
        elem = elem * w

    anchor_pen = float(log_var_weight) * (lv_f - float(log_var_anchor)).pow(2).mean()
    return elem.mean() + anchor_pen


def beta_nll_loss(
    mu: torch.Tensor,
    log_var: torch.Tensor,
    target: torch.Tensor,
    beta: float = 0.5,
    target_weights: Sequence[float] | torch.Tensor | None = None,
) -> torch.Tensor:
    """Heteroscedastic beta-NLL loss (Seitzer et al., ICLR 2022) with optional target weights.

    Computes in float32 for numerical stability under mixed-precision training:
      var = exp(log_var)
      nll = 0.5 * (log_var + (target - mu)^2 / var)
      loss = mean(w * var.detach()^beta * nll)
    """
    mu_f = mu.float()
    log_var_f = log_var.float()
    target_f = target.float()

    var = torch.exp(log_var_f)
    nll = 0.5 * (log_var_f + ((target_f - mu_f) ** 2) / var)
    elem = nll * (var.detach() ** float(beta)) if beta > 0.0 else nll

    w = _prepare_target_weights(target_weights, elem.shape[-1], elem.device)
    if w is not None:
        elem = elem * w
    return elem.mean()


def compute_case_macro_map_mae(
    y_true_map: np.ndarray,
    mu_pred_map: np.ndarray,
    caseids: np.ndarray,
) -> float:
    """Compute case-macro-averaged MAP MAE across unique caseids."""
    err = np.abs(np.asarray(mu_pred_map, dtype=np.float64) - np.asarray(y_true_map, dtype=np.float64))
    cids = np.asarray(caseids)
    unique_cids = np.unique(cids)
    if unique_cids.size == 0:
        return float("nan")
    case_maes = [float(np.mean(err[cids == cid])) for cid in unique_cids]
    return float(np.mean(case_maes))


def _error_summary(err: np.ndarray) -> dict[str, float | int | None]:
    n = int(err.size)
    if n == 0:
        return {
            "n_windows": 0,
            "mae": None,
            "rmse": None,
            "bias": None,
            "error_sd": None,
        }
    return {
        "n_windows": n,
        "mae": round(float(np.mean(np.abs(err))), 4),
        "rmse": round(float(np.sqrt(np.mean(err ** 2))), 4),
        "bias": round(float(np.mean(err)), 4),
        "error_sd": round(float(np.std(err, ddof=1)) if n > 1 else 0.0, 4),
    }


def _case_macro_summary(
    err: np.ndarray,
    caseids: np.ndarray,
) -> dict[str, float | int | None]:
    if err.size == 0:
        return {
            "n_cases": 0,
            "mae": None,
            "rmse": None,
            "bias": None,
            "error_sd": None,
        }
    unique_cids = np.unique(caseids)
    maes, rmses, biases, sds = [], [], [], []
    for cid in unique_cids:
        e_c = err[caseids == cid]
        if e_c.size == 0:
            continue
        maes.append(float(np.mean(np.abs(e_c))))
        rmses.append(float(np.sqrt(np.mean(e_c ** 2))))
        biases.append(float(np.mean(e_c)))
        sds.append(float(np.std(e_c, ddof=1)) if e_c.size > 1 else 0.0)

    if not maes:
        return {
            "n_cases": 0,
            "mae": None,
            "rmse": None,
            "bias": None,
            "error_sd": None,
        }
    return {
        "n_cases": len(maes),
        "mae": round(float(np.mean(maes)), 4),
        "rmse": round(float(np.mean(rmses)), 4),
        "bias": round(float(np.mean(biases)), 4),
        "error_sd": round(float(np.mean(sds)), 4),
    }


def _subgroup_metrics(
    err: np.ndarray,
    caseids: np.ndarray,
    mask: np.ndarray,
) -> dict[str, Any]:
    e_sub = err[mask]
    c_sub = caseids[mask]
    return {
        "window_level": _error_summary(e_sub),
        "case_macro": _case_macro_summary(e_sub, c_sub),
    }


def compute_clinical_metrics(
    y_true: np.ndarray,
    mu_pred: np.ndarray,
    sigma_pred: np.ndarray,
    caseids: np.ndarray,
    vaso_active: np.ndarray,
    abs_map: np.ndarray,
    large_error_threshold_mmhg: float = 10.0,
    selective_coverage: float = 0.80,
    hypotensive_map_threshold_mmhg: float = 65.0,
) -> dict[str, Any]:
    """Compute overall, case-macro, stratified, and PPG-decoupling uncertainty metrics.

    Expects y_true, mu_pred, sigma_pred of shape (N, 3) for [delta_map, delta_sbp, delta_dbp].
    """
    yt = np.asarray(y_true, dtype=np.float64)
    mp = np.asarray(mu_pred, dtype=np.float64)
    sp = np.asarray(sigma_pred, dtype=np.float64)
    cids = np.asarray(caseids)
    vaso = np.asarray(vaso_active, dtype=bool)
    amap = np.asarray(abs_map, dtype=np.float64)

    if yt.ndim != 2 or yt.shape[1] != 3:
        raise ValueError(f"Expected y_true shape (N, 3), got {yt.shape}")

    err = mp - yt  # signed error: pred - true
    err_map = err[:, 0]
    err_sbp = err[:, 1]
    err_dbp = err[:, 2]
    sigma_map = sp[:, 0]
    abs_err_map = np.abs(err_map)

    overall_targets = {
        "map": {
            "window_level": _error_summary(err_map),
            "case_macro": _case_macro_summary(err_map, cids),
        },
        "sbp": {
            "window_level": _error_summary(err_sbp),
            "case_macro": _case_macro_summary(err_sbp, cids),
        },
        "dbp": {
            "window_level": _error_summary(err_dbp),
            "case_macro": _case_macro_summary(err_dbp, cids),
        },
    }

    stratified_map = {
        "vaso_active_true": _subgroup_metrics(err_map, cids, vaso),
        "vaso_active_false": _subgroup_metrics(err_map, cids, ~vaso),
        "hypotensive": _subgroup_metrics(err_map, cids, amap < float(hypotensive_map_threshold_mmhg)),
        "normotensive": _subgroup_metrics(err_map, cids, amap >= float(hypotensive_map_threshold_mmhg)),
    }

    # PPG-decoupling / uncertainty metrics on MAP
    n = int(err_map.size)
    large_err_flag = (abs_err_map > float(large_error_threshold_mmhg)).astype(np.int32)
    n_large_err = int(np.sum(large_err_flag))
    if n > 0 and 0 < n_large_err < n:
        auroc_large: float | None = round(float(roc_auc_score(large_err_flag, sigma_map)), 4)
    else:
        auroc_large = None

    if n > 2 and float(np.std(sigma_map)) > 1e-12 and float(np.std(abs_err_map)) > 1e-12:
        rho = float(spearmanr(sigma_map, abs_err_map).statistic)
        spearman_val: float | None = None if math.isnan(rho) else round(rho, 4)
    else:
        spearman_val = None

    # Selective prediction: MAE at 80% coverage (deferring top 20% highest-uncertainty windows)
    if n > 0:
        n_keep = max(1, min(n, int(round(float(selective_coverage) * n))))
        order = np.argsort(sigma_map, kind="mergesort")
        kept_mae = float(np.mean(abs_err_map[order[:n_keep]]))
        full_mae = float(np.mean(abs_err_map))
        deferred_mae = (
            float(np.mean(abs_err_map[order[n_keep:]])) if n_keep < n else None
        )
        rel_reduction = (
            round(100.0 * (full_mae - kept_mae) / full_mae, 3) if full_mae > 1e-12 else 0.0
        )
        selective = {
            "coverage": float(selective_coverage),
            "n_kept": n_keep,
            "n_deferred": n - n_keep,
            "mae_at_coverage": round(kept_mae, 4),
            "mae_deferred": None if deferred_mae is None else round(deferred_mae, 4),
            "mae_reduction_pct": rel_reduction,
        }
    else:
        selective = {
            "coverage": float(selective_coverage),
            "n_kept": 0,
            "n_deferred": 0,
            "mae_at_coverage": None,
            "mae_deferred": None,
            "mae_reduction_pct": None,
        }

    decoupling_map = {
        "large_error_threshold_mmhg": float(large_error_threshold_mmhg),
        "large_error_count": n_large_err,
        "large_error_rate_pct": round(100.0 * n_large_err / n, 3) if n > 0 else None,
        "auroc_large_error_gt10": auroc_large,
        "spearman_sigma_abs_err": spearman_val,
        "mean_sigma_map": round(float(np.mean(sigma_map)), 4) if n > 0 else None,
        "selective_80pct": selective,
    }

    return {
        "overall": overall_targets,
        "stratified_map": stratified_map,
        "decoupling_map": decoupling_map,
    }
