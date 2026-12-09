"""Offline CPU unit tests for Phase 3 v2: calibration-paired single-file RAM cache,
strict cal_waveforms causality, ContextScaler, PerCaseBalancedSampler, Siamese GroupNorm
FiLM-ResNet forward/backward passes, two-stage warmup -> beta-NLL training, and OOF export.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset import (
    CAL_BP_FEATURE_NAMES,
    ContextScaler,
    PerCaseBalancedSampler,
    VitalWindowDataset,
    load_processed_dataset_to_ram,
)
from src.features import TARGET_NAMES, build_feature_names
from src.losses import (
    beta_nll_loss,
    compute_case_macro_map_mae,
    compute_clinical_metrics,
    warmup_mae_loss,
)
from src.models import ResNet1DFiLM, build_model, count_trainable_parameters
from src.vitaldb_utils import load_config


def _load_train_module():
    spec = importlib.util.spec_from_file_location("train_mod", REPO_ROOT / "scripts" / "05_train.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. ContextScaler: train-only fit, zero-variance std=1.0, log1p, clipping, round-trip
# ---------------------------------------------------------------------------


def test_context_scaler_train_only_fit_log1p_clipping_and_roundtrip() -> None:
    """ContextScaler fits strictly on train indices, protects zero-variance columns, and round-trips."""
    fnames = build_feature_names() + list(CAL_BP_FEATURE_NAMES)
    n_rows = 200
    rng = np.random.default_rng(7)

    X = np.zeros((n_rows, len(fnames)), dtype=np.float32)
    nepi_idx = fnames.index("nepi_rate_10s")
    amp_idx = fnames.index("ppg_amp")
    ratio_idx = fnames.index("ppg_amp_ratio")
    time_idx = fnames.index("time_since_cal_sec")
    vaso_idx = fnames.index("vaso_active")
    cal_map_idx = fnames.index("cal_map_0")

    X[:150, nepi_idx] = np.where(rng.random(150) < 0.7, 0.0, rng.exponential(0.15, size=150))
    X[:150, amp_idx] = rng.uniform(5.0, 25.0, size=150)
    X[:150, ratio_idx] = rng.uniform(0.5, 1.5, size=150)
    X[:150, time_idx] = np.arange(150, dtype=np.float32) * 10.0
    X[:150, vaso_idx] = (X[:150, nepi_idx] > 0.0).astype(np.float32)
    X[:150, cal_map_idx] = rng.uniform(65.0, 105.0, size=150)

    # Val/test indices [150..199]: extreme outliers + non-zero value on zero-variance train column
    vaso_rate_idx = fnames.index("vaso_rate_10s")
    X[150:, nepi_idx] = 1e6
    X[150:, amp_idx] = 1e5
    X[150:, ratio_idx] = 10.0
    X[150:, time_idx] = 1e6
    X[150:, cal_map_idx] = 90.0
    X[150:, vaso_rate_idx] = 0.05  # training slice is all 0.0 -> std falls back to 1.0

    train_idx = np.arange(150)
    config = load_config(REPO_ROOT / "configs" / "phase3.yaml")
    selected = config["features"]["sensor_features"] + config["features"]["drug_features"]

    scaler = ContextScaler(
        all_feature_names=fnames,
        selected_features=selected,
        log1p_features=config["features"]["log1p_features"],
        clip_min=-10.0,
        clip_max=10.0,
    ).fit(X, train_indices=train_idx)

    scaler_clean_only = ContextScaler(
        all_feature_names=fnames,
        selected_features=selected,
        log1p_features=config["features"]["log1p_features"],
        clip_min=-10.0,
        clip_max=10.0,
    ).fit(X[:150])
    assert np.allclose(scaler.mean, scaler_clean_only.mean, atol=1e-6)
    assert np.allclose(scaler.std, scaler_clean_only.std, atol=1e-6)

    scaled_all = scaler.transform(X)
    assert scaled_all.dtype == np.float32
    assert np.all(np.isfinite(scaled_all))
    assert float(np.min(scaled_all)) >= -10.0
    assert float(np.max(scaled_all)) <= 10.0
    assert float(np.max(scaled_all[150:])) == pytest.approx(10.0)

    vaso_col_pos = selected.index("vaso_rate_10s")
    assert scaler.std[vaso_col_pos] == pytest.approx(1.0)
    assert scaled_all[150, vaso_col_pos] == pytest.approx(np.log1p(0.05), abs=1e-5)

    restored = ContextScaler.from_dict(scaler.to_dict())
    assert np.array_equal(scaled_all, restored.transform(X))


# ---------------------------------------------------------------------------
# 2. FiLM identity init, GroupNorm, vanilla_sensor drug exclusion & dataset pairing
# ---------------------------------------------------------------------------


def test_siamese_film_identity_groupnorm_vanilla_exclusion_and_paired_dataset() -> None:
    """GroupNorm replaces BatchNorm, FiLM starts at exact identity, vanilla_sensor excludes drugs,
    and VitalWindowDataset yields synchronous 8s crops with consistent ECG-only polarity flip.
    """
    config = load_config(REPO_ROOT / "configs" / "phase3.yaml")
    train_mod = _load_train_module()

    sensor_cols = train_mod.get_selected_features_for_model("vanilla_sensor", config)
    film_cols = train_mod.get_selected_features_for_model("film_vaso", config)
    drug_cols = set(config["features"]["drug_features"])

    assert sensor_cols == [
        "ppg_amp",
        "ppg_amp_ratio",
        "time_since_cal_sec",
        "cal_map_0",
        "cal_sbp_0",
        "cal_dbp_0",
    ]
    assert set(sensor_cols).isdisjoint(drug_cols)
    assert len(film_cols) == 27

    model_vaso = build_model("film_vaso", cond_dim=len(film_cols), model_config=config["model"], verbose=False)
    assert isinstance(model_vaso, ResNet1DFiLM)

    # Verify GroupNorm is used everywhere and NO BatchNorm1d remains
    bn_layers = [m for m in model_vaso.modules() if isinstance(m, nn.BatchNorm1d)]
    gn_layers = [m for m in model_vaso.modules() if isinstance(m, nn.GroupNorm)]
    assert len(bn_layers) == 0, "Expected GroupNorm(8, C) instead of BatchNorm1d."
    assert len(gn_layers) >= 9  # 1 stem + 4*2 convs + 3 shortcuts = 12 GroupNorm layers

    torch.manual_seed(0)
    ctx_a = torch.randn(4, len(film_cols))
    film_params = model_vaso.get_film_params(ctx_a)
    assert len(film_params) == 4
    for (gamma, beta), expected_ch in zip(film_params, [32, 64, 96, 128]):
        assert gamma.shape == (4, expected_ch, 1)
        assert beta.shape == (4, expected_ch, 1)
        assert torch.allclose(gamma, torch.ones_like(gamma), atol=0.0)
        assert torch.allclose(beta, torch.zeros_like(beta), atol=0.0)

    # Verify VitalWindowDataset train (random 8s crop + consistent ECG flip) vs eval (center crop + 3 cal)
    wf_arr = np.ones((4, 2, 1250), dtype=np.float16)
    cal_wf_arr = np.ones((2, 3, 2, 1250), dtype=np.float16)
    # Mark center slice [125:1125] with value 2.0 to verify exact eval center-cropping
    wf_arr[:, :, 125:1125] = 2.0
    cal_wf_arr[:, :, :, 125:1125] = 2.0
    ctx_arr = np.zeros((4, 6), dtype=np.float32)
    cal_ctx_arr = np.zeros((2, 6), dtype=np.float32)
    tgt_arr = np.zeros((4, 3), dtype=np.float32)
    case_local = np.array([0, 0, 1, 1], dtype=np.int32)

    ds_train = VitalWindowDataset(
        waveforms=wf_arr,
        cal_waveforms=cal_wf_arr,
        context_features=ctx_arr,
        cal_context_features=cal_ctx_arr,
        targets=tgt_arr,
        case_local_idx=case_local,
        indices=np.arange(4),
        augment=True,
        crop_samples=1000,
        ecg_flip_prob=1.0,
        noise_std=0.0,
        scale_min=1.0,
        scale_max=1.0,
    )
    wf_t, wf_0, ctx_t, ctx_0, tgt = ds_train[0]
    assert wf_t.shape == (2, 1000)
    assert wf_0.shape == (2, 1000)
    assert ctx_t.shape == (6,) and ctx_0.shape == (6,) and tgt.shape == (3,)
    # Both wf_t[0] and wf_0[0] flipped negative; PPG channel 1 stays positive!
    assert float(wf_t[0].max().item()) < 0.0
    assert float(wf_0[0].max().item()) < 0.0
    assert float(wf_t[1].min().item()) > 0.0
    assert float(wf_0[1].min().item()) > 0.0

    ds_eval = VitalWindowDataset(
        waveforms=wf_arr,
        cal_waveforms=cal_wf_arr,
        context_features=ctx_arr,
        cal_context_features=cal_ctx_arr,
        targets=tgt_arr,
        case_local_idx=case_local,
        indices=np.arange(4),
        augment=False,
        crop_samples=1000,
    )
    wf_t_ev, wf_0_ev, _, _, _ = ds_eval[0]
    assert wf_t_ev.shape == (2, 1000)
    assert wf_0_ev.shape == (3, 2, 1000)
    assert torch.allclose(wf_t_ev, torch.full((2, 1000), 2.0))
    assert torch.allclose(wf_0_ev, torch.full((3, 2, 1000), 2.0))


# ---------------------------------------------------------------------------
# 3. Siamese paired forward/backward (3D train & 4D eval) + two-stage losses
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model_name,cond_dim,fusion_override",
    [
        ("tabular_drug_only", 27, None),
        ("vanilla_sensor", 6, "film"),
        ("film_vaso", 27, "film"),
        ("film_vaso", 27, "concat"),
    ],
)
def test_siamese_models_train_eval_forward_backward_and_two_stage_losses(
    model_name: str,
    cond_dim: int,
    fusion_override: str | None,
) -> None:
    """All v2 models run train (3D fused) and eval (4D 3-cal) passes cleanly under warmup & beta-NLL."""
    config = load_config(REPO_ROOT / "configs" / "phase3.yaml")
    torch.manual_seed(42)

    model = build_model(
        model_name=model_name,
        cond_dim=cond_dim,
        model_config=config["model"],
        fusion_mode_override=fusion_override,
        verbose=False,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    wf_t = torch.randn(4, 2, 1000)
    wf_0_train = torch.randn(4, 2, 1000)
    wf_0_eval = torch.randn(4, 3, 2, 1000)
    ctx_t = torch.randn(4, cond_dim)
    ctx_0 = torch.randn(4, cond_dim)
    tgt = torch.randn(4, 3) * 10.0
    tw = [2.0, 1.0, 1.0]

    # Step 0: Stage-1 warmup Smooth-L1 + log_var anchor; Step 1: Stage-2 beta-NLL
    for step, use_warmup in enumerate((True, False)):
        model.train()
        opt.zero_grad()
        if model_name == "tabular_drug_only":
            mu, log_var = model(ctx_t, ctx_0)
        else:
            mu, log_var = model(wf_t, wf_0_train, ctx_t, ctx_0)

        assert mu.shape == (4, 3)
        assert log_var.shape == (4, 3)
        assert float(log_var.min().item()) >= -4.0
        assert float(log_var.max().item()) <= 7.5

        if use_warmup:
            loss = warmup_mae_loss(mu, log_var, tgt, target_weights=tw)
        else:
            loss = beta_nll_loss(mu, log_var, tgt, beta=0.5, target_weights=tw)

        assert torch.isfinite(loss)
        loss.backward()
        for pname, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, f"Missing grad on {pname} at step {step}"
                assert torch.all(torch.isfinite(p.grad)), f"Non-finite grad on {pname}"
        opt.step()

    # Eval 4D path (averaging all 3 calibration embeddings)
    model.eval()
    with torch.no_grad():
        if model_name == "tabular_drug_only":
            mu_ev, lv_ev = model(ctx_t, ctx_0)
        else:
            mu_ev, lv_ev = model(wf_t, wf_0_eval, ctx_t, ctx_0)
    assert mu_ev.shape == (4, 3) and lv_ev.shape == (4, 3)
    assert torch.all(torch.isfinite(mu_ev)) and torch.all(torch.isfinite(lv_ev))

    # Verify numerical stability of weighted beta-NLL at extreme clamped bounds (-4.0 and +7.5)
    mu_ext = torch.zeros(4, 3, requires_grad=True)
    lv_ext = torch.tensor([[-4.0, 0.0, 7.5]] * 4, requires_grad=True)
    loss_ext = beta_nll_loss(mu_ext, lv_ext, torch.ones(4, 3) * 15.0, beta=0.5, target_weights=tw)
    assert torch.isfinite(loss_ext)
    loss_ext.backward()
    assert torch.all(torch.isfinite(mu_ext.grad)) and torch.all(torch.isfinite(lv_ext.grad))


# ---------------------------------------------------------------------------
# 4. PerCaseBalancedSampler & clinical/decoupling metrics
# ---------------------------------------------------------------------------


def test_per_case_balanced_sampler_caps_long_cases_and_varies_across_epochs() -> None:
    """PerCaseBalancedSampler caps each case at <=64 windows/epoch and redraws cleanly each epoch."""
    caseids = np.concatenate(
        [
            np.full(500, 101, dtype=np.int32),  # long 1.4-hr surgery -> capped at 64
            np.full(30, 102, dtype=np.int32),   # short surgery -> all 30
            np.full(20, 103, dtype=np.int32),   # very short surgery -> all 20
        ]
    )
    sampler = PerCaseBalancedSampler(caseids=caseids, max_windows_per_case=64, seed=42)
    assert len(sampler) == 64 + 30 + 20

    sampler.set_epoch(1)
    ep1 = np.array(list(sampler), dtype=np.int64)
    sampler.set_epoch(2)
    ep2 = np.array(list(sampler), dtype=np.int64)

    assert len(ep1) == 114 and len(ep2) == 114
    assert len(set(ep1.tolist())) == 114  # drawn without replacement
    assert int(np.sum(caseids[ep1] == 101)) == 64
    assert int(np.sum(caseids[ep1] == 102)) == 30
    assert int(np.sum(caseids[ep1] == 103)) == 20
    # Different epochs draw different subsets from the 500-window surgery
    assert set(ep1[caseids[ep1] == 101].tolist()) != set(ep2[caseids[ep2] == 101].tolist())


def test_clinical_and_decoupling_metrics() -> None:
    """compute_clinical_metrics & compute_case_macro_map_mae compute accurate clinical summaries."""
    rng = np.random.default_rng(99)
    n = 200
    y_true = rng.normal(0.0, 12.0, size=(n, 3))
    err = rng.normal(0.0, 2.0, size=(n, 3))
    sigma = rng.uniform(1.5, 3.0, size=(n, 3))
    err[:40, 0] = 18.0
    sigma[:40, 0] = 15.0
    mu_pred = y_true + err

    caseids = np.repeat(np.arange(1, 11), 20)
    vaso_active = np.arange(n) < 100
    abs_map = np.where(np.arange(n) % 4 == 0, 58.0, 82.0)

    metrics = compute_clinical_metrics(
        y_true=y_true,
        mu_pred=mu_pred,
        sigma_pred=sigma,
        caseids=caseids,
        vaso_active=vaso_active,
        abs_map=abs_map,
    )
    macro_mae = compute_case_macro_map_mae(y_true[:, 0], mu_pred[:, 0], caseids)
    assert macro_mae == pytest.approx(metrics["overall"]["map"]["case_macro"]["mae"], abs=1e-3)
    assert metrics["decoupling_map"]["auroc_large_error_gt10"] > 0.99
    assert metrics["decoupling_map"]["selective_80pct"]["mae_at_coverage"] < (
        metrics["overall"]["map"]["window_level"]["mae"] * 0.6
    )


# ---------------------------------------------------------------------------
# 5. Calibration causality, single-file cache round-trip, & 2-epoch two-stage smoke test
# ---------------------------------------------------------------------------


def _build_synthetic_processed_dataset(processed_dir: Path) -> None:
    """Create a tiny valid Phase 2 processed dataset (5 folds, 15 cases, 12 windows/case)."""
    cases_dir = processed_dir / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)

    fnames = build_feature_names()
    rng = np.random.default_rng(42)
    index_rows = []

    for fold in range(5):
        for local_i in range(3):
            cid = fold * 10 + local_i + 1
            sid = 1000 if (fold == 0 and local_i in (0, 1)) else (1000 + fold * 10 + local_i)
            n_win = 12

            t = np.arange(1250, dtype=np.float32) / 125.0
            ecg = np.sin(2.0 * np.pi * 1.2 * t)[None, :] + rng.normal(0.0, 0.05, size=(n_win, 1250))
            ppg = (50.0 + 10.0 * np.cos(2.0 * np.pi * 1.2 * t))[None, :] + rng.normal(
                0.0, 0.2, size=(n_win, 1250)
            )
            wf = np.stack([ecg, ppg], axis=1).astype(np.float32)

            feats = np.zeros((n_win, len(fnames)), dtype=np.float32)
            is_vaso = local_i == 0
            if is_vaso:
                feats[:, fnames.index("nepi_rate_10s")] = 0.08
                feats[:, fnames.index("nepi_rate_5m")] = 0.07
                feats[:, fnames.index("nepi_rate_15m")] = 0.05
                feats[:, fnames.index("vaso_active")] = 1.0
            feats[:, fnames.index("ppg_amp")] = np.linspace(15.0, 26.0, n_win, dtype=np.float32)
            feats[:, fnames.index("ppg_amp_ratio")] = 1.0
            feats[:, fnames.index("time_since_cal_sec")] = np.arange(n_win, dtype=np.float32) * 10.0

            abs_map = (80.0 + np.linspace(0.0, 11.0, n_win) + rng.normal(0.0, 3.0, size=n_win)).astype(
                np.float32
            )
            abs_sbp = (abs_map + 30.0).astype(np.float32)
            abs_dbp = (abs_map - 20.0).astype(np.float32)
            dmap = (abs_map - 80.0).astype(np.float32)
            dsbp = (abs_sbp - 110.0).astype(np.float32)
            ddbp = (abs_dbp - 60.0).astype(np.float32)
            targets = np.column_stack([dmap, dsbp, ddbp, abs_map, abs_sbp, abs_dbp]).astype(np.float32)
            t_start = 30 + np.arange(n_win, dtype=np.int32) * 10
            vaso_bool = np.full(n_win, is_vaso, dtype=bool)

            np.savez_compressed(
                cases_dir / f"case_{cid}.npz",
                waveforms=wf,
                features=feats,
                feature_names=np.asarray(fnames, dtype=str),
                targets=targets,
                target_names=np.asarray(list(TARGET_NAMES), dtype=str),
                t_start_sec=t_start,
                vaso_active=vaso_bool,
                fold=np.int32(fold),
                cal_anchor=np.asarray([80.0, 110.0, 60.0, 15.0], dtype=np.float32),
                metadata_json=np.asarray(json.dumps({"caseid": cid, "subjectid": sid, "fold": fold}), dtype=str),
            )

            for wi in range(n_win):
                index_rows.append(
                    {
                        "caseid": cid,
                        "subjectid": sid,
                        "fold": fold,
                        "window_idx": wi,
                        "t_start_sec": int(t_start[wi]),
                        "cohort_group": "vasopressor" if is_vaso else "control",
                        "vaso_active": bool(is_vaso),
                        "map": float(abs_map[wi]),
                        "delta_map": float(dmap[wi]),
                    }
                )

    pd.DataFrame(index_rows).to_parquet(processed_dir / "windows_index.parquet", index=False)


def test_cal_causality_single_file_cache_roundtrip_and_two_stage_train_smoke(tmp_path: Path) -> None:
    """Verify cal_waveforms causality, ram_cache_v2.npz round-trip, and 2-epoch warmup->beta-NLL run."""
    processed_dir = tmp_path / "processed"
    artifacts_dir = tmp_path / "artifacts"
    _build_synthetic_processed_dataset(processed_dir)

    # First load builds and saves uncompressed ram_cache_v2.npz
    ram_data = load_processed_dataset_to_ram(processed_dir, n_cal=3, use_cache=True)
    cache_path = processed_dir / "ram_cache_v2.npz"
    assert cache_path.exists()

    # 15 cases x (12 - 3) = 135 strictly post-calibration rows
    assert ram_data["cal_waveforms"].shape == (15, 3, 2, 1250)
    assert ram_data["cal_waveforms"].dtype == np.float16
    assert ram_data["waveforms"].shape == (15 * 9, 2, 1250)
    assert ram_data["waveforms"].dtype == np.float16
    assert ram_data["cal_bp"].shape == (15, 3)
    assert ram_data["cal_features"].shape == (15, 27)
    assert ram_data["features"].shape == (15 * 9, 27)

    # Verify strict causality & recomputed delta_map / time_since_cal_sec / cal_map_0
    fnames = ram_data["feature_names"]
    time_col = fnames.index("time_since_cal_sec")
    cal_map_col = fnames.index("cal_map_0")
    ppg_ratio_col = fnames.index("ppg_amp_ratio")
    assert np.all(ram_data["features"][:, time_col] >= 0.0)
    assert np.all(ram_data["cal_features"][:, time_col] == 0.0)
    assert np.all(ram_data["cal_features"][:, ppg_ratio_col] == 1.0)
    assert np.allclose(
        ram_data["targets"][:, 0],
        ram_data["abs_map"] - ram_data["features"][:, cal_map_col],
        atol=1e-4,
    )

    # Delete original cases/ folder and verify reload succeeds strictly from ram_cache_v2.npz
    shutil.rmtree(processed_dir / "cases")
    ram_cached = load_processed_dataset_to_ram(processed_dir, n_cal=3, use_cache=True)
    for k in (
        "waveforms",
        "cal_waveforms",
        "cal_bp",
        "cal_features",
        "features",
        "targets",
        "abs_map",
        "case_local_idx",
        "fold",
        "subjectid",
    ):
        assert np.array_equal(ram_data[k], ram_cached[k]), f"Cache mismatch on key '{k}'"

    # Run 05_train.py for 2 epochs with warmup_epochs=1 across all 4 models on fold 0
    train_mod = _load_train_module()
    train_mod.main(
        [
            "--config",
            str(REPO_ROOT / "configs" / "phase3.yaml"),
            "--model",
            "all",
            "--folds",
            "0",
            "--epochs",
            "2",
            "--warmup-epochs",
            "1",
            "--batch-size",
            "16",
            "--processed-dir",
            str(processed_dir),
            "--artifacts-dir",
            str(artifacts_dir),
        ]
    )

    expected_oof_cols = [
        "caseid",
        "subjectid",
        "fold",
        "t_start_sec",
        "vaso_active",
        "abs_map",
        "true_dmap",
        "pred_dmap",
        "sigma_dmap",
        "true_dsbp",
        "pred_dsbp",
        "sigma_dsbp",
        "true_ddbp",
        "pred_ddbp",
        "sigma_ddbp",
    ]

    for mname in ("zero_drift", "tabular_drug_only", "vanilla_sensor", "film_vaso"):
        oof_p = artifacts_dir / "oof" / f"{mname}_fold0.parquet"
        log_p = artifacts_dir / "train_logs" / f"{mname}_fold0.json"
        assert oof_p.exists() and log_p.exists()

        oof_df = pd.read_parquet(oof_p)
        assert list(oof_df.columns) == expected_oof_cols
        assert len(oof_df) == 3 * 9  # 3 cases in fold 0 x 9 post-cal windows each
        assert (oof_df["fold"] == 0).all()
        assert np.all(np.isfinite(oof_df["pred_dmap"].to_numpy()))
        assert np.all(np.isfinite(oof_df["sigma_dmap"].to_numpy()))

        with log_p.open("r", encoding="utf-8") as f:
            log = json.load(f)
        if mname != "zero_drift":
            assert len(log["history"]) == 2
            assert log["history"][0]["stage"] == "warmup"
            assert log["history"][1]["stage"] == "beta-nll"
            assert "val_case_map_mae" in log["history"][1]
            # Strict post-warmup checkpoint selection: epoch 1 (warmup) must NOT be chosen as best!
            assert log["best_epoch"] == 2
            ckpt = torch.load(
                artifacts_dir / "checkpoints" / f"{mname}_fold0.pt",
                map_location="cpu",
                weights_only=False,
            )
            assert ckpt["best_epoch"] == 2
            assert "scaler_state" in ckpt
