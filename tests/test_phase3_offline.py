"""Offline CPU unit tests for Phase 3: in-RAM dataset loader, ContextScaler,
FiLM identity init, beta-NLL loss, clinical/decoupling metrics, and end-to-end
1-epoch nested 5-fold training smoke test.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset import ContextScaler, VitalWindowDataset, load_processed_dataset_to_ram
from src.features import TARGET_NAMES, build_feature_names
from src.losses import beta_nll_loss, compute_clinical_metrics
from src.models import ResNet1DFiLM, TabularContextMLP, build_model, count_trainable_parameters
from src.vitaldb_utils import load_config


def _load_train_module():
    spec = importlib.util.spec_from_file_location("train_mod", REPO_ROOT / "scripts" / "05_train.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. ContextScaler: train-only fit, zeros/skew handling, clipping, round-trip
# ---------------------------------------------------------------------------


def test_context_scaler_train_only_fit_log1p_clipping_and_roundtrip() -> None:
    """ContextScaler fits strictly on train indices, handles zeros/skew without NaNs, and round-trips."""
    fnames = build_feature_names()
    n_rows = 200
    rng = np.random.default_rng(7)

    X = np.zeros((n_rows, len(fnames)), dtype=np.float32)
    nepi_idx = fnames.index("nepi_rate_10s")
    amp_idx = fnames.index("ppg_amp")
    ratio_idx = fnames.index("ppg_amp_ratio")
    time_idx = fnames.index("time_since_cal_sec")
    vaso_idx = fnames.index("vaso_active")

    # Train indices [0..149]: realistic skewed rates & zeros
    X[:150, nepi_idx] = np.where(rng.random(150) < 0.7, 0.0, rng.exponential(0.15, size=150))
    X[:150, amp_idx] = rng.uniform(5.0, 25.0, size=150)
    X[:150, ratio_idx] = rng.uniform(0.5, 1.5, size=150)
    X[:150, time_idx] = np.arange(150, dtype=np.float32) * 10.0
    X[:150, vaso_idx] = (X[:150, nepi_idx] > 0.0).astype(np.float32)

    # Val/test indices [150..199]: inject extreme outliers to verify train-only fitting
    # and a modest non-zero test value on a zero-variance training column (vaso_rate_10s)
    vaso_rate_idx = fnames.index("vaso_rate_10s")
    X[150:, nepi_idx] = 1e6
    X[150:, amp_idx] = 1e5
    X[150:, ratio_idx] = 10.0
    X[150:, time_idx] = 1e6
    X[150:, vaso_rate_idx] = 0.05  # training slice is all 0.0 -> std must fall back to 1.0, not 1e-6!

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

    # Fitting on train-only slice must match identical scaler parameters (zero leakage from rows 150..199)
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
    # Extreme val/test outliers are cleanly clipped at +10.0
    assert float(np.max(scaled_all[150:])) == pytest.approx(10.0)
    # Zero-variance training column (vaso_rate_10s) uses std=1.0 so test 0.05 does NOT saturate to +10.0
    vaso_col_pos = selected.index("vaso_rate_10s")
    assert scaler.std[vaso_col_pos] == pytest.approx(1.0)
    assert scaled_all[150, vaso_col_pos] == pytest.approx(np.log1p(0.05), abs=1e-5)

    # Round-trip serialization
    restored = ContextScaler.from_dict(scaler.to_dict())
    assert np.array_equal(scaled_all, restored.transform(X))


# ---------------------------------------------------------------------------
# 2. FiLM identity init & vanilla_sensor strict exclusion of drug columns
# ---------------------------------------------------------------------------


def test_film_identity_init_and_vanilla_sensor_excludes_drug_features() -> None:
    """FiLM outputs exact gamma==1.0, beta==0.0 at step 0; vanilla_sensor strictly excludes drugs."""
    config = load_config(REPO_ROOT / "configs" / "phase3.yaml")
    train_mod = _load_train_module()

    sensor_cols = train_mod.get_selected_features_for_model("vanilla_sensor", config)
    film_cols = train_mod.get_selected_features_for_model("film_vaso", config)
    drug_cols = set(config["features"]["drug_features"])

    assert sensor_cols == ["ppg_amp", "ppg_amp_ratio", "time_since_cal_sec"]
    assert set(sensor_cols).isdisjoint(drug_cols)
    assert len(film_cols) == 24

    model_vaso = build_model("film_vaso", cond_dim=len(film_cols), model_config=config["model"], verbose=False)
    assert isinstance(model_vaso, ResNet1DFiLM)

    torch.manual_seed(0)
    ctx_a = torch.randn(8, len(film_cols))
    ctx_b = torch.randn(8, len(film_cols)) * 5.0 + 3.0

    film_params = model_vaso.get_film_params(ctx_a)
    assert len(film_params) == 4
    for (gamma, beta), expected_ch in zip(film_params, [32, 64, 96, 128]):
        assert gamma.shape == (8, expected_ch, 1)
        assert beta.shape == (8, expected_ch, 1)
        assert torch.allclose(gamma, torch.ones_like(gamma), atol=0.0)
        assert torch.allclose(beta, torch.zeros_like(beta), atol=0.0)

    # In eval mode at step 0, identity FiLM gives identical predictions regardless of context input
    model_vaso.eval()
    wf = torch.randn(8, 2, 1250)
    with torch.no_grad():
        mu_a, lv_a = model_vaso(wf, ctx_a)
        mu_b, lv_b = model_vaso(wf, ctx_b)
    assert torch.allclose(mu_a, mu_b, atol=1e-6)
    assert torch.allclose(lv_a, lv_b, atol=1e-6)

    # Verify VitalWindowDataset ECG-only polarity flip never flips PPG (channel 1)
    wf_arr = np.ones((4, 2, 1250), dtype=np.float16)
    ctx_arr = np.zeros((4, 3), dtype=np.float32)
    tgt_arr = np.zeros((4, 3), dtype=np.float32)
    ds_flip = VitalWindowDataset(
        waveforms=wf_arr,
        context_features=ctx_arr,
        targets=tgt_arr,
        indices=np.arange(4),
        augment=True,
        ecg_flip_prob=1.0,
        noise_std=0.0,
        scale_min=1.0,
        scale_max=1.0,
    )
    wf_out, _, _ = ds_flip[0]
    assert torch.allclose(wf_out[0], torch.full((1250,), -1.0))  # ECG flipped
    assert torch.allclose(wf_out[1], torch.full((1250,), 1.0))   # PPG untouched


# ---------------------------------------------------------------------------
# 3. Forward/backward passes, parameter budget, finite gradients & beta-NLL
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model_name,cond_dim,fusion_override",
    [
        ("tabular_drug_only", 24, None),
        ("vanilla_sensor", 3, "film"),
        ("film_vaso", 24, "film"),
        ("film_vaso", 24, "concat"),
    ],
)
def test_models_forward_backward_shapes_and_beta_nll_stability(
    model_name: str,
    cond_dim: int,
    fusion_override: str | None,
) -> None:
    """All models produce valid (B, 3) outputs, clamped log_var, finite gradients, and compact param counts."""
    config = load_config(REPO_ROOT / "configs" / "phase3.yaml")
    torch.manual_seed(42)

    model = build_model(
        model_name=model_name,
        cond_dim=cond_dim,
        model_config=config["model"],
        fusion_mode_override=fusion_override,
        verbose=False,
    )
    n_params = count_trainable_parameters(model)
    if model_name != "tabular_drug_only":
        assert 150_000 <= n_params <= 450_000, f"Unexpected param count for {model_name}: {n_params}"

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    wf = torch.randn(6, 2, 1250)
    ctx = torch.randn(6, cond_dim)
    tgt = torch.randn(6, 3) * 10.0

    # Run 2 steps so even zero-init FiLM encoder receives non-zero gradients on step 2
    for step in range(2):
        opt.zero_grad()
        if model_name == "tabular_drug_only":
            mu, log_var = model(ctx)
        else:
            mu, log_var = model(wf, ctx)

        assert mu.shape == (6, 3)
        assert log_var.shape == (6, 3)
        assert float(log_var.min().item()) >= -4.0
        assert float(log_var.max().item()) <= 7.5

        loss = beta_nll_loss(mu, log_var, tgt, beta=0.5)
        assert torch.isfinite(loss)
        loss.backward()

        for pname, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, f"Missing grad on {pname} at step {step}"
                assert torch.all(torch.isfinite(p.grad)), f"Non-finite grad on {pname}"
        opt.step()

    # Check beta_nll_loss stability at extreme clamped log_var bounds (-4.0 and +7.5)
    mu_ext = torch.zeros(4, 3, requires_grad=True)
    lv_ext = torch.tensor([[-4.0, 0.0, 7.5]] * 4, requires_grad=True)
    tgt_ext = torch.ones(4, 3) * 15.0
    loss_ext = beta_nll_loss(mu_ext, lv_ext, tgt_ext, beta=0.5)
    assert torch.isfinite(loss_ext)
    loss_ext.backward()
    assert torch.all(torch.isfinite(mu_ext.grad))
    assert torch.all(torch.isfinite(lv_ext.grad))


# ---------------------------------------------------------------------------
# 4. Clinical & decoupling metrics verification
# ---------------------------------------------------------------------------


def test_clinical_and_decoupling_metrics() -> None:
    """compute_clinical_metrics accurately computes overall, case-macro, stratified, and AUROC/selective MAE."""
    rng = np.random.default_rng(99)
    n = 200
    y_true = rng.normal(0.0, 12.0, size=(n, 3))
    # Construct correlated uncertainty: top 20% windows have huge error (~20 mmHg) and high sigma (~15)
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

    assert metrics["overall"]["map"]["window_level"]["mae"] > 3.0
    assert metrics["overall"]["map"]["case_macro"]["n_cases"] == 10
    assert metrics["stratified_map"]["hypotensive"]["window_level"]["n_windows"] == 50
    assert metrics["stratified_map"]["normotensive"]["window_level"]["n_windows"] == 150
    assert metrics["decoupling_map"]["auroc_large_error_gt10"] > 0.99
    assert metrics["decoupling_map"]["spearman_sigma_abs_err"] > 0.4
    # Selective MAE at 80% coverage defers the 40 high-error windows -> huge MAE reduction!
    sel = metrics["decoupling_map"]["selective_80pct"]
    assert sel["mae_at_coverage"] < metrics["overall"]["map"]["window_level"]["mae"] * 0.6


# ---------------------------------------------------------------------------
# 5. End-to-end 1-epoch synthetic smoke test of scripts/05_train.py
# ---------------------------------------------------------------------------


def _build_synthetic_processed_dataset(processed_dir: Path) -> None:
    """Create a tiny valid Phase 2 processed dataset (5 folds, 15 cases, 14 unique subjects)."""
    cases_dir = processed_dir / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)

    fnames = build_feature_names()
    rng = np.random.default_rng(42)
    index_rows = []

    for fold in range(5):
        for local_i in range(3):
            cid = fold * 10 + local_i + 1
            # Make one multi-case subject inside fold 0 (cases 1 and 2 share subject 1000)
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
            feats[:, fnames.index("ppg_amp")] = 18.0
            feats[:, fnames.index("ppg_amp_ratio")] = 1.0
            feats[:, fnames.index("time_since_cal_sec")] = np.arange(n_win, dtype=np.float32) * 10.0

            dmap = rng.normal(0.0, 8.0, size=n_win).astype(np.float32)
            dsbp = dmap * 1.3
            ddbp = dmap * 0.7
            abs_map = (80.0 + dmap).astype(np.float32)
            targets = np.column_stack(
                [dmap, dsbp, ddbp, abs_map, abs_map + 30.0, abs_map - 20.0]
            ).astype(np.float32)
            t_start = (30 + np.arange(n_win, dtype=np.int32) * 10)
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
                cal_anchor=np.asarray([80.0, 110.0, 60.0, 18.0], dtype=np.float32),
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


def test_end_to_end_1epoch_train_and_oof_export(tmp_path: Path) -> None:
    """1-epoch smoke test of scripts/05_train.py verifies RAM loader, zero leakage, and OOF/JSON outputs."""
    processed_dir = tmp_path / "processed"
    artifacts_dir = tmp_path / "artifacts"
    _build_synthetic_processed_dataset(processed_dir)

    # Verify load_processed_dataset_to_ram
    ram_data = load_processed_dataset_to_ram(processed_dir)
    assert ram_data["waveforms"].shape == (15 * 12, 2, 1250)
    assert ram_data["waveforms"].dtype == np.float16
    # Verify per-window z-score normalization (~0 mean, ~1 std)
    wf0 = ram_data["waveforms"][0].astype(np.float32)
    assert abs(float(wf0[0].mean())) < 1e-2
    assert abs(float(wf0[0].std()) - 1.0) < 1e-2
    assert abs(float(wf0[1].mean())) < 1e-2
    assert abs(float(wf0[1].std()) - 1.0) < 1e-2

    train_mod = _load_train_module()
    # Verify nested fold subject disjointness across all 5 outer folds
    for k in range(5):
        tr, va, te, vf, tf = train_mod.get_nested_fold_indices(
            ram_data["fold"], ram_data["subjectid"], test_fold=k
        )
        assert vf == (k + 1) % 5
        assert len(tf) == 3
        s_tr = set(ram_data["subjectid"][tr].tolist())
        s_va = set(ram_data["subjectid"][va].tolist())
        s_te = set(ram_data["subjectid"][te].tolist())
        assert s_tr.isdisjoint(s_va) and s_tr.isdisjoint(s_te) and s_va.isdisjoint(s_te)

    # Run CLI end-to-end for all 4 models on fold 0 for 1 epoch
    train_mod.main(
        [
            "--config",
            str(REPO_ROOT / "configs" / "phase3.yaml"),
            "--model",
            "all",
            "--folds",
            "0",
            "--epochs",
            "1",
            "--batch-size",
            "32",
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
        assert oof_p.exists(), f"Missing OOF parquet for {mname}"
        assert log_p.exists(), f"Missing train log JSON for {mname}"

        oof_df = pd.read_parquet(oof_p)
        assert list(oof_df.columns) == expected_oof_cols
        assert len(oof_df) == 3 * 12  # 3 cases in fold 0
        assert (oof_df["fold"] == 0).all()
        assert np.all(np.isfinite(oof_df["pred_dmap"].to_numpy()))
        assert np.all(np.isfinite(oof_df["sigma_dmap"].to_numpy()))

        with log_p.open("r", encoding="utf-8") as f:
            log = json.load(f)
        assert log["test_fold"] == 0
        assert log["val_fold"] == 1
        assert "overall" in log["test_metrics"]
        assert "decoupling_map" in log["test_metrics"]

        if mname != "zero_drift":
            ckpt_p = artifacts_dir / "checkpoints" / f"{mname}_fold0.pt"
            assert ckpt_p.exists()
            ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            assert "scaler_state" in ckpt
            assert len(log["history"]) == 1
