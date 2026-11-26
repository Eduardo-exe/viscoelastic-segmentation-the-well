"""
Testes unitários e de integração para os componentes do pipeline conforme protocolo:
- Pré-processamentos P1 a P10 (P1 Z-score, P2 RMS, P3 Robust, P4 Min-Max, P5 Percentile, P6-P10 Espaciais)
- Reamostragem espacial proporcional (teto 128px, sem upscaling)
- Pós-processamentos BASELINE + Q1 a Q5 e Q6-Q10
- Métricas espaciais (incluindo valid_mask) e temporais
- Geração de Ground Truth físico de Euler
- Modelos U-Net, SegFormer e Mask2Former (128x128 com AMP FP16 sem NaN/Inf)
"""

import numpy as np
import torch
import pytest

from src.data.well_loader import downsample_to_max_dim
from src.metrics.segmentation import compute_binary_metrics
from src.metrics.temporal import compute_temporal_stability_metrics
from src.preprocessing.numerical import (
    P1ZScoreNormalizer,
    P2RMSNormalizer,
    P3RobustNormalizer,
    P4MinMaxNormalizer,
    P5PercentileClippingNormalizer,
)
from src.preprocessing.spatial import (
    p6_gaussian_filter,
    p7_median_filter,
    p8_bilateral_filter,
    p9_anisotropic_diffusion,
    p10_wavelet_denoising,
)
from src.postprocessing.morphological import (
    q1_threshold,
    q2_morphological_opening,
    q3_morphological_closing,
    q4_open_close,
    q5_remove_small_components,
    q6_hole_filling,
    q7_select_top_k_components,
)
from src.postprocessing.refinement import (
    q8_watershed_separation,
    q9_spatial_probabilistic_refinement,
)
from src.postprocessing.temporal import q10_temporal_ema_filter
from src.pipeline.grid_evaluator import PostprocessingGridEvaluator
from src.data.ground_truth.euler import (
    generate_euler_shock_ground_truth,
    generate_euler_vorticity_ground_truth,
)
from src.models import build_model, UNet


def test_all_architectures_128():
    x = torch.randn(1, 4, 128, 128)

    unet = build_model("unet", in_channels=4, num_classes=1, features=[16, 32])
    with torch.no_grad():
        out_u = unet(x)
    assert out_u.shape == (1, 1, 128, 128)

    segf = build_model("segformer", in_channels=4, num_classes=1, depths=[1, 1, 1, 1], hidden_sizes=[16, 32, 64, 128])
    with torch.no_grad():
        out_s = segf(x)
    assert out_s.shape == (1, 1, 128, 128)

    m2f = build_model("mask2former", in_channels=4, num_classes=1)
    with torch.no_grad():
        out_m = m2f(x)
    assert out_m.shape == (1, 1, 128, 128)
    assert not torch.isnan(out_m).any()
    assert not torch.isinf(out_m).any()


def test_mask2former_amp_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA não disponível")
    device = torch.device("cuda")
    m2f = build_model("mask2former", in_channels=4, num_classes=1).to(device)
    x = torch.randn(2, 4, 128, 128, device=device)
    with torch.no_grad(), torch.amp.autocast("cuda"):
        out = m2f(x)
    assert out.shape == (2, 1, 128, 128)
    assert not torch.isnan(out).any()
    assert not torch.isinf(out).any()


def test_downsample_to_max_dim():
    frames = np.random.randn(4, 512, 512, 4).astype(np.float32)
    masks = np.random.randint(0, 2, size=(4, 512, 512), dtype=np.uint8)
    f_ds, m_ds = downsample_to_max_dim(frames, masks, max_dim=128)
    assert f_ds.shape == (4, 128, 128, 4)
    assert m_ds.shape == (4, 128, 128)
    assert set(np.unique(m_ds)).issubset({0, 1})

    # Sem upscaling se já <= 128
    f_small = np.random.randn(2, 64, 128, 4).astype(np.float32)
    f_same, _ = downsample_to_max_dim(f_small, None, max_dim=128)
    assert f_same.shape == (2, 64, 128, 4)


def test_metrics():
    y_true = np.array([[1, 1, 0], [0, 1, 0]], dtype=np.uint8)
    y_pred = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.uint8)
    m = compute_binary_metrics(y_pred, y_true)
    assert 0.0 <= m["iou"] <= 1.0
    assert 0.0 <= m["dice"] <= 1.0
    assert m["precision"] == pytest.approx(1.0)
    assert m["recall"] == pytest.approx(2.0 / 3.0)

    # Testa valid_mask ignorando padding
    valid = np.array([[1, 1, 0], [1, 1, 0]], dtype=np.uint8)
    m_masked = compute_binary_metrics(y_pred, y_true, valid_mask=valid)
    assert m_masked["recall"] == pytest.approx(2.0 / 3.0)


def test_numerical_preprocessors():
    data = np.random.randn(4, 32, 32, 3).astype(np.float32) * 5.0 + 2.0

    p1 = P1ZScoreNormalizer().fit(data)
    norm1 = p1.transform(data)
    assert np.allclose(np.mean(norm1, axis=(0, 1, 2)), 0.0, atol=1e-5)

    p2 = P2RMSNormalizer().fit(data)
    norm2 = p2.transform(data)
    assert norm2.shape == data.shape
    assert np.allclose(np.sqrt(np.mean(norm2 ** 2, axis=(0, 1, 2))), 1.0, atol=1e-4)

    p3 = P3RobustNormalizer().fit(data)
    norm3 = p3.transform(data)
    assert norm3.shape == data.shape

    p4 = P4MinMaxNormalizer().fit(data)
    norm4 = p4.transform(data)
    assert norm4.min() >= -1e-5 and norm4.max() <= 1.0 + 1e-5

    p5 = P5PercentileClippingNormalizer().fit(data)
    norm5 = p5.transform(data)
    assert norm5.min() >= 0.0 and norm5.max() <= 1.0


def test_spatial_preprocessors():
    data = np.random.randn(32, 32, 2).astype(np.float32)

    assert p6_gaussian_filter(data, sigma=1.0).shape == data.shape
    assert p7_median_filter(data, size=3).shape == data.shape
    assert p8_bilateral_filter(data).shape == data.shape
    assert p9_anisotropic_diffusion(data, n_iter=2).shape == data.shape
    assert p10_wavelet_denoising(data).shape == data.shape


def test_postprocessors_and_grid():
    prob_map = np.random.uniform(0, 1, size=(64, 64)).astype(np.float32)
    mask = q1_threshold(prob_map, threshold=0.5)

    m2 = q2_morphological_opening(mask)
    m3 = q3_morphological_closing(mask)
    m4 = q4_open_close(mask)
    m5 = q5_remove_small_components(mask, min_size=10)
    m6 = q6_hole_filling(mask)
    m7 = q7_select_top_k_components(mask, top_k=2)
    guide = np.random.randn(64, 64).astype(np.float32)
    m8 = q8_watershed_separation(mask)
    m9 = q9_spatial_probabilistic_refinement(prob_map, guide_field=guide)

    for m in [m2, m3, m4, m5, m6, m7, m8, m9]:
        assert m.shape == (64, 64)
        assert set(np.unique(m)).issubset({0, 1})

    prob_seq = np.random.uniform(0, 1, size=(5, 32, 32)).astype(np.float32)
    gt_seq = (prob_seq > 0.5).astype(np.uint8)
    params = PostprocessingGridEvaluator.calibrate_on_validation(prob_seq, gt_seq)
    evaluator = PostprocessingGridEvaluator(prob_seq, gt_seq, calibrated_params=params)
    df = evaluator.evaluate_all("test_ds", "P1", "unet")
    assert list(df["postprocessing_id"]) == ["BASELINE", "Q1", "Q2", "Q3", "Q4", "Q5"]


def test_temporal_trajectory_isolation():
    # Duas trajetórias constantes opostas concatenadas: [ones, ones, zeros, zeros]
    p = np.zeros((4, 16, 16), dtype=np.float32)
    p[:2] = 0.9
    p[2:] = 0.1
    # Sem trajectory_lengths: transição t=1 -> t=2 zera o IoU médio (1.0 + 0.0 + 1.0) / 3 = 0.667
    # Com trajectory_lengths=[2, 2]: apenas t=0->1 e t=2->3 contam -> IoU = 1.0
    m_isolated = compute_temporal_stability_metrics(p > 0.5, trajectory_lengths=[2, 2])
    assert m_isolated["temporal_iou_consistency"] == pytest.approx(1.0)

    # EMA com alpha=0.5 não pode vazar p[:2]=0.9 para t=2 (trajetória 2 inicia com s_t=0.1)
    ema_out = q10_temporal_ema_filter(p, alpha=0.5, threshold=0.45, trajectory_lengths=[2, 2])
    assert ema_out[2].sum() == 0
    assert ema_out[0].sum() == 256


def test_euler_ground_truth():
    H, W = 64, 64
    density = np.ones((H, W), dtype=np.float32)
    pressure = np.ones((H, W), dtype=np.float32)
    pressure[:, 32:] = 5.0
    momentum_x = np.zeros((H, W), dtype=np.float32)
    momentum_y = np.zeros((H, W), dtype=np.float32)

    shock_mask = generate_euler_shock_ground_truth(
        pressure, density, momentum_x, momentum_y, shock_threshold=0.2, enforce_compression=False
    )
    assert shock_mask.shape == (H, W)
    assert np.any(shock_mask[:, 31:33] == 1)

    vort_mask = generate_euler_vorticity_ground_truth(density, momentum_x, momentum_y)
    assert vort_mask.shape == (H, W)


def test_unet_cuda():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(in_channels=4, out_channels=1, features=[16, 32, 64]).to(device)
    dummy_input = torch.randn(2, 4, 128, 128, device=device)
    with torch.no_grad():
        out = model(dummy_input)
    assert out.shape == (2, 1, 128, 128)
    assert out.device.type == device.type
