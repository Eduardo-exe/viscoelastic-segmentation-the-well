"""
Testes unitários e de integração para os componentes do pipeline:
- Pré-processamentos P1 a P10
- Pós-processamentos Q1 a Q10
- Métricas espaciais e temporais
- Geração de Ground Truth físico de Euler
- Modelo U-Net (forward pass com suporte a GPU/CUDA)
"""

import numpy as np
import torch
import pytest

from src.metrics.segmentation import compute_binary_metrics
from src.metrics.temporal import compute_temporal_stability_metrics
from src.preprocessing.numerical import (
    P1ZScoreNormalizer,
    P2MinMaxNormalizer,
    P3RobustNormalizer,
    P4PercentileClippingNormalizer,
    P5LogTransformNormalizer,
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
from src.data.ground_truth.euler import (
    generate_euler_shock_ground_truth,
    generate_euler_vorticity_ground_truth,
)
from src.models import build_model, UNet


def test_all_architectures():
    x = torch.randn(1, 4, 256, 256)

    # 1. UNet
    unet = build_model("unet", in_channels=4, num_classes=1, features=[16, 32])
    with torch.no_grad():
        out_u = unet(x)
    assert out_u.shape == (1, 1, 256, 256)

    # 2. SegFormer
    segf = build_model("segformer", in_channels=4, num_classes=1, depths=[1, 1, 1, 1], hidden_sizes=[16, 32, 64, 128])
    with torch.no_grad():
        out_s = segf(x)
    assert out_s.shape == (1, 1, 256, 256)

    # 3. Mask2Former
    m2f = build_model("mask2former", in_channels=4, num_classes=1)
    with torch.no_grad():
        out_m = m2f(x)
    assert out_m.shape == (1, 1, 256, 256)


def test_metrics():
    y_true = np.array([[1, 1, 0], [0, 1, 0]], dtype=np.uint8)
    y_pred = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.uint8)
    m = compute_binary_metrics(y_pred, y_true)
    assert 0.0 <= m["iou"] <= 1.0
    assert 0.0 <= m["dice"] <= 1.0
    assert m["precision"] == pytest.approx(1.0)
    assert m["recall"] == pytest.approx(2.0 / 3.0)


def test_numerical_preprocessors():
    # Shape (N, H, W, C)
    data = np.random.randn(4, 32, 32, 3).astype(np.float32) * 5.0 + 2.0

    p1 = P1ZScoreNormalizer().fit(data)
    norm1 = p1.transform(data)
    assert np.allclose(np.mean(norm1, axis=(0, 1, 2)), 0.0, atol=1e-5)

    p2 = P2MinMaxNormalizer().fit(data)
    norm2 = p2.transform(data)
    assert norm2.min() >= -1e-5 and norm2.max() <= 1.0 + 1e-5

    p3 = P3RobustNormalizer().fit(data)
    norm3 = p3.transform(data)
    assert norm3.shape == data.shape

    p4 = P4PercentileClippingNormalizer().fit(data)
    norm4 = p4.transform(data)
    assert norm4.min() >= 0.0 and norm4.max() <= 1.0

    p5 = P5LogTransformNormalizer().fit(data)
    norm5 = p5.transform(data)
    assert norm5.shape == data.shape


def test_spatial_preprocessors():
    data = np.random.randn(32, 32, 2).astype(np.float32)

    s6 = p6_gaussian_filter(data, sigma=1.0)
    assert s6.shape == data.shape

    s7 = p7_median_filter(data, size=3)
    assert s7.shape == data.shape

    s8 = p8_bilateral_filter(data)
    assert s8.shape == data.shape

    s9 = p9_anisotropic_diffusion(data, n_iter=2)
    assert s9.shape == data.shape

    s10 = p10_wavelet_denoising(data)
    assert s10.shape == data.shape


def test_postprocessors():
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

    # Q10 Temporal
    prob_seq = np.random.uniform(0, 1, size=(5, 32, 32)).astype(np.float32)
    m10 = q10_temporal_ema_filter(prob_seq)
    assert m10.shape == (5, 32, 32)

    t_metrics = compute_temporal_stability_metrics(m10)
    assert "temporal_iou_consistency" in t_metrics


def test_euler_ground_truth():
    H, W = 64, 64
    density = np.ones((H, W), dtype=np.float32)
    # Cria uma frente de pressão íngreme no centro
    pressure = np.ones((H, W), dtype=np.float32)
    pressure[:, 32:] = 5.0
    momentum_x = np.zeros((H, W), dtype=np.float32)
    momentum_y = np.zeros((H, W), dtype=np.float32)

    shock_mask = generate_euler_shock_ground_truth(
        pressure, density, momentum_x, momentum_y, shock_threshold=0.2, enforce_compression=False
    )
    assert shock_mask.shape == (H, W)
    # A interface em x=31/32 deve ter sido detectada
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
