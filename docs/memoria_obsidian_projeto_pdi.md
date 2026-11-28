---
tags:
  - projeto-pdi
  - deep-learning
  - segmentacao
  - the-well
  - viscoelastic
  - grupo-11
aliases:
  - Projeto PDI - Segmentação The Well
  - Grupo 11 - Viscoelastic Instability
updated: 2026-11-28
status: concluído
---

# 🧠 Memória do Projeto — Segmentação 2D no Benchmark The Well

> Nota de contexto compactado para retomada rápida de sessões sem consumo excessivo de tokens.
> **Status: ✅ CONCLUÍDO** — Grid completo executado, auditoria aprovada, relatório final compilado.

## 1. Objetivo e Escopo — Grupo 11 (Eduardo, Gabriel e Herick)

- **Tema:** Segmentação semântica 2D de sistemas físicos no benchmark *The Well* (Polymathic AI).
- **Dataset do Grupo 11:** `viscoelastic_instability` (*Multistability of viscoelastic fluids in a 2D channel flow*).
  - **Links oficiais:** [Hugging Face](https://huggingface.co/datasets/polymathic-ai/viscoelastic_instability) | [The Well](https://polymathic-ai.org/the_well/)
- **Protocolo oficial:** `protocolo_segmentacao_the_well (1).md`

### Escopo da Turma vs. Grupo 11

| Item | Turma (11 grupos) | Grupo 11 |
|---|---|---|
| Datasets | 11 sistemas 2D | 1 (`viscoelastic_instability`) |
| Treinamentos | 330 | **30** ($10 \text{ prep} \times 3 \text{ arq}$) |
| Avaliações | 1.650 | **180** ($30 \times 6 \text{ pós}$) |

### Configuração Experimental

- **10 pré-processamentos** ($P_1$–$P_{10}$):
  - Numéricos: $P_1$ Z-score, $P_2$ RMS, $P_3$ Robust, $P_4$ Min-Max, $P_5$ Percentile Clipping.
  - Espaciais (aplicados após Z-score): $P_6$ Gaussiano, $P_7$ Mediana, $P_8$ Bilateral, $P_9$ Difusão Anisotrópica, $P_{10}$ Wavelets.
- **3 arquiteturas:** `unet` (GroupNorm), `segformer` (MiT-B0), `mask2former` (Swin + 100 queries).
- **6 condições de pós-processamento:** `BASELINE` ($\tau=0.5$), `Q1` Threshold optimization, `Q2` Opening, `Q3` Closing, `Q4` Connected-component filtering, `Q5` Temporal EMA.
- **Resolução:** Teto máximo **128 px** na maior dimensão (bilinear + antialias nos campos, nearest-neighbor nas máscaras, **sem upscaling**).
- **Treino:** **20 épocas fixas**, AdamW ($lr=10^{-4}$, $wd=10^{-4}$), gradient clipping ($\|\nabla\|_2 \le 1.0$), AMP FP16, seleção de `best_model.pt` na validação.
- **Pós-processamento:** Hiperparâmetros calibrados na **validação** e congelados para o **teste**.
- **Ground truth:** $\text{tr}(\mathbf{C}^*) = C_{xx}^* + C_{yy}^* > P_{75}$ (proporção positiva = 25%).

## 2. Infraestrutura e Hardware

- **SO:** CachyOS (Arch Linux).
- **GPU:** NVIDIA GeForce RTX 2060 (6 GB VRAM), CUDA 12.4.
- **RAM:** 15 GB (requer leitura incremental de HDF5 e `mmap_mode='r'` para cache 256px).
- **Python:** `.venv/bin/python` (3.12.16, PyTorch 2.6, Transformers 5.22, `h5py`).
- **Testes automatizados:** `pytest tests/test_components.py` → **10/10 passando**.

## 3. Dados Utilizados (~23 GB, teto de 25 GB)

| Split | Regimes | GB brutos | Quadros (128×128) |
|---|---|---:|---:|
| Treino | AH, transtochaos_EIT_SAR, transtononchaos_EIT_L | ~12,1 | 1.540 |
| Validação | Todos os 7 regimes | ~5,45 | 680 |
| Teste | Todos os 7 regimes | ~5,45 | 680 |

- **7 regimes físicos:** AH, CAR, EIT, transtochaos_EIT_L, transtochaos_EIT_SAR, transtononchaos_EIT_L, transtononchaos_EIT_SAR.
- **Entrada:** 5 canais ($p^*$, $u_x^*$, $u_y^*$, $C_{xx}^*$, $C_{yy}^*$).
- **CAR e EIT são avaliados *out-of-distribution*** (ausentes do treino).
- **Metadados:** `data/processed/viscoelastic_instability_128/manifest.json` (IDs de trajetórias, contagens de frames, tamanhos, `trajectory_lengths`).

## 4. Resultados Finais — Grid Completo (180 avaliações, 128×128)

### Melhores Configurações por Arquitetura

| Arquitetura | Config. | IoU (fg) | mIoU Macro | Dice | Prec. | Recall | IoU Temp. | Lat. (ms) | VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **U-Net** | $P_4 + Q_1$ | **0,9156** | **0,9431** | **0,9560** | 0,9453 | 0,9669 | 0,3595 | **1,96** | 340,4 MB |
| **SegFormer** | $P_4 + Q_4$ | 0,7493 | 0,8272 | 0,8567 | 0,8299 | 0,8852 | 0,3697 | 2,58 | **138,3 MB** |
| **Mask2Former** | $P_9 + Q_2$ | 0,6671 | 0,7643 | 0,8003 | 0,7410 | 0,8699 | 0,4081 | 27,95 | 1595,9 MB |

### Desempenho por Regime (U-Net $P_4 + Q_1$, IoU fg)

| Regime | Quadros | IoU |
|---|---:|---:|
| AH | 40 | **0,9988** |
| CAR (OOD) | 180 | 0,8625 |
| EIT (OOD) | 180 | 0,8609 |
| transtochaos_EIT_L | 80 | 0,9827 |
| transtochaos_EIT_SAR | 60 | 0,9710 |
| transtononchaos_EIT_L | 60 | 0,9901 |
| transtononchaos_EIT_SAR | 80 | 0,9763 |

### Piloto de Resolução Espacial (U-Net $P_4$, 20 épocas)

| Resolução | Melhor IoU | Melhor Dice | Latência | VRAM |
|---|---:|---:|---:|---:|
| 128×128 (protocolo) | 0,9156 ($Q_1$) | 0,9560 | 1,96 ms | 340,4 MB |
| 256×256 (piloto) | **0,9588** ($Q_5$) | **0,9790** | 6,98 ms | 531,1 MB |

Conclusão: 128×128 preserva as estruturas relevantes com 3,56× menor latência.

## 5. Decisões Técnicas e Correções Importantes

1. **Mask2Former em 128×128 e AMP FP16:**
   - Backbone Swin exige $\ge 224\times 224$: `Mask2FormerWrapper` aplica padding automático até 224 e recorta a saída para 128×128 (sem upscaling).
   - **Bug NaN/inf corrigido:** agregação de logits via `semantic_logits[:, 1:2] - semantic_logits[:, 0:1]` dentro de `torch.amp.autocast(enabled=False)`.

2. **Isolamento temporal por trajetória (correção de auditoria):**
   - `q10_temporal_ema_filter` e `compute_temporal_stability_metrics` agora aceitam `trajectory_lengths` para resetar o estado EMA e ignorar transições entre trajetórias concatenadas.
   - Teste `test_temporal_trajectory_isolation` valida o fix.

3. **Materialização de pré-processamento:**
   - `run_experiment.py` materializa `prep_fn(train_x)`, `prep_fn(val_x)`, `prep_fn(test_x)` uma única vez antes de criar DataLoaders (evita recomputar filtros espaciais a cada época).

4. **OOM em 256×256:**
   - Resolvido com `np.load(out_x, mmap_mode="r")` no script `run_resolution_pilot_256.py` e `batch_size=2`.

5. **`preprocessing_params` no CSV:**
   - Adicionado `PREPROCESSOR_PARAMS` dict com parâmetros exatos de cada $P_1$–$P_{10}$, preenchendo a coluna em todas as 180 linhas.

## 6. Arquivos Principais do Repositório

### Código-fonte (`src/`)
- `src/data/well_loader.py` — Leitor HDF5 + `downsample_to_max_dim(max_dim=128)`
- `src/data/ground_truth/viscoelastic.py` — `generate_polymer_stretch_ground_truth` ($\text{tr}(C) > P_{75}$)
- `src/preprocessing/numerical.py` — $P_1$–$P_5$ ($P_2$ = RMS)
- `src/preprocessing/spatial.py` — $P_6$–$P_{10}$
- `src/models/unet.py` — U-Net com GroupNorm
- `src/models/segformer_wrapper.py` — SegFormer MiT-B0
- `src/models/mask2former_wrapper.py` — Mask2Former (padding 224px + agregação FP32)
- `src/postprocessing/temporal.py` — $Q_5$ EMA com isolamento de trajetórias
- `src/metrics/temporal.py` — Métricas temporais com isolamento de trajetórias
- `src/pipeline/trainer.py` — 20 épocas, `best_model.pt`, AMP FP16, grad_clip, latência e VRAM
- `src/pipeline/grid_evaluator.py` — `calibrate_on_validation` + `BASELINE` + `Q_1`–`Q_5`
- `src/runner/run_experiment.py` — Orquestrador principal com `PREPROCESSOR_PARAMS`

### Scripts (`scripts/`)
- `download_viscoelastic_25gb.py` — Download oficial (~23 GB) via Hugging Face
- `prepare_viscoelastic_128.py` — Cache 128×128 + `manifest.json`
- `run_viscoelastic_full.py` — Grid completo (30 treinos, auto-resume)
- `recompute_audit_fixes.py` — Recálculo temporal por trajetória + métricas por regime
- `run_resolution_pilot_256.py` — Piloto 256×256 (`mmap_mode='r'`)
- `generate_viscoelastic_25gb_figures.py` — Geração dos gráficos do relatório

### Resultados (`experiments/`)
- `viscoelastic_25gb/master_results.csv` — 180 avaliações (24 colunas, 0 nulos)
- `viscoelastic_25gb/per_regime_and_class_metrics.csv` — Métricas por classe e pelos 7 regimes
- `viscoelastic_25gb/checkpoints/` — 30 checkpoints `.pt`
- `resolution_pilot_256/master_results.csv` — Resultados 256×256

### Relatório (`relatorio/` — fora do Git)
- `relatorio_final.tex` / `relatorio_final.pdf` — Relatório final (16 páginas)
- `figs/` — Gráficos (IoU, custo computacional, comparação de resolução, etc.)

### Testes
- `tests/test_components.py` — **10 testes unitários** (forward pass, AMP, métricas, preprocessing, calibração, GT, isolamento temporal)

## 7. Checklist do Protocolo (Seção 11) — ✅ Completo

- [x] Versão/variante do dataset registrada
- [x] Split oficial por trajetória registrado
- [x] IDs das trajetórias e frames selecionados salvos (`manifest.json`)
- [x] Resolução original (512×512) e resolução após redução (128×128) registradas
- [x] Método de reamostragem registrado (bilinear + antialias / nearest-neighbor)
- [x] Ground truth e critério de máscara congelados ($\text{tr}(C) > P_{75}$)
- [x] Estatísticas de normalização calculadas apenas no treino
- [x] Parâmetros de pré e pós-processamento registrados (`preprocessing_params`, `postprocessing_params`)
- [x] Arquitetura, hiperparâmetros e seed registrados
- [x] Checkpoints (30) e predições (30 `.npz`) salvos
- [x] Métricas calculadas ignorando padding
- [x] Teste mantido isolado até a avaliação final

## 8. Git

- **Repositório:** [Eduardo-exe/viscoelastic-segmentation-the-well](https://github.com/Eduardo-exe/viscoelastic-segmentation-the-well)
- **Branch:** `master`
- **Commits principais:**
  - `1bfd7e0` — Setup inicial do pipeline
  - `637d43f` — Grid completo, correções de auditoria, piloto 256px, relatório
  - `50d409b` — Relatório final
  - `e1d02bc` — README.md
  - `07864ab` — Remover `relatorio/` do versionamento
