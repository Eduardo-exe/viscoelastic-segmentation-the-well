---
tags:
  - projeto-pdi
  - deep-learning
  - segmentacao
  - the-well
  - viscoelastic
aliases:
  - Projeto PDI - Segmentação The Well
updated: 2026-11-25
---

# 🧠 Memória do Projeto — Segmentação 2D no Benchmark The Well

> Nota de contexto compactado para retomada rápida de sessões sem consumo excessivo de tokens.

## 1. Objetivo e Escopo Atual (Protocolo Oficial da Turma)
- **Tema:** Segmentação semântica 2D de sistemas físicos no benchmark *The Well* (Polymathic AI).
- **Dataset principal do grupo:** `viscoelastic_instability` (regime inicial testado: Arrowhead `AH`).
- **Protocolo oficial:** `/home/eduardo-exe/Projetos/Projeto PDI/protocolo_segmentacao_the_well (1).md`
  - **11 datasets** (inclui `viscoelastic_instability` e `viscoelastic_instability_v2` como entradas separadas).
  - **10 pré-processamentos** ($P_1$–$P_{10}$):
    - Numéricos: $P_1$ Z-score, **$P_2$ RMS** (novo!), $P_3$ Robust, **$P_4$ Min-Max**, **$P_5$ Percentile Clipping** (Log Transform removido).
    - Espaciais (aplicados após Z-score): $P_6$ Gaussiano, $P_7$ Mediana, $P_8$ Bilateral, $P_9$ Difusão Anisotrópica, $P_{10}$ Wavelets.
  - **3 arquiteturas:** `unet` (GroupNorm), `segformer` (MiT-B0), `mask2former`.
  - **5 pós-processamentos + Baseline:** `BASELINE` ($\tau=0.5$), `Q1` Threshold optimization, `Q2` Opening, `Q3` Closing, `Q4` Connected-component filtering, `Q5` Temporal EMA.
  - **Total:** $11 \times 10 \times 3 \times 5 = 1.650$ combinações ($330$ treinamentos; 1 por $(D, P, A)$).
  - **Resolução:** Teto máximo **128 px** na maior dimensão (`downsample_to_max_dim`, bilinear + antialias nos campos, nearest-neighbor nas máscaras, **sem upscaling**).
  - **Treino:** **20 épocas fixas**, gradient clipping (`1.0`), AMP FP16, seleção de `best_model.pt` na validação.
  - **Pós-processamento:** Hiperparâmetros calibrados na **validação** (`calibrate_on_validation`) e congelados para o **teste**.
  - **Métricas obrigatórias no CSV:** `IoU`, `Dice`, `Precision`, `Recall`, `temporal_iou`, `area_variation`, `centroid_disp`, `latency_ms`, `peak_memory`.

## 2. Infraestrutura e Hardware
- **SO:** CachyOS (Arch Linux).
- **GPU:** NVIDIA GeForce RTX 2060 (6 GB VRAM), CUDA 12.4.
- **Python:** `.venv/bin/python` (3.12.16, PyTorch 2.6, Transformers, `h5py`).
- **Testes automatizados:** `.venv/bin/pytest tests/test_components.py -v` → **9/9 passando** (em 2026-11-25).

## 3. Decisões Técnicas e Correções Importantes
1. **Mask2Former em 128×128 e AMP FP16:**
   - Backbone Swin exige $\ge 224\times 224$: `Mask2FormerWrapper` aplica padding automático até 224 (múltiplo de 32) e recorta a saída de volta para 128×128 (sem upscaling).
   - **Bug resolvido (NaN/inf e gradiente zero):** `einsum` sobre 100 queries com `sigmoid` gerava soma $> 1$, saturando `clamp`/`log` e zerando gradientes. Corrigido agregando diretamente os logits espaciais ponderados (`semantic_logits[:, 1:2] - semantic_logits[:, 0:1]`) dentro de `torch.amp.autocast(enabled=False)`.
   - Com 14 frames de treino sem pré-treino, o Mask2Former (68,7M parâmetros) converge devagar (IoU $\approx 0.262$ com Q5), comportamento esperado em regime few-shot.
2. **Split anti-leakage:** Sempre por trajetórias completas (ex.: `traj0[0:14]` treino, `traj0[14:20]` validação, `traj1` teste no piloto).

## 4. Resultados do Piloto Atualizado (`viscoelastic_instability`, AH, 128×128, P1, 20 épocas)
Arquivo: `experiments/pilot_viscoelastic/pilot_results.csv`

| Arquitetura | Melhor Pós-Proc. | IoU | Dice | Latência (ms/frame) | VRAM Pico |
|---|---|---:|---:|---:|---:|
| **U-Net** | Q1 / Q3 ($\tau=0.4$) | **0,9906** | **0,9953** | 2,30 ms | 213,6 MB |
| **SegFormer** | Q1–Q4 ($\tau=0.65$) | **0,9732** | **0,9864** | 4,66 ms | 102,9 MB |
| **Mask2Former** | Q5 ($\alpha=0.5, \tau=0.65$) | **0,2620** | **0,4153** | 27,46 ms | 1597,2 MB |

## 5. Arquivos Principais do Repositório
- `src/data/well_loader.py` — Leitor HDF5 + `downsample_to_max_dim(max_dim=128)`
- `src/data/ground_truth/viscoelastic.py` — `generate_polymer_stretch_ground_truth` ($\text{tr}(C) > P_{75}$)
- `src/preprocessing/numerical.py` — $P_1$–$P_5$ ($P_2$ = RMS)
- `src/preprocessing/spatial.py` — $P_6$–$P_{10}$
- `src/models/mask2former_wrapper.py` — Padding 224px + agregação FP32 estável
- `src/pipeline/trainer.py` — 20 épocas, `best_model.pt`, `grad_clip=1.0`, latência e VRAM
- `src/pipeline/grid_evaluator.py` — `calibrate_on_validation` + `BASELINE` + `Q1`–`Q5`
- `src/runner/run_experiment.py` — Orquestrador train/val/test
- `scripts/pilot_viscoelastic.py` — Script do piloto
- `relatorio/relatorio_parcial.tex` / `.pdf` — Relatório parcial atualizado

## 6. Próximos Passos
- [ ] Rodar os demais pré-processamentos ($P_2$–$P_{10}$) em `viscoelastic_instability` (e regimes EIT/CAR).
- [ ] Baixar os demais datasets do protocolo (usar `BypassSandbox` para rede).
- [ ] Implementar geradores de GT faltantes (`rayleigh_benard`, `shear_flow`, etc.).
- [ ] Executar a matriz completa ($330$ treinamentos / $1.650$ avaliações) e consolidar relatório final.
