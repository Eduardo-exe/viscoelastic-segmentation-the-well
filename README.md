# Segmentação de Sistemas Físicos 2D com Deep Learning (*The Well*)

**Grupo 11:** Eduardo, Gabriel e Herick  
**Dataset:** `viscoelastic_instability` (*Multistability of viscoelastic fluids in a 2D channel flow*) — [The Well (Polymathic AI)](https://polymathic-ai.org/the_well/) | [Hugging Face](https://huggingface.co/datasets/polymathic-ai/viscoelastic_instability)

---

## Visão Geral

Este repositório implementa e executa integralmente o protocolo experimental de segmentação semântica de campos físicos 2D aplicado ao sistema **`viscoelastic_instability`** (escoamento viscoelástico polimérico FENE-P em canal 2D, $Re = 1000$, $Wi = 50$, $\beta = 0{,}9$, $L_{\max} = 70$).

O *ground truth* físico segmenta regiões de alta extensão polimérica definidas pelo traço do tensor de conformação:
$$\text{tr}(\mathbf{C}^*) = C_{xx}^* + C_{yy}^* > P_{75}$$

### Escopo Executado

- **Subconjunto oficial:** ~23,0 GB (dentro do teto de 25 GB), preservando os *splits* oficiais por trajetória sem vazamento temporal (`1.540` quadros de treino em 3 regimes; `680` de validação e `680` de teste cobrindo todos os **7 regimes físicos** — `AH`, `CAR`, `EIT`, `transtochaos_EIT_L`, `transtochaos_EIT_SAR`, `transtononchaos_EIT_L`, `transtononchaos_EIT_SAR`).
- **Resolução espacial:** redução proporcional de `512×512` para **`128×128` px** (bilinear com *antialiasing* nos campos, *nearest-neighbor* nas máscaras, sem *upscaling*), validada por um **piloto comparativo em `256×256` px**.
- **Matriz experimental:** **10 pré-processamentos** ($P_1$–$P_{10}$) $\times$ **3 arquiteturas** (U-Net, SegFormer, Mask2Former) $\times$ **6 condições de pós-processamento** ($\text{BASELINE} + Q_1\text{--}Q_5$ calibrados na validação e congelados para o teste) = **30 treinamentos** (20 épocas fixas, `best_model.pt` na validação) e **180 avaliações**.
- **Isolamento temporal:** filtro EMA ($Q_5$) e métricas de estabilidade temporal calculados respeitando estritamente as fronteiras entre trajetórias.

---

## Principais Resultados (`128×128` px, 180 avaliações)

| Arquitetura | Melhor Config. | IoU (fg) | mIoU Macro | Dice (fg) | IoU Temp. | Latência (ms) | VRAM Pico |
|---|---|---:|---:|---:|---:|---:|---:|
| **U-Net** | $P_4$ (MinMax) + $Q_1$ | **0,9156** | **0,9431** | **0,9560** | 0,3595 | **1,96** | 340,4 MB |
| **SegFormer** | $P_4$ (MinMax) + $Q_4$ | 0,7493 | 0,8272 | 0,8567 | 0,3697 | 2,58 | **138,3 MB** |
| **Mask2Former** | $P_9$ (Dif. Anis.) + $Q_2$ | 0,6671 | 0,7643 | 0,8003 | **0,4081** | 27,95 | 1595,9 MB |

- **Generalização *out-of-distribution*:** treinada apenas em 3 regimes, a U-Net ($P_4 + Q_1$) manteve **IoU = 0,8625** em `CAR` e **IoU = 0,8609** em `EIT` (regimes turbulentos não vistos no treino).
- **Piloto de Resolução (`256×256` px, U-Net + $P_4$):** atingiu **IoU = 0,9588** ($Q_5$, Dice = 0,9790), com latência de **6,98 ms/quadro** e **531,1 MB** de VRAM, confirmando que `128×128` preserva as estruturas físicas relevantes com $3{,}56\times$ menor latência.

---

## Estrutura do Repositório

```text
Projeto PDI/
├── configs/datasets/viscoelastic_instability/  # Metadados e estatísticas YAML
├── data/processed/viscoelastic_instability_128/manifest.json  # Índice oficial das trajetórias
├── experiments/
│   ├── viscoelastic_25gb/
│   │   ├── master_results.csv                  # 180 avaliações completas (esquema do protocolo)
│   │   └── per_regime_and_class_metrics.csv    # Métricas por classe e pelos 7 regimes
│   └── resolution_pilot_256/master_results.csv # Resultados do piloto 256x256
├── relatorio/
│   ├── relatorio_final.pdf                     # Relatório final compilado (16 páginas)
│   ├── relatorio_final.tex                     # Fonte LaTeX
│   └── figs/                                   # Gráficos e visualizações geradas
├── scripts/
│   ├── download_viscoelastic_25gb.py           # Download oficial (~23 GB) via Hugging Face
│   ├── prepare_viscoelastic_128.py             # Cache 128x128 e manifest.json
│   ├── run_viscoelastic_full.py                # Execução completa dos 30 treinamentos (auto-resume)
│   ├── recompute_audit_fixes.py                # Recálculo temporal por trajetória e por regime
│   ├── run_resolution_pilot_256.py             # Piloto comparativo 256x256 (mmap_mode='r')
│   └── generate_viscoelastic_25gb_figures.py   # Geração dos gráficos do relatório
├── src/
│   ├── data/                                   # Loader HDF5 e geradores de ground truth
│   ├── preprocessing/                          # P1-P5 (numéricos) e P6-P10 (espaciais)
│   ├── models/                                 # U-Net, SegFormer e Mask2Former
│   ├── postprocessing/                         # Q1-Q4 (morfológicos/componentes) e Q5 (EMA)
│   ├── metrics/                                # Métricas espaciais e temporais
│   ├── pipeline/                               # Trainer (AMP FP16) e avaliador de grid
│   └── runner/                                 # Orquestrador principal
└── tests/test_components.py                    # 10 testes unitários automatizados
```

---

## Como Reproduzir

```bash
# 1. Ativar ambiente virtual e validar testes (10/10)
source .venv/bin/activate
PYTHONPATH=. pytest -q tests/test_components.py

# 2. Baixar subconjunto oficial (~23 GB) e preparar cache 128x128
PYTHONPATH=. python scripts/download_viscoelastic_25gb.py
PYTHONPATH=. python scripts/prepare_viscoelastic_128.py

# 3. Executar o grid completo (30 treinamentos / 180 avaliações, com auto-resume)
PYTHONPATH=. python scripts/run_viscoelastic_full.py

# 4. Gerar figuras e compilar relatório final
PYTHONPATH=. python scripts/generate_viscoelastic_25gb_figures.py
cd relatorio && pdflatex relatorio_final.tex && pdflatex relatorio_final.tex
```

---

## Entregáveis Principais

- **Relatório Final (PDF):** [`relatorio/relatorio_final.pdf`](relatorio/relatorio_final.pdf)
- **Tabela Master (180 avaliações):** [`experiments/viscoelastic_25gb/master_results.csv`](experiments/viscoelastic_25gb/master_results.csv)
- **Métricas por Regime/Classe:** [`experiments/viscoelastic_25gb/per_regime_and_class_metrics.csv`](experiments/viscoelastic_25gb/per_regime_and_class_metrics.csv)
