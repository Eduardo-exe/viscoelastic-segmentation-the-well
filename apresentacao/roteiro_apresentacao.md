# Roteiro de apresentação — Segmentação viscoelástica

**Artigo:** Segmentação semântica de instabilidades elasto-inerciais em escoamento viscoelástico de canal 2D — U-Net × SegFormer × Mask2Former com avaliação *out-of-distribution*

**Apresentadores:** Eduardo · Gabriel · Herick  
**Duração-alvo:** 14–16 min (flexível 12–20)  
**Slides:** 19 slides (1–3, 3B, 4–18), ~45–50 s cada

> **Estrutura:** 3 blocos conforme orientação do professor.  
> Cada slide tem **quem fala**, o **tempo** e **falas** (frases diretas, não ler o slide).

---

## Bloco 1 — Eduardo · Introdução + Fluido + Dataset (~5 min, slides 1–6)

*Caráter de justificativa: por que esse problema importa e o que são esses fluidos.*

### Slide 1 — Capa · ~20 s
- Bom dia, somos Eduardo, Gabriel e Herick, disciplina de Processamento de Imagens.
- Vamos falar de segmentação semântica aplicada a um problema de física de fluidos.
- Spoiler: um modelo clássico ganhou dos *Transformers* — e vamos explicar por quê.

### Slide 2 — Motivação / Justificativa · ~50 s
- Soluções de polímero diluído escoando num canal criam instabilidades **puramente elásticas e elasto-inerciais**, que não existem em fluidos comuns.
- Isso gera estados caóticos: a **turbulência elasto-inercial (EIT)** e os regimes de **ponta de flecha** (arrowhead — AH, e o caótico CAR).
- Identificar automaticamente **onde** as cadeias poliméricas estão muito esticadas serve para diagnóstico de simulações, redução de modelos e análise estatística.
- **Justificativa:** até então, ninguém formulou isso como segmentação semântica supervisionada com avaliação controlada e reprodutível.

### Slide 3 — O problema e nossa proposta · ~45 s
- Nós tratamos um problema de mecânica dos fluidos como **segmentação semântica supervisionada** de campos físicos — classificação binária por pixel.
- Pergunta central: arquiteturas de visão computacional conseguem marcar essas regiões — e **generalizam** para estados físicos que nunca viram?
- Projeto fatorial comparando três arquiteturas: U-Net, SegFormer e Mask2Former.

### Slide 3B — Sobre o fluido · campos originais 512×512 · ~55 s
- **Core da fundamentação matemática:** usamos o modelo **FENE-P**, que acopla Navier–Stokes à evolução de um **tensor de conformação polimérica C**.
- A equação governa como as cadeias do polímero se esticam e relaxam durante o escoamento.
- Esses campos são os dados brutos que alimentam nossas redes — aqui mostramos a componente C_xx em resolução nativa 512×512.
- **Onde é usado:** redução de arrasto turbulento em dutos, microfluídica em baixo Re, extrusão de polímeros.

### Slide 4 — Dados: coleção *The Well* · ~50 s
- Usamos o conjunto `viscoelastic_instability` da coleção *The Well* — simulação FENE-P em canal 2D.
- São **7 regimes físicos**, campos originais 512×512 reduzidos para **128×128** (sem ampliar).
- Subconjunto de **~23 GB**, **2.900 quadros**, com **5 canais**: pressão, velocidades u e v, e C_xx, C_yy.
- As configurações do dataset estão detalhadas no artigo (Seção 2).

### Slide 5 — *Ground truth* físico · ~40 s
- Não há rótulo humano: o alvo é definido por um **critério físico**.
- Marcamos como primeiro plano os pixels onde o **traço do tensor**, tr(**C**) = C_xx + C_yy, ultrapassa o **percentil 75** daquele quadro.
- Isso mantém ~25% de primeiro plano e torna o critério comparável entre regimes.

### Slide 6 — O teste é *out-of-distribution* · ~45 s
- Detalhe crucial do protocolo: treinamos em **apenas 3 regimes** (1.540 quadros), mas **testamos nos 7**.
- Os regimes **CAR** e **EIT** nunca aparecem no treino — avaliação OOD real.
- É assim que medimos se o modelo **generaliza** entre estados físicos distintos.
- *Transição:* "O Gabriel vai explicar como montamos tudo e quais técnicas usamos."

---

## Bloco 2 — Gabriel · Metodologia + Código + Arquiteturas (~5 min, slides 7–10)

*Projeto experimental, as 2 técnicas de pré e 1 de pós em destaque, visão rápida das arquiteturas.*

### Slide 7 — Projeto experimental fatorial · ~55 s
- Cruzamos **10 pré-processamentos × 3 arquiteturas = 30 treinamentos**.
- Para cada modelo avaliamos **6 pós-processamentos** (base + Q1–Q5) → **180 avaliações** no total.
- Tudo com **semente única (seed=42)**, **20 épocas**, numa GPU modesta: **RTX 2060 de 6 GB** com precisão mista (AMP FP16).
- **Crucial no código:** isolamento por `trajectory_lengths` (evita vazamento entre simulações na EMA e métricas temporais) e agregação **FP32** sem `autocast` no Mask2Former (evita *overflow* em FP16).

### Slide 8 — Pré-processamento: destaque P4 e P9 · ~50 s
- Testamos 10 variantes: 5 normalizações e 5 filtros.
- **P4 (Min-Max):** normalização simples que maximiza o desempenho da U-Net e do SegFormer — coloca todos os canais em [0,1].
- **P9 (Perona–Malik / difusão anisotrópica):** suaviza ruído mas **preserva as bordas** dos filamentos — estabiliza o Mask2Former, que é mais sensível a ruído.
- Essas duas se destacaram: P4 pela simplicidade e P9 pela robustez em preservar estruturas finas.

### Slide 9 — As três arquiteturas (rápido) · ~50 s
- Para a disciplina de PDI: todas recebem uma imagem multicanal 128×128 e produzem um mapa binário.
- **U-Net:** convolucional com *skip connections* — 7,76 M parâmetros, 1,94 ms/quadro. Boa em detalhes finos.
- **SegFormer MiT-B0:** *Transformer* hierárquico, a mais leve (3,72 M), atenção multiescala.
- **Mask2Former Swin:** estado da arte em imagens naturais (68,72 M parâmetros, 1,6 GB VRAM) — mas aqui foi a pior.

### Slide 10 — Pós-processamento: destaque Q5 · ~45 s
- Operamos sobre os mapas de probabilidade, **sem re-treinar** as redes.
- Q1 otimiza o limiar; Q2/Q3 são morfológicos (abertura/fechamento); Q4 filtra componentes conexos.
- **Q5 (média temporal / EMA):** a técnica de pós mais relevante — suaviza oscilações frame-a-frame usando uma média exponencial, **sem perder acurácia** de segmentação.
- Calibrados na **validação** e congelados antes do teste.
- *Transição:* "O Herick vai mostrar como medimos e o que encontramos."

---

## Bloco 3 — Herick · Métricas + Resultados + Conclusão (~5 min, slides 11–18)

*Teoria das métricas, resultados quantitativos e qualitativos, fechamento.*

### Slide 11 — Métricas de avaliação (teoria) · ~55 s
- **IoU (Intersection over Union):** VP / (VP+FP+FN) — mede a sobreposição real entre predição e *ground truth*. É a métrica principal em segmentação.
- **Dice:** 2·VP / (2·VP+FP+FN) — relacionada ao IoU mas menos punitiva. Muito usada em segmentação médica.
- **Precisão:** VP / (VP+FP) — pureza, o quanto das predições é correto.
- **Recall:** VP / (VP+FN) — cobertura, o quanto do alvo foi encontrado.
- Cada uma mostra um ângulo diferente; em dados desbalanceados (25% positivo), nenhuma isolada conta tudo.
- Métricas temporais: IoU entre quadros consecutivos, variação de área, deslocamento de centroide — com **isolamento por trajetória**.

### Slide 12 — Resultado principal: U-Net vence · ~55 s
- A **U-Net** foi a melhor: **IoU 0,9156** e **Dice 0,9560** (configuração P4 + Q1).
- Bem à frente: SegFormer 0,7493, Mask2Former 0,6671.
- Por quê? O alvo é fino e filamentar; o **viés convolucional** e as *skip connections* preservam esse detalhe, enquanto os *Transformers* treinados do zero em 20 épocas não convergem bem.

### Slide 13 — Queda *out-of-distribution* · ~55 s
- Nos regimes vistos (AH) todas acertam quase tudo: IoU ≈ 0,99.
- Nos regimes **OOD** CAR e EIT despenca: U-Net cai para **~0,86**, SegFormer ~0,67, Mask2Former ~0,58.
- Mesmo o melhor modelo tem um **limite claro de generalização** entre estados físicos.
- **Figura:** IoU por regime físico, faixa amarela = presente no treino.

### Slide 14 — Olhando as máscaras · ~45 s
- Em AH as três quase coincidem com o *ground truth*.
- Em CAR e EIT, os *Transformers* acumulam **falsos positivos e negativos nas bordas** dos filamentos; a U-Net mantém as faixas finas.
- O *overlay* com cores mostra VP (branco), FP (laranja) e FN (azul).

### Slide 15 — Ablação do pós-processamento · ~45 s
- Q1 (limiar) e Q4 (componentes) **mantêm a acurácia**.
- Q2/Q3 (abertura/fechamento morfológico) **degradam** os filamentos finos: IoU cai para 0,824/0,844.
- **Q5 (EMA temporal):** estabilidade temporal sobe de 0,44 para 0,52 sem perder acurácia.
- Conclusão: morfologia agressiva é ruim para alvo fino; filtro temporal é a aposta certa.

### Slide 16 — Piloto de resolução: 128 vs 256 · ~40 s
- Subindo para 256×256: IoU vai de 0,9150 para **0,9573** (+0,042).
- Custo: latência **3,6×** maior, VRAM **+56%**.
- **128 px é o bom compromisso** para varredura; 256 fica reservado para configuração final.

### Slide 17 — Conclusões · ~50 s
- **U-Net é a escolha:** melhor acurácia, menor latência (1,94 ms), memória moderada — ideal para hardware modesto.
- Existe uma **degradação OOD real** em regimes caóticos — limite de generalização entre estados físicos.
- **Limitações:** *ground truth* por limiar, seed única, modelos do zero.
- **Futuro:** pré-treino dos Transformers, múltiplas sementes, perdas com restrições físicas.

### Slide 18 — Referências · ~15 s
- Referências na tela. Código, predições e métricas disponíveis no repositório.
- Obrigado! Perguntas?

---

## Perguntas prováveis da banca (preparo rápido)

| Pergunta | Resposta-chave |
|----------|----------------|
| **Por que não deu vantagem ao Mask2Former?** | Treinado do zero, só 20 épocas, 100 consultas disputando filamentos finos — paradigma de máscara não casa com alvo fino nesse orçamento computacional. |
| **Por que seed única?** | Restrição de GPU (RTX 2060 6 GB); reportamos variação entre **regimes físicos** em vez de intervalos multi-seed. |
| **O ground truth não é circular?** | Derivado de critério físico (tr(C) > P75) congelado antes do treino; medimos reprodução desse critério e declaramos como limitação. |
| **P4 é só Min-Max, muito simples?** | Exatamente: o ponto é que normalização sofisticada não agrega; a simplicidade do Min-Max demonstra que a rede aprende o contraste das estruturas por si. |
| **Dá para usar em produção?** | Sim na U-Net (1,94 ms, 337 MB); cautela com regimes OOD. |
| **Por que P9 ajuda o Mask2Former?** | Perona–Malik suaviza ruído sem borrar bordas → Mask2Former é mais sensível a ruído de fundo, então a difusão anisotrópica estabiliza suas consultas de máscara. |
| **Q5 não causa atraso temporal?** | A EMA com α=0.3 reage rápido (peso de 70% no frame atual); o trade-off é mínimo e o ganho em estabilidade é claro. |

---

## Distribuição de tempo

| Bloco | Apresentador | Slides | Tempo |
|-------|-------------|--------|-------|
| 1 — Intro + Fluido + Dataset | Eduardo | 1–6 | ~5 min |
| 2 — Metodologia + Código + Arquiteturas | Gabriel | 7–10 | ~5 min |
| 3 — Métricas + Resultados + Conclusão | Herick | 11–18 | ~5 min |
| **Total** | | **19 slides** | **~15 min** |
