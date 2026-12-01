# Apresentação — Grupo 11 (reveal.js)

Apresentação em HTML (reveal.js) sobre **segmentação semântica de instabilidades
elasto-inerciais** (U-Net × SegFormer × Mask2Former, avaliação *out-of-distribution*),
com exportação fiel para PDF 16:9.

- **Autores:** Eduardo dos Santos Oliveira · Gabriel Patrick Lima Carneiro · Herick Vinícius Pinheiro da Conceição
- **Disciplina:** EECP0024 — Processamento de Imagens (2026.2 · T01) — CCET/UFMA
- **18 slides**, proporção 16:9, tema escuro frio com acento Arctic Blue.

## Estrutura

```
presentation/
├── index.html              # os 18 slides (conteúdo)
├── css/style.css           # sistema de design (tema reveal customizado)
├── js/main.js              # inicialização do reveal.js
├── vendor/reveal/          # reveal.js 5.1.0 (reveal.css + reveal.js), offline
├── assets/
│   ├── fonts/              # Inter + Manrope (woff2, offline)
│   └── images/             # figuras REAIS do artigo + logo UFMA
├── scripts/export_pdf.mjs  # gera o PDF via Chrome headless
├── output/presentation.pdf # PDF final (16:9, uma página por slide)
└── package.json            # dependência: puppeteer-core
```

## Como abrir no navegador

É preciso servir por HTTP (as fontes/figuras são carregadas por caminho relativo):

```bash
cd presentation
python3 -m http.server 8000
# abra http://localhost:8000/  (navegue com ← → ou Espaço)
```

Abrir o `index.html` direto via `file://` também funciona na maioria dos navegadores.

## Como exportar o PDF de novo

Requer **Node 18+** e o **Google Chrome** instalado (`/usr/bin/google-chrome-stable`;
defina `CHROME_PATH` se estiver em outro caminho).

```bash
cd presentation
npm install          # instala puppeteer-core (uma vez)
npm run export       # gera output/presentation.pdf
```

O script abre `index.html`, navega slide a slide e **captura cada um como imagem
16:9** (exatamente o que aparece na tela), montando o PDF com uma imagem por página
— cada slide vira exatamente **uma página 16:9**, com fundo, cores e layout idênticos
à apresentação.

## Decisões de design

- **Estética editorial escura e fria (Arctic Blue).** Fundo quase preto azulado
  (`#090c12`), acento **arctic blue** (`#38bdf8`) com realces em gelo (`#7dd3fc`) —
  tecnológico, limpo e de alto contraste. Tipografia **Manrope** (títulos) + **Inter** (texto),
  margens generosas e títulos grandes com hierarquia clara. Uma ideia por slide.
- **Fidelidade científica.** Todos os números vêm do artigo/experimentos reais
  (IoU 0,9156 / 0,7493 / 0,6671; parâmetros 7,76/3,72/68,72 M; queda OOD ~0,86/0,67/0,58;
  temporal 0,4444→0,5234; resolução 0,9150→0,9573). Nada foi inventado.
- **Figuras reais do artigo** (IoU por regime, qualitativo multirregime, ablação do
  pós-processamento) exibidas em cartões claros — contraste proposital sobre o fundo escuro.
- **Offline-first.** reveal.js e as fontes são servidos localmente, para o deck e o PDF
  renderizarem igual sem depender de CDN.
- **PDF = HTML.** O PDF é montado capturando cada slide renderizado na tela (uma
  imagem por página 16:9): o que se vê no navegador é exatamente o que sai no PDF.
  O modo `?print-pdf` do reveal foi evitado de propósito — sua paginação em mídia
  fragmentada descartava conteúdo (ex.: 2ª linha de grids) e desalinhava margens.

## Observação

As figuras reais têm fundo claro (vêm do artigo). Se preferir figuras com fundo escuro
para combinar 100% com o tema, dá para regenerá-las a partir de `scripts/generate_article_figures.py`.
