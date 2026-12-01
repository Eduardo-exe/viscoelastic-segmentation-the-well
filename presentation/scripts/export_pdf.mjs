/* Exporta a apresentação reveal.js para PDF (16:9, uma página por slide).
   Estratégia: captura cada slide RENDERIZADO NA TELA (onde todo o layout —
   grids, flex, centralização — é fiel) e monta o PDF a partir das imagens.
   Evita o modo ?print-pdf do reveal, cuja paginação em mídia fragmentada
   descarta conteúdo (ex.: 2ª linha de um grid) e desalinha margens.
   Uso:  node scripts/export_pdf.mjs
*/
import puppeteer from 'puppeteer-core';
import { fileURLToPath } from 'node:url';
import { dirname, resolve, join } from 'node:path';
import { existsSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';

const __dirname = dirname(fileURLToPath(import.meta.url));
const root = resolve(__dirname, '..');
const indexUrl = 'file://' + resolve(root, 'index.html');
const outPath = resolve(root, 'output', 'presentation.pdf');

const W = 1280, H = 720;          // tamanho lógico do slide (16:9)

const CHROME_CANDIDATES = [
  '/usr/bin/google-chrome-stable',
  '/usr/bin/google-chrome',
  '/usr/bin/chromium',
  '/usr/bin/chromium-browser',
  process.env.CHROME_PATH
].filter(Boolean);
const chrome = CHROME_CANDIDATES.find(p => existsSync(p));
if (!chrome) { console.error('Chrome não encontrado. Defina CHROME_PATH.'); process.exit(1); }

const tmp = mkdtempSync(join(tmpdir(), 'revpdf-'));

const browser = await puppeteer.launch({
  executablePath: chrome,
  headless: 'new',
  args: ['--no-sandbox', '--disable-gpu', '--font-render-hinting=none', '--force-color-profile=srgb']
});
try {
  const page = await browser.newPage();
  await page.setViewport({ width: W, height: H, deviceScaleFactor: 2 });
  await page.goto(indexUrl, { waitUntil: 'networkidle0', timeout: 60000 });
  await page.evaluate(async () => { if (document.fonts && document.fonts.ready) await document.fonts.ready; });

  // Interface limpa para captura: esconde controles/progresso e corta transições.
  await page.addStyleTag({ content: `
    .reveal .controls, .reveal .progress { display:none !important; }
    .reveal .slides section { transition:none !important; }
    .reveal, .reveal .slides, .reveal .slides section { -webkit-print-color-adjust:exact; print-color-adjust:exact; }
  `});

  const total = await page.evaluate(() => Reveal.getTotalSlides());
  const shots = [];
  for (let i = 0; i < total; i++) {
    await page.evaluate((idx) => Reveal.slide(idx), i);
    await new Promise(r => setTimeout(r, 450));
    await page.evaluate(async () => { if (document.fonts && document.fonts.ready) await document.fonts.ready; });
    // A centralização vertical vem do CSS (.present { display:flex; justify-content:center }).
    const file = join(tmp, `slide-${String(i).padStart(2, '0')}.png`);
    await page.screenshot({ path: file, clip: { x: 0, y: 0, width: W, height: H } });
    shots.push(file);
  }

  // Monta o PDF: cada imagem ocupa exatamente uma página 16:9.
  const html = `<!doctype html><html><head><meta charset="utf-8"><style>
    @page { size:${W}px ${H}px; margin:0; }
    html,body { margin:0; padding:0; background:#08080c; }
    img { display:block; width:${W}px; height:${H}px; page-break-after:always; }
    img:last-child { page-break-after:auto; }
  </style></head><body>${shots.map(f => `<img src="file://${f}">`).join('')}</body></html>`;
  const htmlFile = join(tmp, 'assemble.html');
  writeFileSync(htmlFile, html);

  const page2 = await browser.newPage();
  await page2.goto('file://' + htmlFile, { waitUntil: 'networkidle0' });
  await page2.evaluate(async () => {
    await Promise.all([...document.images].map(im => im.complete ? 1 : new Promise(r => { im.onload = im.onerror = r; })));
  });
  await page2.pdf({
    path: outPath,
    printBackground: true,
    preferCSSPageSize: true,
    margin: { top: '0', right: '0', bottom: '0', left: '0' }
  });
  console.log('PDF gerado em: ' + outPath + ' (' + total + ' páginas)');
} finally {
  await browser.close();
  rmSync(tmp, { recursive: true, force: true });
}
