// Builds the documentation site from docs/*.md into one self-contained HTML
// file (build/docs/index.html). Pages are routed on the URL hash (#page or
// #page--heading), so the same file works on GitHub Pages, from disk, or
// embedded anywhere.
//
//   node scripts/build-docs.mjs [outDir]
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Marked } from 'marked';
import hljs from 'highlight.js/lib/core';
import typescript from 'highlight.js/lib/languages/typescript';
import javascript from 'highlight.js/lib/languages/javascript';
import python from 'highlight.js/lib/languages/python';
import bash from 'highlight.js/lib/languages/bash';
import json from 'highlight.js/lib/languages/json';

hljs.registerLanguage('ts', typescript);
hljs.registerLanguage('tsx', typescript);
hljs.registerLanguage('js', javascript);
hljs.registerLanguage('python', python);
hljs.registerLanguage('sh', bash);
hljs.registerLanguage('json', json);

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const docsDir = join(root, 'docs');
const outDir = resolve(root, process.argv[2] ?? 'build/docs');
const pkg = JSON.parse(readFileSync(join(root, 'package.json'), 'utf8'));
const repoUrl = 'https://github.com/benjaminharringtonrose/react-native-forest';
const siteUrl = pkg.homepage;

// Sidebar order. Each id is a docs/<id>.md file and the page's hash route.
const ORDER = [
  'introduction',
  'installation',
  'quick-start',
  'example-app',
  'exporting-models',
  'loading-models',
  'predicting',
  'missing-and-categorical',
  'async-and-threads',
  'api-reference',
  'supported-models',
  'troubleshooting',
  'performance',
  'compared-with-onnx',
  'how-it-works',
  'contributing',
];

const esc = (s) =>
  String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
const slug = (s) =>
  s
    .toLowerCase()
    .replace(/<[^>]+>/g, '')
    .replace(/&[a-z]+;|&#\d+;/g, '')
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '');
const plain = (html) =>
  html
    .replace(/<[^>]+>/g, ' ')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&amp;/g, '&')
    .replace(/\s+/g, ' ')
    .trim();

function parseFrontMatter(src, file) {
  const m = /^---\n([\s\S]*?)\n---\n/.exec(src);
  if (!m) throw new Error(`${file}: missing front matter`);
  const meta = {};
  for (const line of m[1].split('\n')) {
    const i = line.indexOf(':');
    if (i > 0) meta[line.slice(0, i).trim()] = line.slice(i + 1).trim();
  }
  return { meta, body: src.slice(m[0].length) };
}

const pages = ORDER.map((id) => {
  const file = `docs/${id}.md`;
  const { meta, body } = parseFrontMatter(readFileSync(join(docsDir, `${id}.md`), 'utf8'), file);
  if (!meta.title || !meta.group) throw new Error(`${file}: front matter needs title and group`);

  const headings = []; // { depth, text, id }
  const seen = new Set();
  const marked = new Marked({
    gfm: true,
    renderer: {
      heading({ tokens, depth }) {
        const inner = this.parser.parseInline(tokens);
        if (depth === 1) return id === 'introduction' ? '' : `<h1>${inner}</h1>\n`;
        let anchor = slug(inner);
        for (let n = 2; seen.has(anchor); n++) anchor = `${slug(inner)}-${n}`;
        seen.add(anchor);
        const full = `${id}--${anchor}`;
        headings.push({ depth, text: plain(inner), id: full });
        return `<h${depth} id="${full}"><a class="hl" href="#${full}">${inner}</a></h${depth}>\n`;
      },
      code({ text, lang }) {
        const language = (lang || '').trim();
        const body = hljs.getLanguage(language)
          ? hljs.highlight(text, { language }).value
          : esc(text);
        return `<div class="code"><button class="copy" type="button">Copy</button><pre><code>${body}</code></pre></div>\n`;
      },
      link({ href, title, tokens }) {
        const inner = this.parser.parseInline(tokens);
        const t = title ? ` title="${esc(title)}"` : '';
        if (href.startsWith('#')) return `<a href="${esc(href)}"${t}>${inner}</a>`;
        return `<a href="${esc(href)}"${t} target="_blank" rel="noopener">${inner}</a>`;
      },
    },
  });
  let html = marked.parse(body);
  html = html.replace(/<table>/g, '<div class="scroll tbl"><table>').replace(/<\/table>/g, '</table></div>');
  return { id, title: meta.title, group: meta.group, html, headings };
});

// --- Check every internal link points at a real page or heading. ----------
const anchors = new Set(pages.flatMap((p) => [p.id, ...p.headings.map((h) => h.id)]));
const broken = [];
for (const p of pages) {
  for (const m of p.html.matchAll(/href="#([^"]*)"/g)) {
    if (!anchors.has(m[1])) broken.push(`${p.id}: #${m[1]}`);
  }
}
if (broken.length) {
  console.error('Broken internal links:\n  ' + broken.join('\n  '));
  process.exit(1);
}

// --- Search index: one entry per page section. -----------------------------
const index = [];
for (const p of pages) {
  const parts = p.html.split(/(?=<h[23] id=")/);
  for (const part of parts) {
    const h = /^<h[23] id="([^"]+)">/.exec(part);
    const heading = h ? p.headings.find((x) => x.id === h[1]) : null;
    const text = plain(part.replace(/<div class="code">[\s\S]*?<\/div>/g, ' ')).slice(0, 600);
    index.push({ p: p.id, id: heading ? heading.id : p.id, t: heading ? heading.text : p.title, pt: p.title, x: text });
  }
}

// --- Hero for the introduction page. ---------------------------------------
// A small boosted tree with the path one row takes, labelled in place.
const hero = `
<section class="hero">
  <div class="hero-text">
    <h1>XGBoost and LightGBM, running inside your React Native app</h1>
    <p class="lede">Load the model files your data science team already exports and score them on the device, in C++ over JSI. You get the same numbers as Python, in microseconds, with no server.</p>
    <div class="cta">
      <a class="btn primary" href="#quick-start">Quick start</a>
      <a class="btn" href="#api-reference">API reference</a>
    </div>
    <div class="code hero-code"><button class="copy" type="button">Copy</button><pre><code>npm install react-native-forest</code></pre></div>
  </div>
  <figure class="hero-fig" aria-label="One row walking a boosted tree">
    <svg viewBox="0 0 520 380" role="img">
      <title>One feature row walks a tree: income_k below 42 goes left, late payments at least 2 goes right, reaching a leaf worth plus 0.41; leaves from every tree are summed and passed through a sigmoid to give probability 0.19.</title>
      <g class="edges">
        <path d="M260 62 L140 150"  class="on"/>
        <path d="M260 62 L380 150"/>
        <path d="M140 182 L75 270"/>
        <path d="M140 182 L205 270" class="on"/>
        <path d="M380 182 L315 270"/>
        <path d="M380 182 L445 270"/>
      </g>
      <g class="nodes">
        <g class="on"><rect x="180" y="30" width="160" height="40" rx="8"/><text x="260" y="55">income_k &lt; 42</text></g>
        <g class="on"><rect x="50" y="150" width="180" height="40" rx="8"/><text x="140" y="175">late_payments ≥ 2</text></g>
        <g><rect x="290" y="150" width="180" height="40" rx="8"/><text x="380" y="175">utilization &lt; 0.6</text></g>
        <g class="leaf"><rect x="30" y="270" width="90" height="36" rx="18"/><text x="75" y="293">−0.12</text></g>
        <g class="leaf on"><rect x="160" y="270" width="90" height="36" rx="18"/><text x="205" y="293">+0.41</text></g>
        <g class="leaf"><rect x="270" y="270" width="90" height="36" rx="18"/><text x="315" y="293">−0.33</text></g>
        <g class="leaf"><rect x="400" y="270" width="90" height="36" rx="18"/><text x="445" y="293">+0.08</text></g>
      </g>
      <text class="edge-l" x="178" y="104">yes</text>
      <text class="edge-l" x="186" y="232">yes</text>
      <text class="sum" x="260" y="352">Σ 150 trees → σ → p = 0.19</text>
    </svg>
  </figure>
</section>
<div class="facts">
  <div><b>1.35×</b><span>faster than XGBoost's own C++ predictor: 3.6 µs per row with 500 trees, single thread</span></div>
  <div><b>1.7e-7</b><span>largest difference from Python's <code>predict()</code> in the example app</span></div>
  <div><b>0</b><span>runtime dependencies: its own parser, no libxgboost or liblightgbm</span></div>
</div>`;

// --- Assemble. ---------------------------------------------------------------
const groups = [];
for (const p of pages) {
  let g = groups.find((x) => x.name === p.group);
  if (!g) groups.push((g = { name: p.group, pages: [] }));
  g.pages.push(p);
}
const nav = groups
  .map(
    (g) =>
      `<div class="grp"><h2>${esc(g.name)}</h2>${g.pages
        .map((p) => `<a href="#${p.id}" data-p="${p.id}">${esc(p.title)}</a>`)
        .join('')}</div>`
  )
  .join('');

const articles = pages
  .map((p, i) => {
    const prev = pages[i - 1];
    const next = pages[i + 1];
    const toc = p.headings.filter((h) => h.depth === 2);
    return `<article id="${p.id}" data-title="${esc(p.title)}" hidden>
${p.id === 'introduction' ? hero : ''}
<div class="page"><div class="prose">${p.html}
<nav class="pn">${prev ? `<a href="#${prev.id}"><small>Previous</small>${esc(prev.title)}</a>` : '<span></span>'}${
      next ? `<a class="nx" href="#${next.id}"><small>Next</small>${esc(next.title)}</a>` : ''
    }</nav></div>
${toc.length > 1 ? `<aside class="toc"><h2>On this page</h2>${toc.map((h) => `<a href="#${h.id}">${esc(h.text)}</a>`).join('')}</aside>` : ''}
</div></article>`;
  })
  .join('\n');

const css = readFileSync(join(docsDir, 'site', 'style.css'), 'utf8');
const js = readFileSync(join(docsDir, 'site', 'app.js'), 'utf8');

const html = `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>react-native-forest docs</title>
<meta name="claude:search" content="Documentation website for react-native-forest, a React Native library that runs XGBoost and LightGBM gradient-boosted tree models on the device over JSI. Readers browse guides, an API reference, supported models, performance notes and troubleshooting from a sidebar, with search. Styled like an engineering datasheet with a cobalt title strip.">
<meta name="description" content="${esc(pkg.description)}">
<link rel="canonical" href="${esc(siteUrl)}">
<meta property="og:type" content="website">
<meta property="og:title" content="react-native-forest">
<meta property="og:description" content="${esc(pkg.description)}">
<meta property="og:url" content="${esc(siteUrl)}">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&family=Space+Grotesk:wght@500;600&display=swap">
<style>
${css}
</style>
</head>
<body>
<header class="bar">
  <button class="menu" type="button" aria-label="Menu" aria-expanded="false" aria-controls="side"><span></span></button>
  <a class="brand" href="#introduction">react-native-forest <small>v${esc(pkg.version)}</small></a>
  <div class="search">
    <input id="q" type="search" placeholder="Search docs" autocomplete="off" aria-label="Search docs" aria-controls="results">
    <div id="results" role="listbox" hidden></div>
  </div>
  <a class="gh" href="${repoUrl}" target="_blank" rel="noopener">GitHub</a>
</header>
<div class="shell">
  <nav id="side" class="side" aria-label="Documentation">${nav}</nav>
  <main id="main">
${articles}
  </main>
</div>
<footer class="foot">react-native-forest ${esc(pkg.version)} · MIT licence · <a href="${repoUrl}" target="_blank" rel="noopener">Source on GitHub</a></footer>
<script>
{
const INDEX = ${JSON.stringify(index).replace(/</g, '\\u003c')};
${js}
}
</script>
</body>
</html>
`;

mkdirSync(outDir, { recursive: true });
writeFileSync(join(outDir, 'index.html'), html);
writeFileSync(join(outDir, '.nojekyll'), '');
console.log(
  `docs: ${pages.length} pages, ${index.length} search entries, ${(html.length / 1024).toFixed(0)} KB → ${join(outDir, 'index.html')}`
);
