// Run with Node.js and mathjax-full@3.2.2. Equation sources use amsmath.
const fs = require('node:fs');
const {mathjax} = require('mathjax-full/js/mathjax.js');
const {TeX} = require('mathjax-full/js/input/tex.js');
const {SVG} = require('mathjax-full/js/output/svg.js');
const {liteAdaptor} = require('mathjax-full/js/adaptors/liteAdaptor.js');
const {RegisterHTMLHandler} = require('mathjax-full/js/handlers/html.js');
require('mathjax-full/js/input/tex/ams/AmsConfiguration.js');

const adapter = liteAdaptor();
RegisterHTMLHandler(adapter);
const doc = mathjax.document('', {
  InputJax: new TeX({packages: ['base', 'ams']}),
  OutputJax: new SVG({fontCache: 'none'})
});
const width = 640;
function typeset(tex) {
  const svg = adapter.innerHTML(doc.convert(tex, {display: true}));
  if (svg.includes('merror')) throw Error(tex);
  const [, , w, h] = svg.match(/viewBox="([^"]+)"/)[1].split(' ').map(Number);
  // MathJax uses 1000 units per em. Set both the text and the tag in 19 px.
  return {w: w * .019, h: h * .019, content: svg.slice(svg.indexOf('>')+1, -6),
          view: svg.match(/viewBox="([^"]+)"/)[1]};
}
const source = fs.readFileSync(__dirname + '/equations.tex', 'utf8');
const pattern = /\\begin\{equation\}([\s\S]*?)\\tag\{(\d+)\}\s*\\end\{equation\}/g;
for (const [, tex, n] of source.matchAll(pattern)) {
  const body = typeset(tex.trim()), tag = typeset('('+n+')');
  const height = Math.ceil(Math.max(body.h,tag.h)) + 18;
  function place(item, x) {
    return `<svg x="${x}" y="${(height-item.h)/2}" width="${item.w}" height="${item.h}" viewBox="${item.view}" overflow="visible">${item.content}</svg>`;
  }
  if ((width-body.w)/2 < tag.w+24) throw Error('Equation too wide: '+n);
  const result = `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">
<style>svg{color:#1f2328}@media(prefers-color-scheme:dark){svg{color:#e6edf3}}</style>
${place(body,(width-body.w)/2)}
${place(tag,width-tag.w-10)}
</svg>\n`;
  fs.writeFileSync(__dirname+'/figs/eq-'+n.padStart(2,'0')+'.svg',result);
}
