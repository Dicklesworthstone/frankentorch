/**
 * `bun run stills`: draws the share images into media/share/, two per page: 1200 × 630 for Open Graph
 * (LinkedIn, Facebook, Slack, iMessage) and 1200 × 600 for X. The home page's shows the field the build
 * recorded and the guide's shows the training example and what it printed, so every picture is real
 * output. Needs a build first, and Chrome.
 */
import { mkdirSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { chromium } from "playwright-core";
import { highlight, output, snippet } from "./code";
import { DEFAULT, EXTENT, percent } from "./datasets";
import * as facts from "./facts";
import { escape } from "./layout";

const root = resolve(import.meta.dir, "..");
const out = join(root, "out");
const home = readFileSync(join(out, "index.html"), "utf8");
const config = JSON.parse(home.match(/id="ft-config">(.*?)<\/script>/)![1]!);
const run = JSON.parse(readFileSync(join(out, config.run), "utf8"));
const data = JSON.parse(readFileSync(join(out, config.points), "utf8"))[DEFAULT.dataset];
const mark = home.match(/<svg class="mark"[\s\S]*?<\/svg>/)![0];

/** The images every card shares: the page's own fonts, a dark field with a lattice, and a glow. */
const frame = (h: number, body: string, script = "") => `<!doctype html><html><head><meta charset="utf-8"><link rel="stylesheet" href="/site.css"><style>
html,body{margin:0;width:1200px;height:${h}px;overflow:hidden;background:#040705}
body::after{content:none}
.card{position:relative;width:1200px;height:${h}px;overflow:hidden;background:radial-gradient(44rem 34rem at 78% 46%,rgb(255 138 43 / .2),transparent 70%),radial-gradient(30rem 24rem at 4% 100%,rgb(47 211 176 / .12),transparent 70%),#040705}
.card::before{content:"";position:absolute;inset:0;background-image:linear-gradient(rgb(255 177 94 / .06) 1px,transparent 1px),linear-gradient(90deg,rgb(255 177 94 / .06) 1px,transparent 1px);background-size:48px 48px;mask-image:radial-gradient(80% 80% at 30% 30%,#000 20%,transparent 80%);-webkit-mask-image:radial-gradient(80% 80% at 30% 30%,#000 20%,transparent 80%)}
.card::after{content:"";position:absolute;left:0;right:0;bottom:0;height:6px;background:linear-gradient(90deg,#ff5f3a,#ff8a2b 30%,#ffd166 55%,#2fd3b0 85%,#6cc8f7)}
.left{position:absolute;left:68px;top:0;bottom:0;width:560px;display:flex;flex-direction:column;justify-content:center;z-index:2}
.brand{font-size:28px;gap:13px}.brand .mark{width:28px;height:34px}
.pill{display:inline-flex;align-items:center;gap:10px;margin-top:30px;padding:8px 15px;border:1px solid rgb(255 138 43 / .3);border-radius:99px;background:rgb(26 14 4 / .65);font:500 14px/1 var(--mono);letter-spacing:.12em;text-transform:uppercase;color:var(--soft);width:max-content}
.dot{width:9px;height:9px;border-radius:50%;background:#2fd3b0;box-shadow:0 0 0 4px rgb(47 211 176 / .18),0 0 14px #2fd3b0}
h1{margin-top:24px;font-size:84px;line-height:.94;letter-spacing:-.055em}
.sub{margin-top:24px;font-size:24px;line-height:1.42;color:var(--soft);max-width:30ch}
.stats{display:flex;gap:34px;margin-top:30px}
.stats div{display:flex;flex-direction:column;gap:6px}
.stats b{font-size:34px;font-weight:800;letter-spacing:-.04em;color:#fff;line-height:1}
.stats span{font-size:15px;color:var(--muted)}
.url{position:absolute;right:56px;bottom:30px;z-index:3;font:500 16px/1 var(--mono);letter-spacing:.14em;text-transform:uppercase;color:var(--faint)}
/* X's card is 30px shorter: the same layout, a little tighter. */
.short .pill{margin-top:22px}.short h1{margin-top:18px;font-size:76px!important}.short .sub{margin-top:18px;font-size:22px}.short .stats{margin-top:22px}.short .stats b{font-size:30px}
</style></head><body><div class="card${h < 630 ? " short" : ""}">${body}</div>${script}<script>document.fonts.ready.then(()=>document.body.dataset.ready="")</script></body></html>`;

const stats = `<div class="stats"><div><b>${facts.fmt(facts.apiMethods.length)}</b><span>session methods</span></div><div><b>${facts.modules.length}</b><span>nn modules</span></div><div><b>${facts.fmt(facts.tests)}</b><span>tests</span></div></div>`;

/** The home page: the trained field melting into the page, readouts floating on it, the headline beside. */
function homeCard(h: number) {
  const size = h + 40;
  const last = run.snaps.at(-1);
  const loss = Number(run.losses.at(-1)).toFixed(4);
  const acc = percent(run.accuracy.at(-1));
  const chip = (x: number, y: number, label: string, value: string, flag = "") =>
    `<div class="chip" style="left:${x}px;top:${y}px"><span>${label}</span><b>${value}</b>${flag}<i></i></div>`;
  const body = `<style>
.field{position:absolute;right:-70px;top:${(h - size) / 2}px;width:${size}px;height:${size}px;mask-image:radial-gradient(closest-side,#000 70%,transparent 100%);-webkit-mask-image:radial-gradient(closest-side,#000 70%,transparent 100%)}
.chip{position:absolute;z-index:3;display:flex;align-items:center;gap:10px;padding:9px 15px;border:1px solid rgb(255 255 255 / .12);border-radius:99px;background:rgb(6 10 8 / .82);box-shadow:0 14px 34px -14px #000;font-size:16px;white-space:nowrap}
.chip span{color:var(--soft)}.chip b{font:600 17px/1 var(--mono);color:#fff}
.chip i{width:8px;height:8px;border-radius:50%;background:#ff8a2b;box-shadow:0 0 12px #ff8a2b}
.chip.fp b{color:#ffd166}
.flag{padding:3px 8px;border:1px solid rgb(74 222 128 / .5);border-radius:99px;font:700 11px/1.2 var(--mono);letter-spacing:.1em;color:#4ade80}
</style>
<canvas class="field" width="${size * 2}" height="${size * 2}"></canvas>
${chip(700, h * 0.13, "Step", "300 / 300")}
${chip(930, h * 0.27, "Loss", loss)}
${chip(720, h * 0.63, "Accuracy", acc)}
<div class="chip fp" style="left:${770}px;top:${h * 0.79}px"><span>Weights fingerprint</span><b>${run.fingerprint.slice(0, 12)}…</b><em class="flag">Bit-exact</em><i></i></div>
<div class="left"><span class="brand">${mark}FrankenTorch</span>
<span class="pill"><span class="dot"></span>PyTorch's API · pure Rust</span>
<h1 class="d1">Gradients that <em class="g">show their work</em>.</h1>
<p class="sub">Every backward pass in a fixed order, with a report of each step. Checked against PyTorch itself.</p>
${stats}</div><span class="url">frankentorch.com</span>`;
  const script = `<script>
const run=${JSON.stringify({ grid: run.grid, p: last.p })}, data=${JSON.stringify(data)}, E=${EXTENT};
const c=document.querySelector(".field"), x=c.getContext("2d"), W=c.width;
const bytes=Uint8Array.from(atob(run.p),(ch)=>ch.charCodeAt(0)), g=run.grid, off=document.createElement("canvas"); off.width=off.height=g;
const o=off.getContext("2d"), img=o.createImageData(g,g), BG=[5,8,6], F=[255,138,43], T=[47,211,176];
for(let i=0;i<g*g;i++){const p=bytes[i]/255, col=p>=.5?F:T, k=Math.min(1,Math.abs(p-.5)*2)**.8*.55;for(let j=0;j<3;j++)img.data[i*4+j]=BG[j]+(col[j]-BG[j])*k;img.data[i*4+3]=255;}
o.putImageData(img,0,0); x.imageSmoothingQuality="high"; x.drawImage(off,0,0,W,W);
const s=W/(2*E), r=W/115; x.lineWidth=W/420; x.strokeStyle="rgba(5,8,6,.9)";
for(let i=0;i<data.ys.length;i++){const px=(data.xs[2*i]+E)*s, py=(E-data.xs[2*i+1])*s; x.beginPath();
 if(data.ys[i]){x.moveTo(px,py-r*1.25);x.lineTo(px+r*1.1,py+r*.75);x.lineTo(px-r*1.1,py+r*.75);x.closePath();x.fillStyle="#ffb15e";}
 else{x.arc(px,py,r*.9,0,7);x.fillStyle="#8eeed6";} x.fill(); x.stroke();}
</script>`;
  return frame(h, body, script);
}

/** The guide: the Cargo.toml, the heart of the training example, and what it printed. */
function guideCard(h: number) {
  const train = snippet("train", "train").split("\n");
  // From the loop over batches to the optimizer step: the part that reads most like PyTorch.
  const from = train.findIndex((l) => l.includes("while let Some(batch)"));
  const to = train.findIndex((l) => l.includes("optimizer.step("));
  if (from < 0 || to < from) throw Error("stills: examples/train.rs no longer has the batch loop the guide's card shows");
  const part = train.slice(from, to + 1);
  const indent = Math.min(...part.filter((l) => l.trim()).map((l) => l.match(/^ */)![0].length));
  const loop = part.map((l) => l.slice(indent)).join("\n");
  const printed = output("train");
  const toml = `[dependencies]\nft-api = { package = "frankentorch-api", git = "…" }\nft-nn = { git = "…/frankentorch" }`;
  const body = `<style>
.stack{position:absolute;right:56px;top:50%;transform:translateY(-50%);width:530px;display:flex;flex-direction:column;gap:14px;z-index:2}
.box{border:1px solid var(--line-2);border-radius:18px;background:linear-gradient(180deg,rgb(16 28 22 / .92),rgb(6 12 9 / .95));box-shadow:0 30px 70px -30px #000;overflow:hidden}
.box header{display:flex;align-items:center;gap:8px;padding:11px 16px;border-bottom:1px solid var(--line);font:500 13px/1 var(--mono);color:var(--muted)}
.box header i{width:9px;height:9px;border-radius:50%;background:#ff8a2b}
.box pre{margin:0;padding:13px 16px 14px;font:500 13.5px/1.55 var(--mono);color:#d7e2dc;white-space:pre;overflow:hidden}
.box pre .k{color:#ff8a2b}.box pre .s{color:#a6e34a}.box pre .c{color:#82958b}.box pre .n{color:#ffd166}.box pre .f{color:#6cc8f7}.box pre .t{color:#9ecbff}
.out{border-color:rgb(74 222 128 / .35)}.out header{color:#4ade80}.out header i{background:#4ade80}.out pre{color:#c8f5d6}
h1{font-size:78px}
</style>
<div class="left" style="width:520px"><span class="brand">${mark}FrankenTorch</span>
<span class="pill"><span class="dot"></span>Get started</span>
<h1 class="d1">From <em class="g">Cargo.toml</em> to a trained model.</h1>
<p class="sub">Install, compute a gradient, train, save and read the backward report. Every example shown with what it printed.</p></div>
<div class="stack">
<div class="box"><header><i></i>Cargo.toml</header><pre>${highlight(toml, "toml")}</pre></div>
<div class="box"><header><i></i>examples/train.rs</header><pre>${highlight(loop, "rust")}</pre></div>
<div class="box out"><header><i></i>It printed</header><pre>${escape(printed)}</pre></div>
</div><span class="url">frankentorch.com/start</span>`;
  return frame(h, body);
}

const cards: Record<string, [number, string]> = {
  "home-og": [630, homeCard(630)],
  "home-x": [600, homeCard(600)],
  "start-og": [630, guideCard(630)],
  "start-x": [600, guideCard(600)],
};

const server = Bun.serve({
  port: 0,
  async fetch(req) {
    const path = new URL(req.url).pathname;
    const card = cards[path.slice(1)];
    if (card) return new Response(card[1], { headers: { "content-type": "text/html" } });
    const file = Bun.file(join(out, path));
    return (await file.exists()) ? new Response(file) : new Response("", { status: 404 });
  },
});
const browser = await chromium.launch({ channel: "chrome", headless: true });
mkdirSync(join(root, "media/share"), { recursive: true });
for (const [name, [h]] of Object.entries(cards)) {
  const page = await browser.newPage({ viewport: { width: 1200, height: h }, deviceScaleFactor: 1 });
  await page.goto(`http://localhost:${server.port}/${name}`);
  await page.waitForSelector("body[data-ready]");
  await page.screenshot({ path: join(root, `media/share/${name}.jpg`), type: "jpeg", quality: 90 });
  await page.close();
  console.log(`Drew media/share/${name}.jpg (1200 × ${h})`);
}
await browser.close();
server.stop();
