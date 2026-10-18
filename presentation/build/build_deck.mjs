import fs from "node:fs/promises";
import path from "node:path";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const W = 1280;
const H = 720;
const M = 72;
const CW = W - 2 * M;

const INK = "#10233A";
const MUTED = "#5B6B7C";
const ACCENT = "#C0392B";
const BLUE = "#2E6FA7";
const GREEN = "#2E7D5B";
const LIGHT = "#F2F5F8";
const RULE = "#D7DEE6";
const FONT = "Arial";

const presentation = Presentation.create({ slideSize: { width: W, height: H } });

function box(slide, { x, y, w, h, fill = "none", line = "none", radius = 0 }) {
  return slide.shapes.add({
    geometry: radius ? "roundRect" : "rect",
    position: { left: x, top: y, width: w, height: h },
    fill,
    line: line === "none" ? { style: "solid", fill: "none", width: 0 } : { style: "solid", fill: line, width: 1 },
    ...(radius ? { borderRadius: radius } : {}),
  });
}

function text(slide, { x, y, w, h, value, size = 20, bold = false, color = INK, align = "left", leading = 1.25 }) {
  const t = slide.shapes.add({
    geometry: "textbox",
    position: { left: x, top: y, width: w, height: h },
    fill: "none",
    line: { style: "solid", fill: "none", width: 0 },
  });
  t.text = value;
  t.text.style = { fontSize: size, bold, color, alignment: align, typeface: FONT, lineSpacing: leading };
  return t;
}

function slideBase(n, section) {
  const slide = presentation.slides.add();
  slide.background.fill = "#FFFFFF";
  text(slide, { x: M, y: 34, w: CW, h: 20, value: section.toUpperCase(), size: 11, bold: true, color: MUTED });
  box(slide, { x: M, y: 60, w: 44, h: 3, fill: ACCENT });
  text(slide, { x: M, y: 676, w: 700, h: 18, value: "MAIE5421 / ARIN5201  ·  Topic 6  ·  Fall 2026", size: 11, color: MUTED });
  text(slide, { x: W - M - 60, y: 676, w: 60, h: 18, value: String(n), size: 11, color: MUTED, align: "right" });
  return slide;
}

function title(slide, value, y = 92, size = 34) {
  text(slide, { x: M, y, w: CW, h: 96, value, size, bold: true, color: INK, leading: 1.08 });
}

function table(slide, { x, y, w, rows, values, rowH = 40, headFill = INK, headColor = "#FFFFFF", size = 16, colTracks }) {
  const t = slide.tables.add({
    rows,
    columns: values[0].length,
    left: x,
    top: y,
    width: w,
    height: rowH * rows,
    values,
    columnTracks: colTracks ?? values[0].map(() => ({ mode: "fr", value: 1 })),
  });
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < values[0].length; c++) {
      const cell = t.getCell(r, c);
      cell.fill = r === 0 ? headFill : r % 2 === 0 ? "#F7F9FB" : "#FFFFFF";
      cell.text.style = {
        fontSize: size,
        bold: r === 0 || c === 0,
        color: r === 0 ? headColor : INK,
        typeface: FONT,
        alignment: c === 0 ? "left" : "center",
      };
    }
  }
  t.borders.assign({ style: "solid", fill: RULE, width: 1 });
  return t;
}

function note(slide, value, y = 610) {
  text(slide, { x: M, y, w: CW, h: 48, value, size: 15, color: MUTED, leading: 1.35 });
}

// ---------------------------------------------------------------- slide 1
{
  const s = presentation.slides.add();
  s.background.fill = "#0F2237";
  text(s, { x: M, y: 150, w: CW, h: 26, value: "COMPUTER VISION  ·  FINAL PROJECT  ·  TOPIC 6", size: 13, bold: true, color: "#8FB3D9" });
  text(s, { x: M, y: 205, w: 980, h: 190, value: "What Are We Measuring?", size: 62, bold: true, color: "#FFFFFF", leading: 1.0 });
  text(s, { x: M, y: 330, w: 880, h: 90, value: "A controlled study of AI-generated image detection under generator shift", size: 26, color: "#C9D8E8", leading: 1.25 });
  box(s, { x: M, y: 470, w: 120, h: 4, fill: "#D95C4A" });
  text(s, { x: M, y: 505, w: CW, h: 90, value: "Jiacheng Bao   ·   Jinzhang Li   ·   Bingkun Zhang   ·   Jintong Zhang   ·   Yiran Zong", size: 18, color: "#E6EEF6" });
  text(s, { x: M, y: 545, w: CW, h: 60, value: "Hong Kong University of Science and Technology", size: 15, color: "#8FB3D9" });
}

// ---------------------------------------------------------------- slide 2
{
  const s = slideBase(2, "The question");
  title(s, "A detector that scores 0.99 on a known generator\ntells us little about the next one");
  text(s, { x: M, y: 268, w: 330, h: 110, value: "0.99", size: 68, bold: true, color: BLUE });
  text(s, { x: M, y: 392, w: 330, h: 40, value: "seen-generator AUROC", size: 17, color: MUTED });
  box(s, { x: M + 360, y: 290, w: 2, h: 300, fill: RULE });
  text(s, { x: M + 400, y: 292, w: 700, h: 70, value: "The published claim is cross-generator generalisation.", size: 24, bold: true });
  text(s, { x: M + 400, y: 380, w: 700, h: 190, value: "We audited two public benchmarks, replicated every result on three independent data shards, and asked what part of the measured performance comes from the detector and what part comes from the benchmark.", size: 19, color: MUTED, leading: 1.4 });
  text(s, { x: M + 400, y: 590, w: 700, h: 40, value: "Four confounds change the answer.", size: 19, bold: true, color: ACCENT });
}

// ---------------------------------------------------------------- slide 3
{
  const s = slideBase(3, "Findings");
  title(s, "Four confounds each move the result by more than a typical model gain");
  const rows = [
    ["Confound", "What changes", "Effect"],
    ["Container and resolution", "Real JPEG 500×377  vs  synthetic PNG 128/256", "GLIDE 0.999 → 0.920"],
    ["Resampling kernel", "Bilinear vs Lanczos at 128×128", "ADM 0.657 → 0.855"],
    ["Real-domain pairing", "Each generator paired with a different real domain", "CLIP 0.913 → 0.407"],
    ["Shard variance", "Same model, different data shards", "±0.07 vs ±0.01 seed"],
  ];
  table(s, { x: M, y: 220, w: CW, rows: 5, values: rows, rowH: 70, size: 16, colTracks: [ {mode:"fr",value:1.3}, {mode:"fr",value:2.1}, {mode:"fr",value:1.2} ] });
  note(s, "Source: GenImage mirror and CNNDetection cross-model set. All effects are measured, not hypothetical.");
}

// ---------------------------------------------------------------- slide 4
{
  const s = slideBase(4, "Confound 1");
  title(s, "Container format and native resolution separate the classes");
  const rows = [
    ["Source", "Median size", "Format", "Median KB"],
    ["ImageNet val (real)", "500 × 377", "JPEG", "129.3"],
    ["BigGAN", "128 × 128", "PNG", "22.5"],
    ["VQDM", "256 × 256", "PNG", "91.9"],
    ["ADM", "256 × 256", "PNG", "138.7"],
    ["GLIDE", "256 × 256", "PNG", "61.9"],
  ];
  table(s, { x: M, y: 210, w: CW, rows: 6, values: rows, rowH: 48, size: 16 });
  text(s, { x: M, y: 540, w: CW, h: 70, value: "Every real image is JPEG; every synthetic image is PNG. A classifier can separate them from the file container alone.", size: 21, bold: true, color: ACCENT });
}

// ---------------------------------------------------------------- slide 5
{
  const s = slideBase(5, "Confound 2");
  title(s, "The resampling kernel changes unseen-generator AUROC by 20 points");
  s.charts.add("bar", {
    position: { left: M, top: 210, width: 700, height: 360 },
    categories: ["Unseen ADM", "Unseen GLIDE"],
    series: [
      { name: "Bilinear", values: [0.657, 0.716], fill: "#B7C7D9" },
      { name: "Lanczos", values: [0.855, 0.920], fill: BLUE },
    ],
    hasLegend: true,
    dataLabels: { showValue: true, position: "outEnd", numberFormatCode: "0.000" },
    yAxis: { min: 0.5, max: 1.0, numberFormatCode: "0.0", majorGridlines: { style: "solid", fill: RULE, width: 1 } },
  });
  text(s, { x: M + 730, y: 250, w: 380, h: 220, value: "BigGAN is native at 128 while ADM and GLIDE are downsampled. Bilinear aliasing becomes a shortcut that does not transfer; antialiasing removes it.", size: 18, color: MUTED, leading: 1.4 });
  note(s, "CLIP global, 3,000 real / 4,000 BigGAN / 3,000 unseen per run.");
}

// ---------------------------------------------------------------- slide 6
{
  const s = slideBase(6, "Confound 3");
  title(s, "Each generator is paired with a different real domain");
  text(s, { x: M, y: 210, w: 520, h: 60, value: "Within one generator", size: 18, color: MUTED });
  text(s, { x: M, y: 250, w: 520, h: 80, value: "0.913", size: 64, bold: true, color: GREEN });
  text(s, { x: M + 560, y: 210, w: 560, h: 60, value: "Leave one generator out", size: 18, color: MUTED });
  text(s, { x: M + 560, y: 250, w: 560, h: 80, value: "0.407", size: 64, bold: true, color: ACCENT });
  text(s, { x: M, y: 370, w: CW, h: 170, value: "BigGAN uses indoor scenes, GauGAN baseball fields, StarGAN portraits, StyleGAN cats and StyleGAN2 horses. The held-out fold shifts the generator and the real distribution at the same time. On StyleGAN the model reaches 0.191, below chance.", size: 19, color: MUTED, leading: 1.4 });
  note(s, "Cross-generator benchmarks must share the real-image distribution.");
}

// ---------------------------------------------------------------- slide 7
{
  const s = slideBase(7, "What survives");
  title(s, "On matched 256×256 PNG data, CLIP keeps 0.924 on unseen object classes");
  s.charts.add("bar", {
    position: { left: M, top: 200, width: 760, height: 370 },
    categories: ["CLIP global", "40 global statistics", "Spectral shape"],
    series: [{ name: "Held-out classes", values: [0.924, 0.534, 0.504], fill: BLUE }],
    hasLegend: false,
    dataLabels: { showValue: true, position: "outEnd", numberFormatCode: "0.000" },
    yAxis: { min: 0.0, max: 1.0, numberFormatCode: "0.0", majorGridlines: { style: "solid", fill: RULE, width: 1 } },
  });
  text(s, { x: M + 790, y: 250, w: 320, h: 250, value: "CNNDetection / ProGAN: 20 classes, 200 real and 200 fake each, all identical size and format. Five classes are never seen during training.", size: 18, color: MUTED, leading: 1.4 });
  note(s, "Low-level statistics are at chance on matched data. The GenImage numbers were a benchmark artefact.");
}

// ---------------------------------------------------------------- slide 8
{
  const s = slideBase(8, "Method");
  title(s, "A frozen two-backbone detector");
  const cols = [
    { x: M, head: "CLIP ViT-B/32", body: "Layer 10 CLS\n512 dimensions" },
    { x: M + 260, head: "DINOv2-small", body: "Patch-token std\n384 dimensions" },
    { x: M + 520, head: "Concatenate", body: "896 dimensions\nno PCA" },
    { x: M + 780, head: "Linear probe", body: "L2 logistic regression\nbalanced classes" },
  ];
  for (const c of cols) {
    box(s, { x: c.x, y: 250, w: 220, h: 2, fill: BLUE });
    text(s, { x: c.x, y: 272, w: 220, h: 40, value: c.head, size: 19, bold: true, color: BLUE });
    text(s, { x: c.x, y: 322, w: 220, h: 80, value: c.body, size: 16, color: MUTED, leading: 1.35 });
  }
  text(s, { x: M, y: 475, w: CW, h: 120, value: "Both backbones stay frozen. Only the final linear probe is trained. This is deliberate: it isolates what the representation carries and avoids fine-tuning the benchmark.", size: 20, color: INK, leading: 1.4 });
}

// ---------------------------------------------------------------- slide 9
{
  const s = slideBase(9, "Results");
  title(s, "Fusion is the one component that replicates on both unseen generators");
  const rows = [
    ["System", "Seen", "ADM", "GLIDE"],
    ["CLIP layer 10", "0.999", "0.850", "0.851"],
    ["DINOv2 patch std", "0.972", "0.767", "0.652"],
    ["Concatenation", "0.999", "0.877", "0.866"],
  ];
  table(s, { x: M, y: 215, w: CW, rows: 4, values: rows, rowH: 62, size: 18 });
  text(s, { x: M, y: 500, w: CW, h: 90, value: "Paired bootstrap over 5 seeds: +0.026 on ADM (p < 0.001) and +0.013 on GLIDE (p = 0.002).", size: 21, bold: true, color: GREEN });
  note(s, "Three data shards pooled: 9,000 real images, 12,000 BigGAN, 9,000 per unseen generator.");
}

// ---------------------------------------------------------------- slide 10
{
  const s = slideBase(10, "The methodological result");
  title(s, "Shard variance is 7-10× larger than seed variance");
  s.charts.add("bar", {
    position: { left: M, top: 205, width: 720, height: 370 },
    categories: ["ADM", "GLIDE", "Seen"],
    series: [
      { name: "Seed std", values: [0.014, 0.004, 0.0001], fill: "#B7C7D9" },
      { name: "Shard std", values: [0.077, 0.068, 0.0004], fill: ACCENT },
    ],
    hasLegend: true,
    dataLabels: { showValue: true, position: "outEnd", numberFormatCode: "0.000" },
    yAxis: { min: 0.0, max: 0.10, numberFormatCode: "0.00", majorGridlines: { style: "solid", fill: RULE, width: 1 } },
  });
  text(s, { x: M + 750, y: 240, w: 380, h: 260, value: "Per-shard ADM AUROC: 0.857, 0.819, 0.678. Per-shard GLIDE: 0.939, 0.816, 0.781. Random seeds cannot reveal this. Data shards can.", size: 18, color: MUTED, leading: 1.4 });
  note(s, "Report variance across data shards, not only across random seeds.");
}

// ---------------------------------------------------------------- slide 11
{
  const s = slideBase(11, "Robustness");
  title(s, "The fused detector is stable under the four required degradations");
  const rows = [
    ["Condition", "Seen", "ADM", "GLIDE"],
    ["Clean", "0.995", "0.805", "0.909"],
    ["JPEG q70", "0.995", "0.811", "0.916"],
    ["2× downsampling", "0.994", "0.835", "0.903"],
    ["Gaussian blur", "0.991", "0.832", "0.897"],
    ["Gaussian noise", "0.994", "0.805", "0.921"],
  ];
  table(s, { x: M, y: 205, w: CW, rows: 6, values: rows, rowH: 50, size: 17 });
  text(s, { x: M, y: 540, w: CW, h: 60, value: "Every change is within ±0.03 AUROC.", size: 24, bold: true, color: GREEN });
  note(s, "Train on clean images; apply the degradation to the native image at test time. 800 images per source.");
}

// ---------------------------------------------------------------- slide 12
{
  const s = slideBase(12, "Calibration");
  title(s, "Confidence does not transfer with the threshold");
  const rows = [
    ["", "Seen", "ADM", "GLIDE"],
    ["Expected calibration error", "0.004", "0.510", "0.540"],
    ["Accuracy at threshold 0.5", "0.991", "0.473", "0.440"],
    ["Mean predicted confidence", "0.572", "0.230", "0.200"],
  ];
  table(s, { x: M, y: 215, w: CW, rows: 4, values: rows, rowH: 64, size: 17 });
  text(s, { x: M, y: 480, w: CW, h: 100, value: "AUROC stays at 0.877 and 0.866, but the default threshold places unseen fakes below 0.5. Ranking survives; confidence does not.", size: 21, bold: true, color: ACCENT, leading: 1.35 });
  text(s, { x: M, y: 548, w: CW, h: 50, value: "A 30% target calibration set with isotonic regression restores ECE to 0.02-0.03 and accuracy to 0.83-0.84.", size: 17, bold: true, color: GREEN });
}

// ---------------------------------------------------------------- slide 13
{
  const s = slideBase(13, "Takeaway");
  title(s, "Ask what the benchmark measures, and on how many independent samples");
  const items = [
    ["1", "Benchmark construction can dominate the result.", "Container, resolution, resampling and real-domain pairing each changed AUROC by more than a typical model gain."],
    ["2", "On matched data, a frozen CLIP + DINOv2 fusion generalises.", "0.877 on ADM and 0.866 on GLIDE, pooled over three shards, with replicated paired-bootstrap gains."],
    ["3", "Report shard-level uncertainty.", "Shard variation is 7-10× seed variation. Seed-only error bars understate the uncertainty by an order of magnitude."],
  ];
  let y = 220;
  for (const [n, head, detail] of items) {
    text(s, { x: M, y, w: 44, h: 40, value: n, size: 30, bold: true, color: ACCENT });
    text(s, { x: M + 60, y, w: CW - 60, h: 40, value: head, size: 23, bold: true });
    text(s, { x: M + 60, y: y + 44, w: CW - 80, h: 60, value: detail, size: 17, color: MUTED, leading: 1.3 });
    y += 140;
  }
}

// ---------------------------------------------------------------- export
const buildRoot = "/Users/zhangjintong/HKUST/ai-image-detection/presentation/build";
const outDir = path.join(buildRoot, "renders");
await fs.mkdir(outDir, { recursive: true });
for (const [index, slide] of presentation.slides.items.entries()) {
  const stem = `slide-${String(index + 1).padStart(2, "0")}`;
  const png = await presentation.export({ slide, format: "png", scale: 1 });
  await fs.writeFile(path.join(outDir, `${stem}.png`), new Uint8Array(await png.arrayBuffer()));
}
const candidate = path.join(buildRoot, "deck_candidate.pptx");
await (await PresentationFile.exportPptx(presentation)).save(candidate);
console.log("wrote", candidate);
