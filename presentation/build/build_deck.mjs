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
  title(s, "The frozen detector combines two representations with late fusion");
  const cols = [
    { x: M, head: "CLIP L10", body: "Canonical 128×128\nJPEG-90\n768-d CLS" },
    { x: M + 260, head: "DINOv2-small", body: "Native RGB\n384-d patch mean" },
    { x: M + 520, head: "Two probes", body: "Independent scalers\nC = 0.01 / 1.0" },
    { x: M + 780, head: "50:50 fusion", body: "Mean branch scores\nthreshold 0.86056" },
  ];
  for (const c of cols) {
    box(s, { x: c.x, y: 250, w: 220, h: 2, fill: BLUE });
    text(s, { x: c.x, y: 272, w: 220, h: 40, value: c.head, size: 19, bold: true, color: BLUE });
    text(s, { x: c.x, y: 322, w: 220, h: 100, value: c.body, size: 16, color: MUTED, leading: 1.35 });
  }
  text(s, { x: M, y: 470, w: CW, h: 110, value: "Both backbones remain frozen. The threshold is the 99th percentile of validation real-image scores. The CLI reports model_score and leaves calibrated_probability null.", size: 20, color: INK, leading: 1.4 });
  note(s, "Frozen artifact: clipdino_mean_latefusion_v1. In-distribution test AUROC 0.9761 and TPR at 1% FPR 0.6837.");
}

// ---------------------------------------------------------------- slide 9
{
  const s = slideBase(9, "Results");
  title(s, "Native DINO preprocessing beats the canonical control on all five seeds");
  const rows = [
    ["System", "Val AUROC", "Test AUROC", "TPR @ 1% FPR"],
    ["S5 · native DINO mean", "0.9768 ± 0.0011", "0.9768 ± 0.0025", "0.6760 ± 0.0364"],
    ["S6 · canonical DINO mean", "0.9711 ± 0.0013", "0.9707 ± 0.0029", "0.5607 ± 0.0520"],
    ["S6 minus S5", "—", "−0.0061 ± 0.0007", "−0.1152"],
  ];
  table(s, { x: M, y: 215, w: CW, rows: 4, values: rows, rowH: 70, size: 16, colTracks: [ {mode:"fr",value:2.1}, {mode:"fr",value:1.2}, {mode:"fr",value:1.2}, {mode:"fr",value:1.2} ] });
  text(s, { x: M, y: 500, w: CW, h: 90, value: "Canonicalising the DINO branch loses 0.0061 AUROC and 11.52 percentage points of TPR at 1% FPR.", size: 21, bold: true, color: GREEN, leading: 1.35 });
  note(s, "WildFake 30k, group × condition 70/15/15, five seeds with refit per seed. This is an in-distribution comparison, not LOGO.");
}

// ---------------------------------------------------------------- slide 10
{
  const s = slideBase(10, "Generalisation");
  title(s, "Cross-generator evidence is strong on average and uneven by domain");
  const rows = [
    ["Evaluation", "Protocol", "AUROC"],
    ["WildFake 26-generator macro", "Strict LOGO, 5 seeds", "0.9346 ± 0.0992"],
    ["WildFake GAN macro", "Strict LOGO, 5 seeds", "0.8421 ± 0.1712"],
    ["WildFake diffusion macro", "Strict LOGO, 5 seeds", "0.9634 ± 0.0254"],
    ["Independent StyleGAN3", "External transfer", "0.708"],
    ["OpenFake Reddit", "External transfer", "0.599"],
    ["Strict real-source holdout · LAION-5B", "Corrected LORSO", "0.5794 ± 0.0123"],
  ];
  table(s, { x: M, y: 205, w: CW, rows: 7, values: rows, rowH: 54, size: 16, colTracks: [ {mode:"fr",value:2.0}, {mode:"fr",value:1.35}, {mode:"fr",value:1.0} ] });
  note(s, "Source: docs/FINAL_RESULTS.md. Protocols differ, so compare trends within each row family rather than across every number.");
}

// ---------------------------------------------------------------- slide 11
{
  const s = slideBase(11, "Failure boundaries");
  title(s, "Strong aggregate results do not remove domain-specific failure");
  const rows = [
    ["Boundary", "Observed evidence"],
    ["High-quality GAN faces", "StyleGAN LOGO 0.5315"],
    ["Real-source shift", "LAION-5B LORSO 0.5794"],
    ["Social-media distribution", "OpenFake Reddit 0.599"],
    ["Historical provenance", "GenImage row identity and producer revisions remain UNVERIFIED"],
  ];
  table(s, { x: M, y: 210, w: CW, rows: 5, values: rows, rowH: 70, size: 17, colTracks: [ {mode:"fr",value:1.1}, {mode:"fr",value:2.5} ] });
  text(s, { x: M, y: 585, w: CW, h: 60, value: "A frozen detector with 0.93 LOGO macro remains a bounded specialist, not a universal verifier.", size: 21, bold: true, color: ACCENT });
}

// ---------------------------------------------------------------- slide 12
{
  const s = slideBase(12, "Calibration");
  title(s, "The frozen threshold defines an operating point, not a probability");
  const rows = [
    ["Quantity", "Frozen value"],
    ["Threshold rule", "99th percentile of validation-real scores"],
    ["Threshold", "0.8605600703803945"],
    ["In-distribution FPR", "0.9398%"],
    ["In-distribution TPR", "68.30%"],
    ["CLI output", "model_score · calibrated_probability: null"],
  ];
  table(s, { x: M, y: 205, w: CW, rows: 6, values: rows, rowH: 58, size: 17, colTracks: [ {mode:"fr",value:1.0}, {mode:"fr",value:2.3} ] });
  text(s, { x: M, y: 570, w: CW, h: 65, value: "Across generator or domain shift, ranking may hold while the probability meaning does not. Recalibrate on the target population before deployment.", size: 20, bold: true, color: ACCENT, leading: 1.3 });
}

// ---------------------------------------------------------------- slide 13
{
  const s = slideBase(13, "Takeaway");
  title(s, "Benchmark construction and evaluation scope determine the conclusion");
  const items = [
    ["1", "Construction can dominate the apparent detector advantage.", "Container, resolution, resampling and real-domain pairing each changed AUROC by more than a typical model gain."],
    ["2", "Native DINO features improve the final five-seed in-distribution result.", "S5 reaches 0.9768 AUROC and 0.6760 TPR at 1% FPR. The canonical control trails on every seed."],
    ["3", "Cross-generator performance remains bounded and protocol-specific.", "Strict LOGO macro is 0.9346 ± 0.0992. StyleGAN, Reddit and real-source holdouts expose clear failure boundaries."],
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
const buildRoot = path.resolve("presentation/build");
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
