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
  text(slide, { x: M, y, w: CW, h: 48, value, size: 14, color: MUTED, leading: 1.3 });
}

function stat(slide, { x, y, w, value, label, color = BLUE, size = 56 }) {
  text(slide, { x, y, w, h: 82, value, size, bold: true, color, leading: 1.0 });
  text(slide, { x, y: y + size * 1.15, w, h: 26, value: label, size: 15, color: MUTED });
}

// ---------------------------------------------------------------- slide 1: title
{
  const s = presentation.slides.add();
  s.background.fill = "#0F2237";
  text(s, { x: M, y: 118, w: CW, h: 24, value: "COMPUTER VISION  ·  FINAL PROJECT  ·  TOPIC 6", size: 13, bold: true, color: "#8FB3D9" });
  text(s, { x: M, y: 168, w: 1050, h: 190, value: "From 0.99 to “I don’t know”", size: 58, bold: true, color: "#FFFFFF", leading: 1.0 });
  text(s, { x: M, y: 330, w: 920, h: 92, value: "Building an AI-image detector that knows its domain", size: 28, color: "#C9D8E8", leading: 1.25 });
  box(s, { x: M, y: 458, w: 120, h: 4, fill: "#D95C4A" });
  text(s, { x: M, y: 492, w: CW, h: 90, value: "Jiacheng Bao   ·   Jinzhang Li   ·   Bingkun Zhang   ·   Jintong Zhang   ·   Yiran Zong", size: 18, color: "#E6EEF6" });
  text(s, { x: M, y: 532, w: CW, h: 60, value: "Hong Kong University of Science and Technology", size: 15, color: "#8FB3D9" });
  text(s, { x: M, y: 610, w: CW, h: 26, value: "System build  ·  benchmark audit  ·  routed branches  ·  calibrated abstention", size: 14, color: "#8FB3D9" });
}

// ---------------------------------------------------------------- slide 2: product decision
{
  const s = slideBase(2, "01 / The decision");
  title(s, "A detector is a decision system, not a score");
  const cards = [
    { x: M, head: "AI", body: "High-confidence generated image", color: ACCENT },
    { x: M + 340, head: "REAL", body: "High-confidence authentic image", color: GREEN },
    { x: M + 680, head: "ABSTAIN", body: "Outside the evidence boundary", color: MUTED },
  ];
  for (const c of cards) {
    box(s, { x: c.x, y: 225, w: 300, h: 170, fill: LIGHT, line: RULE, radius: 8 });
    text(s, { x: c.x + 24, y: 245, w: 250, h: 46, value: c.head, size: 28, bold: true, color: c.color });
    text(s, { x: c.x + 24, y: 300, w: 250, h: 70, value: c.body, size: 17, color: MUTED, leading: 1.3 });
  }
  text(s, { x: M, y: 435, w: CW, h: 40, value: "What a deployable system must answer", size: 22, bold: true });
  const questions = [
    ["Which domain?", "legacy, modern, low-resolution, unknown"],
    ["How confident?", "calibrated probability, not a raw score"],
    ["What evidence?", "branch score, route, version, abstain reason"],
  ];
  let y = 490;
  for (const [head, detail] of questions) {
    text(s, { x: M, y, w: 300, h: 28, value: head, size: 17, bold: true, color: BLUE });
    text(s, { x: M + 320, y, w: CW - 320, h: 28, value: detail, size: 17, color: MUTED });
    y += 38;
  }
  note(s, "Our old output was one score and one threshold. It could not say “I don’t know”.", 628);
}

// ---------------------------------------------------------------- slide 3: the 0.99 illusion
{
  const s = slideBase(3, "02 / The trigger");
  title(s, "0.99 on seen generators looked solved — the benchmark was part of the model");
  const rows = [
    ["Confound", "What changes", "Measured effect"],
    ["Container and resolution", "Real JPEG 500×377  vs  synthetic PNG 128/256", "GLIDE 0.999 → 0.920"],
    ["Resampling kernel", "Bilinear vs Lanczos at 128×128", "ADM 0.657 → 0.855"],
    ["Real-domain pairing", "Each generator paired with a different real domain", "CLIP 0.913 → 0.407"],
    ["Shard variance", "Same model, different data shards", "±0.07 vs ±0.01 seed"],
  ];
  table(s, { x: M, y: 220, w: CW, rows: 5, values: rows, rowH: 66, size: 15, colTracks: [ {mode:"fr",value:1.25}, {mode:"fr",value:2.2}, {mode:"fr",value:1.2} ] });
  text(s, { x: M, y: 575, w: CW, h: 40, value: "Before changing the model, we had to change what we measured.", size: 22, bold: true, color: ACCENT });
  note(s, "GenImage mirror and CNNDetection cross-model set. All effects are measured, not hypothetical.", 628);
}

// ---------------------------------------------------------------- slide 4: evaluation harness
{
  const s = slideBase(4, "03 / System change 1");
  title(s, "We rebuilt evaluation before rebuilding the model");
  const rows = [
    ["Contract", "What it prevents"],
    ["Pinned data revisions and SHA-256", "Silent dataset drift"],
    ["Disjoint generator and real-source splits", "Train/test leakage"],
    ["TPR at 1% FPR + bootstrap CIs", "Single-number optimism"],
    ["Label-shuffle and real-vs-real controls", "Vacuous pipelines"],
    ["Per-domain and per-generator reporting", "Averages that hide failure"],
    ["Frozen artifact with a version and hash", "Unreproducible claims"],
  ];
  table(s, { x: M, y: 205, w: CW, rows: 7, values: rows, rowH: 54, size: 16, colTracks: [ {mode:"fr",value:1.05}, {mode:"fr",value:1.4} ] });
  text(s, { x: M, y: 600, w: CW, h: 34, value: "Every number in this talk carries its protocol and uncertainty.", size: 21, bold: true, color: GREEN });
}

// ---------------------------------------------------------------- slide 5: frozen baseline
{
  const s = slideBase(5, "04 / System change 2");
  title(s, "A frozen two-branch detector gave a reproducible baseline");
  const cols = [
    { x: M, head: "CLIP L10", body: "Canonical 128×128\nJPEG-90\n768-d CLS" },
    { x: M + 260, head: "DINOv2-small", body: "Native RGB\n384-d patch mean" },
    { x: M + 520, head: "Two probes", body: "Independent scalers\nC = 0.01 / 1.0" },
    { x: M + 780, head: "50:50 fusion", body: "Mean branch scores\nthreshold 0.86056" },
  ];
  for (const c of cols) {
    box(s, { x: c.x, y: 230, w: 220, h: 2, fill: BLUE });
    text(s, { x: c.x, y: 252, w: 220, h: 40, value: c.head, size: 19, bold: true, color: BLUE });
    text(s, { x: c.x, y: 302, w: 220, h: 100, value: c.body, size: 16, color: MUTED, leading: 1.35 });
  }
  text(s, { x: M, y: 440, w: CW, h: 78, value: "Both backbones frozen. Only two linear probes learn. One scalar score, one frozen threshold, one artifact hash.", size: 21, color: INK, leading: 1.35 });
  const metrics = [
    ["In-domain AUROC", "0.9761"],
    ["TPR @ 1% FPR", "0.6837"],
    ["Artifact", "2cfa3e8d…"],
  ];
  let x = M;
  for (const [label, value] of metrics) {
    box(s, { x, y: 535, w: 340, h: 58, fill: LIGHT, line: RULE });
    text(s, { x: x + 18, y: 548, w: 150, h: 30, value: label, size: 14, color: MUTED });
    text(s, { x: x + 170, y: 544, w: 155, h: 34, value, size: 18, bold: true, color: BLUE, align: "right" });
    x += 360;
  }
  note(s, "WildFake 30k, group × condition 70/15/15. In-distribution, not cross-generator evidence. Method lineage: frozen linear probing (CLIP/DINO) · temperature scaling · selective prediction · domain fingerprint.", 610);
}

// ---------------------------------------------------------------- slide 6: external shock
{
  const s = slideBase(6, "05 / The failure");
  title(s, "The baseline failed where it mattered: modern generators and 32 px");
  const rows = [
    ["Independent test", "Frozen legacy", "What it means"],
    ["CIFAKE 32×32 full test", "AUROC 0.579  ·  TPR@1% 2.65%", "Near chance"],
    ["Synthbuster+ 13 generators", "AUROC 0.682  ·  TPR@1% 11.35%", "Heterogeneous"],
    ["OpenFakeTiny 2025-26", "AUROC 0.847  ·  TPR@1% 39.08%", "Family-dependent"],
    ["FLUX.1-dev paired win", "50.0%", "Coin flip"],
    ["Score saturation", "real median 0.991  ·  fake 0.996", "Threshold meaningless"],
  ];
  table(s, { x: M, y: 210, w: CW, rows: 6, values: rows, rowH: 58, size: 15, colTracks: [ {mode:"fr",value:1.35}, {mode:"fr",value:1.8}, {mode:"fr",value:1.05} ] });
  text(s, { x: M, y: 570, w: CW, h: 40, value: "A domain-coverage failure — not a bug in the ranking.", size: 22, bold: true, color: ACCENT });
  note(s, "CIFAKE and Synthbuster rows use the full frozen fusion; the OpenFake row uses the frozen CLIP branch (DINO mean is not cached for that test).", 620);
}

// ---------------------------------------------------------------- slide 7: diagnosis
{
  const s = slideBase(7, "06 / Diagnosis");
  title(s, "Two boundaries, two interventions: resolution and generator coverage");
  s.charts.add("bar", {
    position: { left: M, top: 210, width: 720, height: 360 },
    categories: ["BigGAN", "ADM", "GLIDE"],
    series: [
      { name: "Native", values: [0.937, 0.719, 0.896], fill: BLUE },
      { name: "JPEG 32×32", values: [0.554, 0.492, 0.413], fill: "#B7C7D9" },
    ],
    hasLegend: true,
    dataLabels: { showValue: true, position: "outEnd", numberFormatCode: "0.000" },
    yAxis: { min: 0.3, max: 1.0, numberFormatCode: "0.0", majorGridlines: { style: "solid", fill: RULE, width: 1 } },
  });
  text(s, { x: M + 750, y: 235, w: 380, h: 300, value: "Resolution alone collapses in-domain AUROC. Modern-generator failure is a separate boundary. One bigger probe would confound them — so we built two branches.", size: 19, color: MUTED, leading: 1.4 });
  note(s, "Same 500 real + 500 per generator samples, native vs resized to 32×32 / JPEG-90. Diagnostic control, not a new benchmark.", 610);
}

// ---------------------------------------------------------------- slide 8: low-res specialist
{
  const s = slideBase(8, "07 / System change 3");
  title(s, "Stop applying the high-resolution detector to 32-pixel inputs");
  stat(s, { x: M, y: 215, w: 300, value: "0.584", label: "frozen fusion AUROC · clean test", color: ACCENT });
  text(s, { x: M + 270, y: 238, w: 60, h: 40, value: "→", size: 34, bold: true, color: MUTED });
  stat(s, { x: M + 330, y: 215, w: 300, value: "0.995", label: "32×32 specialist AUROC", color: GREEN });
  stat(s, { x: M + 700, y: 215, w: 300, value: "90.2%", label: "TPR @ 1% FPR (from 2.7%)", color: GREEN });
  const rows = [
    ["Step", "Design choice"],
    ["Training data", "Official CIFAKE train split only"],
    ["Split", "70% fit / 15% dev / 15% calibration"],
    ["Leakage control", "378 exact train/test duplicates removed"],
    ["Routing rule", "max(width, height) ≤ 32 → specialist"],
  ];
  table(s, { x: M, y: 405, w: CW, rows: 5, values: rows, rowH: 40, size: 16, colTracks: [ {mode:"fr",value:1.0}, {mode:"fr",value:2.2} ] });
  note(s, "Clean test = 19,622 images after removing 378 exact train/test duplicates. A domain-specific branch, not a universal fix.", 628);
}

// ---------------------------------------------------------------- slide 9: modern branch
{
  const s = slideBase(9, "08 / System change 4");
  title(s, "2.5k modern images moved AUROC from 0.847 to 0.959");
  const rows = [
    ["Evaluation", "Legacy CLIP", "Modern branch"],
    ["OpenFakeTiny core_test (2025-26)", "0.847  ·  0.391", "0.959 ± 0.004  ·  0.584 ± 0.034"],
    ["OpenFakeTiny Reddit", "0.638  ·  0.090", "0.823 ± 0.008  ·  0.311 ± 0.033"],
    ["New families (66 fakes)", "0.888  ·  0.364", "0.908 ± 0.007  ·  0.367 ± 0.035"],
    ["WildFake test (legacy, seed 0)", "0.965  ·  0.518", "0.655  ·  0.184"],
  ];
  table(s, { x: M, y: 215, w: CW, rows: 5, values: rows, rowH: 64, size: 14, colTracks: [ {mode:"fr",value:1.55}, {mode:"fr",value:0.95}, {mode:"fr",value:1.35} ] });
  text(s, { x: M, y: 548, w: CW, h: 55, value: "Data coverage beats architecture — and the branch collapses on the legacy domain. That is why the system routes.", size: 20, bold: true, color: ACCENT, leading: 1.3 });
  note(s, "AUROC · TPR@1% FPR. Modern = 5-seed mean ± SD; system artifact = seed 0 (0.963/0.611). Legacy CLIP column; deployed legacy adds DINO mean (0.976 on WildFake).", 626);
}

// ---------------------------------------------------------------- slide 10: router + abstention
{
  const s = slideBase(10, "09 / System change 5");
  title(s, "The system knows which branch applies — or it abstains");
  const flow = [
    { x: M, head: "Image", body: "JPEG / PNG" },
    { x: M + 250, head: "Router", body: "legacy vs modern\nCLIP L10" },
    { x: M + 500, head: "Branch", body: "legacy / modern\n32px specialist" },
    { x: M + 750, head: "Decision", body: "ai / real\nabstain" },
  ];
  for (const f of flow) {
    box(s, { x: f.x, y: 210, w: 210, h: 108, fill: LIGHT, line: RULE, radius: 6 });
    text(s, { x: f.x + 16, y: 224, w: 180, h: 28, value: f.head, size: 18, bold: true, color: BLUE });
    text(s, { x: f.x + 16, y: 258, w: 180, h: 50, value: f.body, size: 14, color: MUTED, leading: 1.25 });
    if (f.x < M + 750) {
      text(s, { x: f.x + 214, y: 244, w: 30, h: 30, value: "→", size: 22, color: MUTED });
    }
  }
  const rows = [
    ["Router metric", "Held-out value"],
    ["Domain AUROC", "0.9985"],
    ["Route accuracy", "97.46%"],
    ["Abstain rate", "2.31%"],
    ["WildFake → legacy", "98.5%"],
    ["OpenFake → modern", "93.6%"],
  ];
  table(s, { x: M, y: 365, w: 560, rows: 6, values: rows, rowH: 38, size: 15, colTracks: [ {mode:"fr",value:1.2}, {mode:"fr",value:1.0} ] });
  text(s, { x: M + 600, y: 380, w: 520, h: 190, value: "The router is a supervised domain fingerprint, not a universal OOD detector. The ±1 logit band is fixed before test. Unknown inputs get `decision: abstain` — a valid system output. On a secondary Synthbuster+ check, 97.7% still routes legacy although the modern branch ranks better (0.682→0.809).", size: 16, color: MUTED, leading: 1.35 });
  note(s, "Router trained on WildFake train vs OpenFakeTiny core_train; calibrated on validation; test untouched. Route accuracy and abstain are on the mixed held-out set.", 628);
}

// ---------------------------------------------------------------- slide 11: system result
{
  const s = slideBase(11, "10 / The system");
  title(s, "The routed system keeps the right branch for each domain");
  const rows = [
    ["Domain", "Route", "AUROC", "TPR@1%", "Coverage", "TPR@thr"],
    ["WildFake (legacy)", "legacy 98.5%", "0.976", "0.684", "98.6%", "68.1%"],
    ["OpenFake 2025-26", "modern 93.6%", "0.963", "0.611", "94.6%", "42.7%"],
    ["OpenFake Reddit", "modern 96.6%", "0.831", "0.349", "97.0%", "30.7%"],
    ["CIFAKE 32×32", "specialist", "0.995", "0.902", "100%", "89.8%"],
  ];
  table(s, { x: M, y: 215, w: CW, rows: 5, values: rows, rowH: 58, size: 16, colTracks: [ {mode:"fr",value:1.45}, {mode:"fr",value:1.2}, {mode:"fr",value:0.8}, {mode:"fr",value:0.8}, {mode:"fr",value:0.9}, {mode:"fr",value:0.8} ] });
  text(s, { x: M, y: 520, w: CW, h: 55, value: "Old single model: 0.579 on CIFAKE and 0.682 on Synthbuster. New system: explicit route, calibrated score, or abstain.", size: 20, bold: true, color: GREEN, leading: 1.3 });
  note(s, "System artifact = seed 0; modern 5-seed mean 0.959 ± 0.004. Coverage = fraction receiving ai/real. 32px row from specialist report; others from system_eval.json.", 626);
}

// ---------------------------------------------------------------- slide 12: what we learned
{
  const s = slideBase(12, "11 / What we learned");
  title(s, "Five lessons that changed the system, not just the slides");
  const rows = [
    ["Lesson", "Evidence"],
    ["Benchmark construction can dominate the result", "Four confounds each moved AUROC by 0.07–0.51"],
    ["Domain shift is the real problem", "0.976 in-domain → 0.579 on CIFAKE"],
    ["Data coverage beats architecture", "2.5k modern images: 0.847 → 0.959"],
    ["A strong branch can collapse elsewhere", "Modern branch: 0.655 on legacy WildFake"],
    ["Calibration and routing are domain-specific", "Reddit ECE 0.259; Synthbuster 97.7% legacy"],
  ];
  table(s, { x: M, y: 210, w: CW, rows: 6, values: rows, rowH: 62, size: 16, colTracks: [ {mode:"fr",value:1.5}, {mode:"fr",value:1.7} ] });
  text(s, { x: M, y: 590, w: CW, h: 40, value: "We kept the negative results — they are the design inputs.", size: 21, bold: true, color: ACCENT });
}

// ---------------------------------------------------------------- slide 13: takeaway
{
  const s = slideBase(13, "12 / Takeaway");
  title(s, "A trustworthy detector is a system that knows its domain — and says when it doesn’t know");
  const cols = [
    { x: M, head: "Built", body: "Routed kernel\n3 branches + router\n88 tests passing · versioned artifacts" },
    { x: M + 360, head: "Evidence", body: "In-domain 0.976\nModern 0.959\n32px 0.995\nAbstain 2.31%" },
    { x: M + 720, head: "Next", body: "Target-domain routing/calibration\nHuman review + monitoring\nService layer" },
  ];
  for (const c of cols) {
    box(s, { x: c.x, y: 230, w: 330, h: 260, fill: LIGHT, line: RULE, radius: 8 });
    text(s, { x: c.x + 24, y: 248, w: 280, h: 36, value: c.head, size: 20, bold: true, color: BLUE });
    text(s, { x: c.x + 24, y: 298, w: 280, h: 170, value: c.body, size: 17, color: MUTED, leading: 1.45 });
  }
  text(s, { x: M, y: 545, w: CW, h: 50, value: "Thank you. Questions?", size: 30, bold: true, color: INK });
  note(s, "Functional kernel v1: docs/SYSTEM_KERNEL.md · docs/MODERN_BRANCH.md · experiments/system/system_eval.json", 628);
}

// ---------------------------------------------------------------- export
const buildRoot = path.resolve("presentation/build");
const outDir = path.join(buildRoot, "renders_v5");
await fs.mkdir(outDir, { recursive: true });
for (const [index, slide] of presentation.slides.items.entries()) {
  const stem = `slide-${String(index + 1).padStart(2, "0")}`;
  const png = await presentation.export({ slide, format: "png", scale: 1 });
  await fs.writeFile(path.join(outDir, `${stem}.png`), new Uint8Array(await png.arrayBuffer()));
}
const candidate = path.join(buildRoot, "deck_v5_candidate.pptx");
await (await PresentationFile.exportPptx(presentation)).save(candidate);
console.log("wrote", candidate);
