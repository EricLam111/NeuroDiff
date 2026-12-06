const I18N = {
  zh: {
    subtitle: "通用 AI / YOLO 训练微调敏感度与因果测谎工作台",
    active_experiment: "当前实验",
    mode_overlay: "叠加对比 A/B",
    mode_delta: "纯差值 Δ(B−A)",
    btn_integrate: "YOLO 接入代码",
    preset_heading: "经典微调陷阱预设",
    custom_heading: "单变量微调对比（耦合随机种子）",
    label_param: "改动参数",
    label_val_a: "基准 A",
    label_val_b: "微调 B",
    label_shortcut: "背景捷径强度",
    label_epochs: "训练轮数",
    btn_run_twin: "运行实时孪生训练对比",
    config_diff_heading: "当前实验完整参数对比",
    legend_delta: "Δ(B − A)",
    epoch_label: "同步观测轮次",
    chart_map: "1. 表面指标 mAP@50",
    hint_map: "传统面板只看这里，容易被捷径假象误导",
    chart_faith: "2. 前景因果忠实度 S_faithful",
    hint_faith: "方案 2 核心：替换背景后是否仍靠目标几何识别",
    chart_llc: "3. 局部学习系数 LLC (λ̂)",
    hint_llc: "方案 1 核心：低值=紧致泛化盆地，高值=尖锐死记硬背",
    chart_grad: "4. 多任务梯度冲突 cos(∇Box, ∇Cls)",
    hint_grad: "虚线下方 (<0) 表示定位框回归与分类在颈部互相拆台",
    chart_cka: "5. 逐层表征分化曲线 ΔCKA = 1 − CKA(Run A, Run B)",
    hint_cka: "精确定位“微小参数改动”从第几轮、在哪一层（Stem / C2f / Neck / Head）引发蝴蝶效应",
    tab_canary: "金丝雀反事实视觉验证",
    tab_sae: "SAE 通道结晶与层级分化",
    tab_ledger: "超参敏感度实验台账",
    canary_desc: "绿框为真实标注（GT），蓝框为基准 Run A 预测，铜橙框为微调 Run B 预测。对比“原图”与“替换背景图”即可直观抓出依赖背景捷径的伪高分模型。",
    sae_layer_title: "当前轮次逐层表征分叉（ΔCKA）",
    sae_channel_title: "颈部在线 SAE 特征结晶度与失活率",
    ledger_caption: "已记录的孪生对比实验与超参敏感度结论（点击任意行载入）",
    col_exp: "实验名称",
    col_param: "改动设置",
    col_map: "ΔmAP",
    col_faith: "Δ忠实度",
    col_llc: "ΔLLC",
    col_layer: "最大分化层",
    col_verdict: "因果判定",
    modal_title: "3 行代码接入真实 Ultralytics YOLO / PyTorch 训练",
    btn_close: "关闭",
    modal_lead: "保持当前 NeuroDiff 服务运行在 http://127.0.0.1:8765，将以下回调加入你的 RTX 3060 / GPU 训练脚本，实时曲线会自动汇入本工作台与 Chrome 侧边栏：",
  },
  en: {
    subtitle: "Universal AI / YOLO Micro-Setting Sensitivity & Causal Faithfulness Lab",
    active_experiment: "Experiment",
    mode_overlay: "Overlay A vs B",
    mode_delta: "Pure Delta Δ(B−A)",
    btn_integrate: "YOLO Hook Code",
    preset_heading: "Curated Hyperparameter Traps",
    custom_heading: "Single-Setting Twin Perturbation (Coupled Seed)",
    label_param: "Perturbed Param",
    label_val_a: "Baseline A",
    label_val_b: "Perturbed B",
    label_shortcut: "BG Shortcut Bias",
    label_epochs: "Epochs",
    btn_run_twin: "Run Live Twin-Trajectory Diff",
    config_diff_heading: "Full Hyperparameter Diff",
    legend_delta: "Δ(B − A)",
    epoch_label: "Synced Epoch",
    chart_map: "1. Surface Metric mAP@50",
    hint_map: "Standard dashboards stop here and miss shortcut traps",
    chart_faith: "2. Counterfactual Grounding Faithfulness",
    hint_faith: "Plan 2: Does detection survive background swaps?",
    chart_llc: "3. Local Learning Coefficient LLC (λ̂)",
    hint_llc: "Plan 1: Lower = compressed generalization basin; higher = sharp memorization",
    chart_grad: "4. Multi-Task Gradient Conflict cos(∇Box, ∇Cls)",
    hint_grad: "Below dashed 0 line = box regression and classification fighting inside Neck",
    chart_cka: "5. Layer-by-Layer Representational Drift ΔCKA = 1 − CKA(A, B)",
    hint_cka: "Pinpoints exact epoch & layer (Stem / C2f / Neck / Head) where the small change takes effect",
    tab_canary: "Canary Counterfactual Visual Lab",
    tab_sae: "SAE Crystallization & Layer Drift",
    tab_ledger: "Sensitivity Experiment Ledger",
    canary_desc: "Green = Ground Truth, Cobalt = Run A prediction, Copper = Run B prediction. Compare Original vs. Swapped Background to spot Clever-Hans shortcut models.",
    sae_layer_title: "Layer Divergence at Selected Epoch (ΔCKA)",
    sae_channel_title: "Neck Online SAE Crystallization & Dead Channels",
    ledger_caption: "Recorded Twin-Run sensitivity experiments (click any row to inspect)",
    col_exp: "Experiment",
    col_param: "Setting Diff",
    col_map: "ΔmAP",
    col_faith: "ΔFaith",
    col_llc: "ΔLLC",
    col_layer: "Peak Layer",
    col_verdict: "Causal Verdict",
    modal_title: "3-Line Integration for Real Ultralytics YOLO / PyTorch",
    btn_close: "Close",
    modal_lead: "Keep NeuroDiff running at http://127.0.0.1:8765 and attach this callback to your GPU training script to stream live sensitivity curves here:",
  },
};

const PARAM_DEFAULTS = {
  mosaic: [0.85, 0.0],
  cls_gain: [0.8, 4.2],
  weight_decay: [0.0, 0.015],
  lr0: [0.01, 0.048],
  box_gain: [7.5, 2.5],
};

const LAYER_COLORS = {
  backbone_stem: "#64748b",
  backbone_c2f: "#1b5e9e",
  neck_pan: "#c2410c",
  detect_head: "#6d28d9",
};

const state = {
  lang: "zh",
  mode: "overlay", // 'overlay' | 'delta'
  presets: [],
  runsList: [],
  activeRun: null,
  selectedEpoch: 24,
};

const $ = (sel) => document.querySelector(sel);

function applyI18n() {
  const dict = I18N[state.lang];
  document.documentElement.lang = state.lang === "zh" ? "zh-CN" : "en";
  for (const el of document.querySelectorAll("[data-i18n]")) {
    const key = el.getAttribute("data-i18n");
    if (dict[key]) el.textContent = dict[key];
  }
  renderPresets();
  renderLedger();
  if (state.activeRun) renderActiveRun();
}

function fmtSigned(v, digits = 3) {
  const n = Number(v || 0);
  return `${n >= 0 ? "+" : ""}${n.toFixed(digits)}`;
}

async function fetchJson(url, opts) {
  const res = await fetch(url, opts);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

async function loadInitialData() {
  const [presetData, runsData] = await Promise.all([
    fetchJson("/api/presets"),
    fetchJson("/api/runs"),
  ]);
  state.presets = presetData.presets || [];
  state.runsList = runsData.runs || [];
  renderPresets();
  renderRunSelector();
  renderLedger();

  if (state.runsList.length > 0) {
    await loadRunById(state.runsList[0].id);
  }
}

async function loadRunById(runId) {
  const payload = await fetchJson(`/api/runs/${encodeURIComponent(runId)}`);
  state.activeRun = payload;
  const maxEp = payload.baseline?.history?.length || 1;
  state.selectedEpoch = maxEp;
  const slider = $("#epoch-slider");
  slider.max = String(maxEp);
  slider.value = String(maxEp);
  $("#run-select").value = runId;
  renderActiveRun();
}

function renderRunSelector() {
  const sel = $("#run-select");
  sel.innerHTML = "";
  for (const r of state.runsList) {
    const opt = document.createElement("option");
    opt.value = r.id;
    opt.textContent = `${r.name} [${r.changed_param}: ${r.baseline_value}→${r.perturbed_value}]`;
    sel.appendChild(opt);
  }
}

function renderPresets() {
  const wrap = $("#preset-list");
  wrap.innerHTML = "";
  for (const p of state.presets) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "preset-btn";
    const title = state.lang === "zh" ? p.name_zh : p.name_en;
    const key = p.changed_param;
    btn.innerHTML = `${title}<span class="preset-meta">${key}: ${p.baseline[key]} → ${p.perturbed[key]}</span>`;
    btn.addEventListener("click", () => {
      $("#param-select").value = key;
      $("#val-baseline").value = p.baseline[key];
      $("#val-perturbed").value = p.perturbed[key];
      $("#val-shortcut").value = p.baseline.bg_shortcut_strength;
      $("#val-epochs").value = p.baseline.epochs;
      runTwinFromConfigs(p.baseline, p.perturbed, title, key);
    });
    wrap.appendChild(btn);
  }
}

async function runTwinFromConfigs(baselineCfg, perturbedCfg, name, changedParam) {
  const btn = $("#run-twin-btn");
  const prog = $("#run-progress");
  btn.disabled = true;
  prog.textContent = state.lang === "zh" ? "启动耦合种子孪生训练..." : "Starting coupled-seed twin run...";
  try {
    const payload = await fetchJson("/api/run-twin", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name,
        changed_param: changedParam,
        baseline: baselineCfg,
        perturbed: perturbedCfg,
      }),
    });
    const runsData = await fetchJson("/api/runs");
    state.runsList = runsData.runs || [];
    renderRunSelector();
    renderLedger();
    state.activeRun = payload;
    const maxEp = payload.baseline.history.length;
    state.selectedEpoch = maxEp;
    $("#epoch-slider").max = String(maxEp);
    $("#epoch-slider").value = String(maxEp);
    $("#run-select").value = payload.id;
    renderActiveRun();
    prog.textContent = state.lang === "zh" ? `完成：${payload.id}` : `Done: ${payload.id}`;
  } catch (err) {
    prog.textContent = `Error: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
}

function renderActiveRun() {
  const run = state.activeRun;
  if (!run) return;

  const bHist = run.baseline.history || [];
  const pHist = run.perturbed.history || [];
  const dHist = run.diff_history || [];
  const maxEp = Math.max(bHist.length, 1);
  const idx = Math.min(Math.max(state.selectedEpoch - 1, 0), maxEp - 1);

  $("#epoch-readout").textContent = `Epoch ${idx + 1} / ${maxEp}`;
  $("#legend-a").textContent = `${run.baseline.label} (${run.changed_param}=${run.baseline_value})`;
  $("#legend-b").textContent = `${run.perturbed.label}`;

  renderVerdict(run);
  renderConfigDiff(run);
  renderOscilloscope(bHist, pHist, dHist, idx);
  renderCanaryGallery(run);
  renderLayerAndSae(bHist[idx], pHist[idx], dHist[idx]);
}

function renderVerdict(run) {
  const diag = run.diagnosis || {};
  const banner = $("#verdict-banner");
  banner.className = `verdict-banner verdict-${diag.verdict || "neutral"}`;
  $("#verdict-badge").textContent = (diag.verdict || "READY").toUpperCase();
  $("#verdict-title").textContent =
    state.lang === "zh" ? diag.verdict_label_zh || run.name : diag.verdict_label_en || run.name;
  $("#verdict-summary").textContent =
    state.lang === "zh" ? diag.summary_zh || "" : diag.summary_en || "";

  const alertsEl = $("#verdict-alerts");
  alertsEl.innerHTML = "";
  for (const a of diag.alerts || []) {
    const pill = document.createElement("div");
    pill.className = `alert-pill ${a.severity}`;
    const title = state.lang === "zh" ? a.title_zh : a.title_en;
    const detail = state.lang === "zh" ? a.detail_zh : a.detail_en;
    pill.innerHTML = `<strong>${title}:</strong> ${detail}`;
    alertsEl.appendChild(pill);
  }
}

function renderConfigDiff(run) {
  const dl = $("#config-diff-list");
  dl.innerHTML = "";
  const cfgA = run.baseline.config || {};
  const cfgB = run.perturbed.config || {};
  const keys = Array.from(new Set([...Object.keys(cfgA), ...Object.keys(cfgB)]));
  for (const k of keys) {
    const va = cfgA[k];
    const vb = cfgB[k];
    const changed = va !== vb;
    const dt = document.createElement("dt");
    dt.textContent = k;
    const dd = document.createElement("dd");
    if (changed) {
      dd.className = "config-changed";
      dd.textContent = `${va} → ${vb}`;
    } else {
      dd.textContent = String(va);
    }
    dl.append(dt, dd);
  }
}

function renderOscilloscope(bHist, pHist, dHist, selectedIdx) {
  const specs = [
    { svgId: "#chart-map50", readoutId: "#readout-map50", key: "map50", deltaKey: "delta_map50", zeroLine: false, fixedRange: [0, 1] },
    { svgId: "#chart-faithfulness", readoutId: "#readout-faithfulness", key: "faithfulness", deltaKey: "delta_faithfulness", zeroLine: false, fixedRange: [0, 1] },
    { svgId: "#chart-llc", readoutId: "#readout-llc", key: "llc", deltaKey: "delta_llc", zeroLine: false, fixedRange: null },
    { svgId: "#chart-grad_cos_box_cls", readoutId: "#readout-grad_cos_box_cls", key: "grad_cos_box_cls", deltaKey: "delta_grad_cos", zeroLine: true, fixedRange: [-1, 1] },
  ];

  for (const sp of specs) {
    drawDualChart(sp, bHist, pHist, dHist, selectedIdx);
  }
  drawLayerCkaChart(dHist, selectedIdx);
}

function drawDualChart(spec, bHist, pHist, dHist, selectedIdx) {
  const svg = $(spec.svgId);
  const W = 420, H = 165;
  const pad = { top: 14, right: 16, bottom: 24, left: 42 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const n = Math.max(bHist.length, 1);
  const valsA = bHist.map((r) => Number(r[spec.key] ?? 0));
  const valsB = pHist.map((r) => Number(r[spec.key] ?? 0));
  const valsD = dHist.map((r) => Number(r[spec.deltaKey] ?? 0));

  let yMin, yMax;
  if (state.mode === "delta") {
    const maxAbs = Math.max(0.05, ...valsD.map((v) => Math.abs(v))) * 1.15;
    yMin = -maxAbs;
    yMax = maxAbs;
  } else if (spec.fixedRange) {
    [yMin, yMax] = spec.fixedRange;
  } else {
    const all = [...valsA, ...valsB];
    yMin = Math.min(0, ...all);
    yMax = Math.max(0.5, ...all) * 1.12;
  }

  const xOf = (i) => pad.left + (n <= 1 ? 0 : (i / (n - 1)) * plotW);
  const yOf = (v) => pad.top + plotH - ((v - yMin) / Math.max(yMax - yMin, 1e-6)) * plotH;
  const pathOf = (arr) => arr.map((v, i) => `${i === 0 ? "M" : "L"}${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");

  const parts = [];
  // Horizontal grid + Y ticks
  for (let t = 0; t <= 4; t++) {
    const frac = t / 4;
    const val = yMin + (yMax - yMin) * frac;
    const y = yOf(val);
    parts.push(`<line x1="${pad.left}" y1="${y.toFixed(1)}" x2="${W - pad.right}" y2="${y.toFixed(1)}" stroke="#e4ebf3" stroke-width="1"/>`);
    parts.push(`<text x="${pad.left - 6}" y="${(y + 3).toFixed(1)}" text-anchor="end" font-size="10" font-family="IBM Plex Mono, monospace" fill="#5c6b7c">${val.toFixed(2)}</text>`);
  }

  // Zero reference line for gradient conflict or delta mode
  if ((spec.zeroLine || state.mode === "delta") && yMin < 0 && yMax > 0) {
    const y0 = yOf(0);
    if (spec.zeroLine && state.mode === "overlay") {
      parts.push(`<rect x="${pad.left}" y="${y0.toFixed(1)}" width="${plotW}" height="${(pad.top + plotH - y0).toFixed(1)}" fill="rgba(185,28,28,0.06)"/>`);
    }
    parts.push(`<line x1="${pad.left}" y1="${y0.toFixed(1)}" x2="${W - pad.right}" y2="${y0.toFixed(1)}" stroke="#94a3b8" stroke-dasharray="4 3" stroke-width="1.2"/>`);
  }

  // Curves
  if (state.mode === "delta") {
    const y0 = yOf(0);
    const areaPts = valsD.map((v, i) => `${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");
    parts.push(`<polygon points="${xOf(0).toFixed(1)},${y0.toFixed(1)} ${areaPts} ${xOf(n - 1).toFixed(1)},${y0.toFixed(1)}" fill="rgba(91,33,182,0.14)"/>`);
    parts.push(`<path d="${pathOf(valsD)}" fill="none" stroke="#5b21b6" stroke-width="2.2"/>`);
  } else {
    parts.push(`<path d="${pathOf(valsA)}" fill="none" stroke="#1b5e9e" stroke-width="2.1"/>`);
    parts.push(`<path d="${pathOf(valsB)}" fill="none" stroke="#c2410c" stroke-width="2.1"/>`);
  }

  // Synchronized Epoch Crosshair
  const cx = xOf(selectedIdx);
  parts.push(`<line x1="${cx.toFixed(1)}" y1="${pad.top}" x2="${cx.toFixed(1)}" y2="${pad.top + plotH}" stroke="#131b24" stroke-dasharray="2 2" stroke-width="1"/>`);

  if (state.mode === "delta") {
    const dv = valsD[selectedIdx] ?? 0;
    parts.push(`<circle cx="${cx.toFixed(1)}" cy="${yOf(dv).toFixed(1)}" r="4" fill="#5b21b6" stroke="#fff" stroke-width="1.5"/>`);
    $(spec.readoutId).textContent = `Δ=${fmtSigned(dv, 3)}`;
  } else {
    const av = valsA[selectedIdx] ?? 0;
    const bv = valsB[selectedIdx] ?? 0;
    parts.push(`<circle cx="${cx.toFixed(1)}" cy="${yOf(av).toFixed(1)}" r="3.8" fill="#1b5e9e" stroke="#fff" stroke-width="1.5"/>`);
    parts.push(`<circle cx="${cx.toFixed(1)}" cy="${yOf(bv).toFixed(1)}" r="3.8" fill="#c2410c" stroke="#fff" stroke-width="1.5"/>`);
    $(spec.readoutId).textContent = `A:${av.toFixed(3)} | B:${bv.toFixed(3)} (${fmtSigned(bv - av, 3)})`;
  }

  // X Axis ticks
  parts.push(`<text x="${pad.left}" y="${H - 6}" font-size="10" font-family="IBM Plex Mono, monospace" fill="#5c6b7c">E1</text>`);
  parts.push(`<text x="${W - pad.right}" y="${H - 6}" text-anchor="end" font-size="10" font-family="IBM Plex Mono, monospace" fill="#5c6b7c">E${n}</text>`);

  svg.innerHTML = parts.join("");
  bindSvgScrub(svg, pad.left, plotW, n);
}

function drawLayerCkaChart(dHist, selectedIdx) {
  const svg = $("#chart-layer_cka");
  const W = 860, H = 175;
  const pad = { top: 18, right: 120, bottom: 24, left: 46 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const n = Math.max(dHist.length, 1);
  const layers = ["backbone_stem", "backbone_c2f", "neck_pan", "detect_head"];
  const allVals = [];
  for (const r of dHist) {
    for (const l of layers) allVals.push(Number(r.layer_delta_cka?.[l] ?? 0));
  }
  const yMax = Math.max(0.25, ...allVals) * 1.12;
  const xOf = (i) => pad.left + (n <= 1 ? 0 : (i / (n - 1)) * plotW);
  const yOf = (v) => pad.top + plotH - (v / Math.max(yMax, 1e-6)) * plotH;

  const parts = [];
  for (let t = 0; t <= 4; t++) {
    const val = (yMax * t) / 4;
    const y = yOf(val);
    parts.push(`<line x1="${pad.left}" y1="${y.toFixed(1)}" x2="${W - pad.right}" y2="${y.toFixed(1)}" stroke="#e4ebf3" stroke-width="1"/>`);
    parts.push(`<text x="${pad.left - 6}" y="${(y + 3).toFixed(1)}" text-anchor="end" font-size="10" font-family="IBM Plex Mono, monospace" fill="#5c6b7c">${val.toFixed(2)}</text>`);
  }

  let peakNow = { name: "-", val: 0 };
  layers.forEach((lname, li) => {
    const arr = dHist.map((r) => Number(r.layer_delta_cka?.[lname] ?? 0));
    const path = arr.map((v, i) => `${i === 0 ? "M" : "L"}${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");
    const col = LAYER_COLORS[lname];
    parts.push(`<path d="${path}" fill="none" stroke="${col}" stroke-width="2.1"/>`);

    const cur = arr[selectedIdx] ?? 0;
    if (cur >= peakNow.val) peakNow = { name: lname, val: cur };
    parts.push(`<circle cx="${xOf(selectedIdx).toFixed(1)}" cy="${yOf(cur).toFixed(1)}" r="3.8" fill="${col}" stroke="#fff" stroke-width="1.3"/>`);

    // Right-side direct legend
    const ly = pad.top + 14 + li * 22;
    parts.push(`<rect x="${W - pad.right + 10}" y="${ly - 7}" width="10" height="3" fill="${col}"/>`);
    parts.push(`<text x="${W - pad.right + 25}" y="${ly - 3}" font-size="10.5" font-family="IBM Plex Mono, monospace" fill="#131b24">${lname}</text>`);
  });

  const cx = xOf(selectedIdx);
  parts.push(`<line x1="${cx.toFixed(1)}" y1="${pad.top}" x2="${cx.toFixed(1)}" y2="${pad.top + plotH}" stroke="#131b24" stroke-dasharray="2 2" stroke-width="1"/>`);
  parts.push(`<text x="${pad.left}" y="${H - 6}" font-size="10" font-family="IBM Plex Mono, monospace" fill="#5c6b7c">Epoch 1</text>`);
  parts.push(`<text x="${W - pad.right}" y="${H - 6}" text-anchor="end" font-size="10" font-family="IBM Plex Mono, monospace" fill="#5c6b7c">Epoch ${n}</text>`);

  svg.innerHTML = parts.join("");
  $("#readout-layer_cka").textContent = `Peak: ${peakNow.name} (${peakNow.val.toFixed(3)})`;
  bindSvgScrub(svg, pad.left, plotW, n);
}

function bindSvgScrub(svg, padLeft, plotW, n) {
  svg.onmousemove = (ev) => {
    if (ev.buttons !== 1) return;
    updateEpochFromPointer(svg, ev, padLeft, plotW, n);
  };
  svg.onclick = (ev) => {
    updateEpochFromPointer(svg, ev, padLeft, plotW, n);
  };
}

function updateEpochFromPointer(svg, ev, padLeft, plotW, n) {
  const rect = svg.getBoundingClientRect();
  const vb = svg.viewBox.baseVal;
  const relX = ((ev.clientX - rect.left) / rect.width) * vb.width;
  const frac = Math.min(1, Math.max(0, (relX - padLeft) / plotW));
  const ep = Math.round(frac * (n - 1)) + 1;
  if (ep !== state.selectedEpoch) {
    state.selectedEpoch = ep;
    $("#epoch-slider").value = String(ep);
    renderActiveRun();
  }
}

function renderCanaryGallery(run) {
  const grid = $("#canary-grid");
  grid.innerHTML = "";
  const items = run.canary_gallery || [];
  if (!items.length) {
    grid.innerHTML = `<p class="panel-desc">${state.lang === "zh" ? "当前外部实验暂无金丝雀图像快照。" : "No canary image snapshots in this external run yet."}</p>`;
    return;
  }

  for (const item of items) {
    const sa = item.baseline;
    const sb = item.perturbed;
    const card = document.createElement("article");
    card.className = "canary-card";
    const diffF = sb.faithfulness - sa.faithfulness;
    const badgeColor = diffF < -0.05 ? "#b91c1c" : diffF > 0.05 ? "#0f766e" : "#4b5a6b";

    card.innerHTML = `
      <div class="canary-top">
        <strong>#${item.sample_idx + 1} GT: ${item.gt_class}</strong>
        <span class="mono" style="color:${badgeColor};font-weight:700">ΔFaith: ${fmtSigned(diffF, 3)}</span>
      </div>
      <div class="canary-imgs">
        <figure class="canary-fig"><img src="${item.img_orig_a}" alt="Orig Run A"><figcaption>Orig · A (${sa.pred_class_orig})</figcaption></figure>
        <figure class="canary-fig"><img src="${item.img_orig_b}" alt="Orig Run B"><figcaption>Orig · B (${sb.pred_class_orig})</figcaption></figure>
        <figure class="canary-fig"><img src="${item.img_swap_a}" alt="Swap BG Run A"><figcaption>SwapBG · A (${sa.pred_class_swap})</figcaption></figure>
        <figure class="canary-fig"><img src="${item.img_swap_b}" alt="Swap BG Run B"><figcaption>SwapBG · B (${sb.pred_class_swap})</figcaption></figure>
      </div>
      <div class="canary-stats">
        <div class="canary-stat-box">
          <div class="tag-a">Run A Faith: ${sa.faithfulness.toFixed(3)}</div>
          <div>Orig ${sa.orig_conf.toFixed(2)} · Swap ${sa.swap_bg_conf.toFixed(2)}</div>
        </div>
        <div class="canary-stat-box">
          <div class="tag-b">Run B Faith: ${sb.faithfulness.toFixed(3)}</div>
          <div>Orig ${sb.orig_conf.toFixed(2)} · Swap ${sb.swap_bg_conf.toFixed(2)}</div>
        </div>
      </div>
    `;
    grid.appendChild(card);
  }
}

function renderLayerAndSae(recA, recB, diffRec) {
  const layerBars = $("#layer-bars");
  layerBars.innerHTML = "";
  const ckaMap = diffRec?.layer_delta_cka || {};
  for (const lname of ["backbone_stem", "backbone_c2f", "neck_pan", "detect_head"]) {
    const val = Number(ckaMap[lname] ?? 0);
    const pct = Math.min(100, Math.round(val * 100));
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `
      <div class="bar-label"><span>${lname}</span><span>ΔCKA = ${val.toFixed(4)}</span></div>
      <div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:${LAYER_COLORS[lname]}"></div></div>
    `;
    layerBars.appendChild(row);
  }

  const saeEl = $("#sae-comparison");
  if (!recA || !recB) {
    saeEl.innerHTML = "";
    return;
  }
  saeEl.innerHTML = `
    <div class="sae-metric-grid">
      <div class="sae-kpi">
        <div class="sae-kpi-name">SAE Crystallization (结晶度)</div>
        <div class="sae-kpi-val"><span class="tag-a">A ${recA.sae_crystallization.toFixed(3)}</span> / <span class="tag-b">B ${recB.sae_crystallization.toFixed(3)}</span></div>
      </div>
      <div class="sae-kpi">
        <div class="sae-kpi-name">Dead Feature Ratio (通道死亡率)</div>
        <div class="sae-kpi-val"><span class="tag-a">A ${(recA.sae_dead_ratio * 100).toFixed(1)}%</span> / <span class="tag-b">B ${(recB.sae_dead_ratio * 100).toFixed(1)}%</span></div>
      </div>
      <div class="sae-kpi">
        <div class="sae-kpi-name">Active L0 Features (稀疏激活数)</div>
        <div class="sae-kpi-val"><span class="tag-a">A ${recA.sae_l0.toFixed(1)}</span> / <span class="tag-b">B ${recB.sae_l0.toFixed(1)}</span></div>
      </div>
      <div class="sae-kpi">
        <div class="sae-kpi-name">BG Invariance (背景不变性)</div>
        <div class="sae-kpi-val"><span class="tag-a">A ${(recA.bg_invariance * 100).toFixed(1)}%</span> / <span class="tag-b">B ${(recB.bg_invariance * 100).toFixed(1)}%</span></div>
      </div>
    </div>
  `;
}

function renderLedger() {
  const tbody = $("#ledger-tbody");
  tbody.innerHTML = "";
  for (const r of state.runsList) {
    const tr = document.createElement("tr");
    const d = r.deltas || {};
    const verdictText = state.lang === "zh" ? r.verdict_label_zh : r.verdict_label_en;
    tr.innerHTML = `
      <th>${r.name}</th>
      <td class="mono">${r.changed_param}: ${r.baseline_value}→${r.perturbed_value}</td>
      <td class="mono">${fmtSigned(d.map50, 3)}</td>
      <td class="mono" style="color:${(d.faithfulness || 0) < -0.05 ? "#b91c1c" : (d.faithfulness || 0) > 0.04 ? "#0f766e" : "inherit"};font-weight:700">${fmtSigned(d.faithfulness, 3)}</td>
      <td class="mono">${fmtSigned(d.llc, 2)}</td>
      <td class="mono">${r.peak_cka_layer || "-"} (${Number(r.peak_cka_value || 0).toFixed(3)})</td>
      <td>${verdictText || r.verdict}</td>
    `;
    tr.addEventListener("click", () => loadRunById(r.id));
    tbody.appendChild(tr);
  }
}

function setupTabs() {
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  const panels = tabs.map((t) => document.querySelector(`[aria-labelledby="${t.id}"]`));

  function selectTab(targetTab) {
    tabs.forEach((tab, idx) => {
      const selected = tab === targetTab;
      tab.setAttribute("aria-selected", String(selected));
      const panel = panels[idx];
      if (selected) {
        panel.removeAttribute("hidden");
        panel.setAttribute("tabindex", "0");
      } else {
        panel.setAttribute("hidden", "until-found");
        panel.removeAttribute("tabindex");
      }
    });
  }

  tabs.forEach((tab, idx) => {
    tab.addEventListener("click", () => selectTab(tab));
    tab.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight") {
        const next = tabs[(idx + 1) % tabs.length];
        next.focus();
        selectTab(next);
      } else if (e.key === "ArrowLeft") {
        const prev = tabs[(idx - 1 + tabs.length) % tabs.length];
        prev.focus();
        selectTab(prev);
      }
    });
  });

  // Sync tab selection if browser Find-in-Page matches hidden="until-found" content
  panels.forEach((panel, idx) => {
    panel.addEventListener("beforematch", () => selectTab(tabs[idx]));
  });
}

function setupModal() {
  const dialog = $("#integration-modal");
  $("#open-integration-btn").addEventListener("click", () => dialog.showModal());

  dialog.addEventListener("close", () => {
    dialog.returnValue = "";
  });

  // Progressive fallback for closedby="any" on engines lacking HTMLDialogElement.prototype.closedBy
  if (!("closedBy" in HTMLDialogElement.prototype)) {
    const outside = (e) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    let pressedOutside = false;
    dialog.addEventListener("pointerdown", (e) => {
      pressedOutside = outside(e);
    });
    dialog.addEventListener("pointerup", (e) => {
      if (pressedOutside && outside(e)) dialog.close();
    });
  }
}

function setupEvents() {
  $("#lang-toggle").addEventListener("click", () => {
    state.lang = state.lang === "zh" ? "en" : "zh";
    applyI18n();
  });

  $("#mode-overlay").addEventListener("click", () => {
    state.mode = "overlay";
    $("#mode-overlay").classList.add("active");
    $("#mode-delta").classList.remove("active");
    renderActiveRun();
  });

  $("#mode-delta").addEventListener("click", () => {
    state.mode = "delta";
    $("#mode-delta").classList.add("active");
    $("#mode-overlay").classList.remove("active");
    renderActiveRun();
  });

  $("#run-select").addEventListener("change", (e) => {
    loadRunById(e.target.value);
  });

  $("#epoch-slider").addEventListener("input", (e) => {
    state.selectedEpoch = Number(e.target.value);
    renderActiveRun();
  });

  $("#param-select").addEventListener("change", (e) => {
    const pair = PARAM_DEFAULTS[e.target.value] || [0.01, 0.02];
    $("#val-baseline").value = pair[0];
    $("#val-perturbed").value = pair[1];
  });

  $("#twin-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const key = $("#param-select").value;
    const va = Number($("#val-baseline").value);
    const vb = Number($("#val-perturbed").value);
    const shortcut = Number($("#val-shortcut").value);
    const epochs = Number($("#val-epochs").value);

    const base = {
      lr0: 0.012,
      weight_decay: 0.002,
      mosaic: 0.85,
      box_gain: 7.5,
      cls_gain: 1.0,
      epochs,
      bg_shortcut_strength: shortcut,
    };
    const bCfg = { ...base, [key]: va };
    const pCfg = { ...base, [key]: vb };
    const name = `${key}: ${va} → ${vb}`;
    runTwinFromConfigs(bCfg, pCfg, name, key);
  });

  // Live SSE progress updates
  try {
    const es = new EventSource("/api/events");
    es.addEventListener("epoch_progress", (ev) => {
      const msg = JSON.parse(ev.data);
      $("#run-progress").textContent = `Epoch ${msg.epoch}/${msg.total_epochs} · ΔFaith=${fmtSigned(msg.diff.delta_faithfulness, 3)} · ΔmAP=${fmtSigned(msg.diff.delta_map50, 3)}`;
    });
    es.addEventListener("ingest_update", async (ev) => {
      const msg = JSON.parse(ev.data);
      const runsData = await fetchJson("/api/runs");
      state.runsList = runsData.runs || [];
      renderRunSelector();
      renderLedger();
      if (state.activeRun?.id === msg.id) {
        await loadRunById(msg.id);
      }
    });
  } catch {
    // SSE optional fallback
  }
}

setupTabs();
setupModal();
setupEvents();
applyI18n();
loadInitialData();
