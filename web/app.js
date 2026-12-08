const I18N = {
  zh: {
    subtitle: "通用 AI / YOLO 训练微调敏感度、实时热控与因果测谎工作台",
    active_experiment: "当前实验",
    mode_overlay: "叠加对比 A/B",
    mode_delta: "纯差值 Δ(B−A)",
    btn_integrate: "YOLO / Agent 接入",
    live_heading: "实时中途热控台（Live Steering）",
    live_scenario: "实时演示场景",
    live_mode: "协同模式",
    live_speed: "每轮节奏 (ms)",
    btn_start_live: "启动实时可控训练",
    btn_pause: "暂停",
    btn_resume: "继续",
    btn_rollback: "快照悔棋",
    btn_stop: "停止",
    hotpatch_title: "中途热改当前训练参数（不重启）",
    btn_hotpatch: "⚡ 立即热更新参数到运行中模型",
    preset_heading: "经典微调陷阱预设（快速批跑）",
    custom_heading: "单变量微调对比（耦合随机种子）",
    label_param: "改动参数",
    label_val_a: "基准 A",
    label_val_b: "微调 B",
    label_shortcut: "背景捷径强度",
    label_epochs: "训练轮数",
    btn_run_twin: "运行快速离线孪生对比",
    config_diff_heading: "当前实验完整参数对比",
    advisor_heading: "AI 最佳改动处方推荐（Best-Change Advisor）",
    advisor_sub: "基于实时 5 条因果曲线自动排序 · 支持训练中途一键热应用",
    legend_delta: "Δ(B − A)",
    legend_pin: "⚡ 中途干预标记",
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
    hint_cka: "精确定位“微小参数改动”与中途热干预在各层（Stem / C2f / Neck / Head）的传播轨迹",
    tab_canary: "金丝雀反事实视觉验证",
    tab_sae: "SAE 通道结晶与层级分化",
    tab_interventions: "中途干预与快照回滚日志",
    tab_ledger: "超参敏感度实验台账",
    canary_desc: "绿框为真实标注（GT），蓝框为基准 Run A 预测，铜橙框为微调 Run B 预测。对比“原图”与“替换背景图”即可直观抓出依赖背景捷径的伪高分模型。",
    sae_layer_title: "当前轮次逐层表征分叉（ΔCKA）",
    sae_channel_title: "颈部在线 SAE 特征结晶度与失活率",
    interventions_desc: "记录每一次训练中途热改参数、AI 处方采纳与快照回滚。点击任意快照可立即悔棋回到干预前的权重与优化器动量状态。",
    ledger_caption: "已记录的孪生对比实验与超参敏感度结论（点击任意行载入）",
    col_exp: "实验名称",
    col_param: "改动设置",
    col_map: "ΔmAP",
    col_faith: "Δ忠实度",
    col_llc: "ΔLLC",
    col_layer: "最大分化层",
    col_verdict: "因果判定",
    modal_title: "接入真实 YOLO / PyTorch 训练与 AI Agent 自动插件",
    btn_close: "关闭",
    modal_lead: "保持 NeuroDiff 控制面运行在 http://127.0.0.1:8765。训练中途你在本页面或 Chrome 侧边栏改动的参数，会在下一轮 Epoch 间隙毫秒级热注入到正在运行的 GPU 训练器：",
  },
  en: {
    subtitle: "Universal AI / YOLO Micro-Setting Sensitivity, Live Steering & Causal Faithfulness Lab",
    active_experiment: "Experiment",
    mode_overlay: "Overlay A vs B",
    mode_delta: "Pure Delta Δ(B−A)",
    btn_integrate: "YOLO / Agent Hook",
    live_heading: "Live Mid-Training Steering",
    live_scenario: "Live Scenario",
    live_mode: "Control Mode",
    live_speed: "Epoch Pace (ms)",
    btn_start_live: "Start Live Steerable Run",
    btn_pause: "Pause",
    btn_resume: "Resume",
    btn_rollback: "Rollback",
    btn_stop: "Stop",
    hotpatch_title: "Hot-Swap Settings Mid-Training (Zero Restart)",
    btn_hotpatch: "⚡ Apply Live Patch Now",
    preset_heading: "Curated Hyperparameter Traps (Batch)",
    custom_heading: "Single-Setting Twin Perturbation (Coupled Seed)",
    label_param: "Perturbed Param",
    label_val_a: "Baseline A",
    label_val_b: "Perturbed B",
    label_shortcut: "BG Shortcut Bias",
    label_epochs: "Epochs",
    btn_run_twin: "Run Fast Offline Twin Diff",
    config_diff_heading: "Full Hyperparameter Diff",
    advisor_heading: "Prescriptive Best-Change Advisor",
    advisor_sub: "Ranked from the 5 live causal curves · 1-click mid-training hot-patch",
    legend_delta: "Δ(B − A)",
    legend_pin: "⚡ Intervention Pin",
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
    hint_cka: "Pinpoints exact epoch & layer where small tweaks and live interventions propagate",
    tab_canary: "Canary Counterfactual Visual Lab",
    tab_sae: "SAE Crystallization & Layer Drift",
    tab_interventions: "Interventions & Rollback Log",
    tab_ledger: "Sensitivity Experiment Ledger",
    canary_desc: "Green = Ground Truth, Cobalt = Run A prediction, Copper = Run B prediction. Compare Original vs. Swapped Background to spot Clever-Hans shortcut models.",
    sae_layer_title: "Layer Divergence at Selected Epoch (ΔCKA)",
    sae_channel_title: "Neck Online SAE Crystallization & Dead Channels",
    interventions_desc: "Tracks every live hyperparameter hot-patch, AI prescription adoption, and rollback snapshot.",
    ledger_caption: "Recorded Twin-Run sensitivity experiments (click any row to inspect)",
    col_exp: "Experiment",
    col_param: "Setting Diff",
    col_map: "ΔmAP",
    col_faith: "ΔFaith",
    col_llc: "ΔLLC",
    col_layer: "Peak Layer",
    col_verdict: "Causal Verdict",
    modal_title: "Live YOLO / PyTorch Hooks & AI-Agent Plugin",
    btn_close: "Close",
    modal_lead: "Keep NeuroDiff running at http://127.0.0.1:8765. Live edits from this bench, Chrome Side Panel, or MCP agents hot-patch your running trainer on the next epoch boundary:",
  },
};

const PARAM_DEFAULTS = {
  mosaic: [0.85, 0.0],
  cls_gain: [0.8, 4.2],
  weight_decay: [0.0, 0.35],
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
  mode: "overlay",
  presets: [],
  runsList: [],
  activeRun: null,
  selectedEpoch: 24,
  liveRunId: null,
  livePaused: false,
  liveStatus: "idle",
  followLatestEpoch: true,
};

const $ = (sel) => document.querySelector(sel);

function applyI18n() {
  const dict = I18N[state.lang];
  document.documentElement.lang = state.lang === "zh" ? "zh-CN" : "en";
  for (const el of document.querySelectorAll("[data-i18n]")) {
    const key = el.getAttribute("data-i18n");
    if (dict[key]) el.textContent = dict[key];
  }
  updateLiveControlsUi();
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
  const [presetData, runsData, liveData] = await Promise.all([
    fetchJson("/api/presets"),
    fetchJson("/api/runs"),
    fetchJson("/api/live/status"),
  ]);
  state.presets = presetData.presets || [];
  state.runsList = runsData.runs || [];

  const activeLive = (liveData.sessions || []).find((s) => s.status === "running" || s.status === "paused");
  if (activeLive) {
    state.liveRunId = activeLive.run_id;
    state.livePaused = Boolean(activeLive.paused);
    state.liveStatus = activeLive.status;
  }

  renderPresets();
  renderRunSelector();
  renderLedger();
  updateLiveControlsUi();

  if (state.liveRunId) {
    await loadRunById(state.liveRunId, true);
  } else if (state.runsList.length > 0) {
    await loadRunById(state.runsList[0].id, false);
  }
}

async function loadRunById(runId, pinLatest = false) {
  const payload = await fetchJson(`/api/runs/${encodeURIComponent(runId)}`);
  state.activeRun = payload;
  const maxEp = Math.max(payload.baseline?.history?.length || 0, payload.perturbed?.history?.length || 0, 1);
  if (pinLatest || state.followLatestEpoch || state.selectedEpoch > maxEp) {
    state.selectedEpoch = maxEp;
  }
  const slider = $("#epoch-slider");
  slider.max = String(maxEp);
  slider.value = String(state.selectedEpoch);
  if ($("#run-select").querySelector(`option[value="${CSS.escape(runId)}"]`)) {
    $("#run-select").value = runId;
  }

  syncHotpatchInputs(payload.perturbed?.config || payload.baseline?.config || {});
  renderActiveRun();
  updateLiveControlsUi();
}

function syncHotpatchInputs(cfg) {
  if (cfg.mosaic !== undefined) $("#hp-mosaic").value = cfg.mosaic;
  if (cfg.lr0 !== undefined) $("#hp-lr0").value = cfg.lr0;
  if (cfg.weight_decay !== undefined) $("#hp-wd").value = cfg.weight_decay;
  if (cfg.cls_gain !== undefined) $("#hp-cls").value = cfg.cls_gain;
  if (cfg.box_gain !== undefined) $("#hp-box").value = cfg.box_gain;
}

function updateLiveControlsUi() {
  const isLiveActive = Boolean(
    state.liveRunId &&
      (state.liveStatus === "running" || state.liveStatus === "paused")
  );
  const pill = $("#live-pill");
  if (isLiveActive) {
    pill.className = `live-pill ${state.livePaused ? "paused" : "running"}`;
    pill.textContent = state.livePaused ? "PAUSED" : "LIVE";
  } else {
    pill.className = "live-pill idle";
    pill.textContent = "IDLE";
  }

  $("#btn-pause-resume").disabled = !isLiveActive;
  $("#btn-pause-resume").textContent = state.livePaused
    ? I18N[state.lang].btn_resume
    : I18N[state.lang].btn_pause;
  $("#btn-stop-live").disabled = !isLiveActive;
  $("#btn-hotpatch").disabled = !isLiveActive;
  const hasSnaps = Boolean(state.activeRun?.snapshots?.length);
  $("#btn-rollback").disabled = !(isLiveActive && hasSnaps);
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

async function startLiveSession() {
  const presetId = $("#live-preset-select").value;
  const mode = $("#live-mode-select").value;
  const delayMs = Number($("#live-delay").value || 450);
  const fb = $("#live-feedback");
  fb.textContent = state.lang === "zh" ? "正在启动实时可控训练..." : "Launching live steerable run...";
  try {
    const res = await fetchJson("/api/live/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ preset_id: presetId, mode, epoch_delay_ms: delayMs }),
    });
    state.liveRunId = res.run_id;
    state.livePaused = false;
    state.liveStatus = "running";
    state.followLatestEpoch = true;
    fb.textContent = state.lang === "zh"
      ? `已启动 ${res.run_id}（${mode} 模式）`
      : `Started ${res.run_id} (${mode})`;
    updateLiveControlsUi();
  } catch (err) {
    fb.textContent = `Error: ${err.message}`;
  }
}

async function sendControl(runId, op, payload = {}, reason = "") {
  const fb = $("#live-feedback");
  try {
    const res = await fetchJson(`/api/control/${encodeURIComponent(runId)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ op, payload, actor: "user", reason }),
    });
    state.livePaused = Boolean(res.paused);
    if (op === "stop") state.liveStatus = "stopped";
    fb.textContent = state.lang === "zh"
      ? `⚡ 指令已下发 [${op}]，将在下一轮边界生效`
      : `⚡ Command [${op}] dispatched for next epoch`;
    updateLiveControlsUi();
    return res;
  } catch (err) {
    fb.textContent = `Control error: ${err.message}`;
    return null;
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
    syncHotpatchInputs(payload.perturbed.config || {});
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
  const maxEp = Math.max(bHist.length, pHist.length, 1);
  const idx = Math.min(Math.max(state.selectedEpoch - 1, 0), maxEp - 1);

  $("#epoch-readout").textContent = `Epoch ${idx + 1} / ${maxEp}`;
  $("#live-epoch-tag").textContent = run.total_epochs ? `E${maxEp}/${run.total_epochs}` : `E${maxEp}`;
  $("#legend-a").textContent = `${run.baseline.label} (${run.changed_param}=${run.baseline_value})`;
  $("#legend-b").textContent = `${run.perturbed.label}`;

  renderVerdict(run);
  renderAdvisor(run);
  renderConfigDiff(run);
  renderOscilloscope(bHist, pHist, dHist, idx, run.interventions || []);
  renderCanaryGallery(run);
  renderLayerAndSae(bHist[idx], pHist[idx], dHist[idx]);
  renderInterventions(run);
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

function renderAdvisor(run) {
  const wrap = $("#advisor-cards");
  wrap.innerHTML = "";
  const recs = run.recommendations || [];
  if (!recs.length) {
    wrap.innerHTML = `<p class="panel-desc">${state.lang === "zh" ? "等待足够轮次后生成处方建议..." : "Waiting for telemetry to compute prescriptions..."}</p>`;
    return;
  }

  const isLive = Boolean(state.liveRunId && state.liveRunId === run.id && (state.liveStatus === "running" || state.liveStatus === "paused"));
  recs.slice(0, 3).forEach((rec, i) => {
    const card = document.createElement("article");
    card.className = `rec-card ${i === 0 ? "top-rec" : ""}`;
    const title = state.lang === "zh" ? rec.title_zh : rec.title_en;
    const rationale = state.lang === "zh" ? rec.rationale_zh : rec.rationale_en;
    const gain = state.lang === "zh" ? rec.expected_gain_zh : rec.expected_gain_en;
    const chips = Object.entries(rec.patch || {})
      .map(([k, v]) => `<span class="patch-chip">${k} → ${v}</span>`)
      .join("");
    const btnText = isLive
      ? (state.lang === "zh" ? "⚡ 立即热应用到当前训练" : "⚡ Hot-Apply to Live Run")
      : (state.lang === "zh" ? "以此建议启动实时验证" : "Launch Live Run with Fix");

    card.innerHTML = `
      <div>
        <div class="rec-top">
          <span class="rec-cause">${rec.cause_code}</span>
          <span class="rec-conf">Conf ${Math.round((rec.confidence || 0.7) * 100)}%</span>
        </div>
        <h3 class="rec-title" style="margin-top:6px">${title}</h3>
        <p class="rec-rationale" style="margin-top:4px">${rationale}</p>
        <p class="rec-rationale" style="margin-top:4px;color:#0f766e">${gain}</p>
      </div>
      <div>
        <div class="rec-patch-row" style="margin-bottom:8px">${chips}</div>
        <button type="button" class="rec-apply-btn">${btnText}</button>
      </div>
    `;

    card.querySelector(".rec-apply-btn").addEventListener("click", async () => {
      if (isLive) {
        await sendControl(run.id, "apply_recommendation", { rec_id: rec.id }, title);
        syncHotpatchInputs({ ...(run.perturbed?.config || {}), ...(rec.patch || {}) });
      } else {
        // Start a new live comparison: Baseline = current problematic Run B, Perturbed = Run B + AI Patch
        const baseCfg = { ...(run.perturbed?.config || run.baseline?.config || {}) };
        const fixedCfg = { ...baseCfg, ...(rec.patch || {}) };
        const key = Object.keys(rec.patch || {})[0] || "mosaic";
        const fb = $("#live-feedback");
        fb.textContent = state.lang === "zh" ? "正在用 AI 建议启动实时验证对比..." : "Starting live verification run...";
        const res = await fetchJson("/api/live/start", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            name: `AI Fix · ${title}`,
            changed_param: key,
            baseline: baseCfg,
            perturbed: fixedCfg,
            mode: $("#live-mode-select").value,
            epoch_delay_ms: Number($("#live-delay").value || 420),
          }),
        });
        state.liveRunId = res.run_id;
        state.liveStatus = "running";
        state.livePaused = false;
        state.followLatestEpoch = true;
        updateLiveControlsUi();
      }
    });
    wrap.appendChild(card);
  });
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

function renderOscilloscope(bHist, pHist, dHist, selectedIdx, interventions) {
  const specs = [
    { svgId: "#chart-map50", readoutId: "#readout-map50", key: "map50", deltaKey: "delta_map50", zeroLine: false, fixedRange: [0, 1] },
    { svgId: "#chart-faithfulness", readoutId: "#readout-faithfulness", key: "faithfulness", deltaKey: "delta_faithfulness", zeroLine: false, fixedRange: [0, 1] },
    { svgId: "#chart-llc", readoutId: "#readout-llc", key: "llc", deltaKey: "delta_llc", zeroLine: false, fixedRange: null },
    { svgId: "#chart-grad_cos_box_cls", readoutId: "#readout-grad_cos_box_cls", key: "grad_cos_box_cls", deltaKey: "delta_grad_cos", zeroLine: true, fixedRange: [-1, 1] },
  ];

  for (const sp of specs) {
    drawDualChart(sp, bHist, pHist, dHist, selectedIdx, interventions);
  }
  drawLayerCkaChart(dHist, selectedIdx, interventions);
}

function buildInterventionPinsSvg(interventions, xOf, padTop, plotH, n) {
  if (!interventions || !interventions.length) return [];
  const out = [];
  for (const ev of interventions) {
    const epIdx = Math.min(Math.max((Number(ev.epoch) || 1) - 1, 0), Math.max(n - 1, 0));
    const px = xOf(epIdx);
    const col = ev.type?.includes("rollback") ? "#b91c1c" : "#d97706";
    out.push(`<line x1="${px.toFixed(1)}" y1="${padTop}" x2="${px.toFixed(1)}" y2="${padTop + plotH}" stroke="${col}" stroke-width="1.5" stroke-dasharray="3 2"/>`);
    out.push(`<text x="${(px + 2).toFixed(1)}" y="${padTop + 10}" font-size="9.5" font-weight="700" font-family="IBM Plex Mono, monospace" fill="${col}">⚡E${ev.epoch}</text>`);
  }
  return out;
}

function drawDualChart(spec, bHist, pHist, dHist, selectedIdx, interventions) {
  const svg = $(spec.svgId);
  const W = 420, H = 165;
  const pad = { top: 14, right: 16, bottom: 24, left: 42 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const n = Math.max(bHist.length, pHist.length, 1);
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
  for (let t = 0; t <= 4; t++) {
    const frac = t / 4;
    const val = yMin + (yMax - yMin) * frac;
    const y = yOf(val);
    parts.push(`<line x1="${pad.left}" y1="${y.toFixed(1)}" x2="${W - pad.right}" y2="${y.toFixed(1)}" stroke="#e4ebf3" stroke-width="1"/>`);
    parts.push(`<text x="${pad.left - 6}" y="${(y + 3).toFixed(1)}" text-anchor="end" font-size="10" font-family="IBM Plex Mono, monospace" fill="#5c6b7c">${val.toFixed(2)}</text>`);
  }

  if ((spec.zeroLine || state.mode === "delta") && yMin < 0 && yMax > 0) {
    const y0 = yOf(0);
    if (spec.zeroLine && state.mode === "overlay") {
      parts.push(`<rect x="${pad.left}" y="${y0.toFixed(1)}" width="${plotW}" height="${(pad.top + plotH - y0).toFixed(1)}" fill="rgba(185,28,28,0.06)"/>`);
    }
    parts.push(`<line x1="${pad.left}" y1="${y0.toFixed(1)}" x2="${W - pad.right}" y2="${y0.toFixed(1)}" stroke="#94a3b8" stroke-dasharray="4 3" stroke-width="1.2"/>`);
  }

  // Intervention pins
  parts.push(...buildInterventionPinsSvg(interventions, xOf, pad.top, plotH, n));

  if (state.mode === "delta" && valsD.length) {
    const y0 = yOf(0);
    const areaPts = valsD.map((v, i) => `${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");
    parts.push(`<polygon points="${xOf(0).toFixed(1)},${y0.toFixed(1)} ${areaPts} ${xOf(valsD.length - 1).toFixed(1)},${y0.toFixed(1)}" fill="rgba(91,33,182,0.14)"/>`);
    parts.push(`<path d="${pathOf(valsD)}" fill="none" stroke="#5b21b6" stroke-width="2.2"/>`);
  } else {
    if (valsA.length) parts.push(`<path d="${pathOf(valsA)}" fill="none" stroke="#1b5e9e" stroke-width="2.1"/>`);
    if (valsB.length) parts.push(`<path d="${pathOf(valsB)}" fill="none" stroke="#c2410c" stroke-width="2.1"/>`);
  }

  const cx = xOf(selectedIdx);
  parts.push(`<line x1="${cx.toFixed(1)}" y1="${pad.top}" x2="${cx.toFixed(1)}" y2="${pad.top + plotH}" stroke="#131b24" stroke-dasharray="2 2" stroke-width="1"/>`);

  if (state.mode === "delta") {
    const dv = valsD[selectedIdx] ?? 0;
    parts.push(`<circle cx="${cx.toFixed(1)}" cy="${yOf(dv).toFixed(1)}" r="4" fill="#5b21b6" stroke="#fff" stroke-width="1.5"/>`);
    $(spec.readoutId).textContent = `Δ=${fmtSigned(dv, 3)}`;
  } else {
    const av = valsA[selectedIdx] ?? 0;
    const bv = valsB[selectedIdx] ?? 0;
    if (valsA.length) parts.push(`<circle cx="${cx.toFixed(1)}" cy="${yOf(av).toFixed(1)}" r="3.8" fill="#1b5e9e" stroke="#fff" stroke-width="1.5"/>`);
    if (valsB.length) parts.push(`<circle cx="${cx.toFixed(1)}" cy="${yOf(bv).toFixed(1)}" r="3.8" fill="#c2410c" stroke="#fff" stroke-width="1.5"/>`);
    $(spec.readoutId).textContent = `A:${av.toFixed(3)} | B:${bv.toFixed(3)} (${fmtSigned(bv - av, 3)})`;
  }

  parts.push(`<text x="${pad.left}" y="${H - 6}" font-size="10" font-family="IBM Plex Mono, monospace" fill="#5c6b7c">E1</text>`);
  parts.push(`<text x="${W - pad.right}" y="${H - 6}" text-anchor="end" font-size="10" font-family="IBM Plex Mono, monospace" fill="#5c6b7c">E${n}</text>`);

  svg.innerHTML = parts.join("");
  bindSvgScrub(svg, pad.left, plotW, n);
}

function drawLayerCkaChart(dHist, selectedIdx, interventions) {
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

  parts.push(...buildInterventionPinsSvg(interventions, xOf, pad.top, plotH, n));

  let peakNow = { name: "-", val: 0 };
  layers.forEach((lname, li) => {
    const arr = dHist.map((r) => Number(r.layer_delta_cka?.[lname] ?? 0));
    const path = arr.map((v, i) => `${i === 0 ? "M" : "L"}${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");
    const col = LAYER_COLORS[lname];
    if (arr.length) parts.push(`<path d="${path}" fill="none" stroke="${col}" stroke-width="2.1"/>`);

    const cur = arr[selectedIdx] ?? 0;
    if (cur >= peakNow.val) peakNow = { name: lname, val: cur };
    if (arr.length) parts.push(`<circle cx="${xOf(selectedIdx).toFixed(1)}" cy="${yOf(cur).toFixed(1)}" r="3.8" fill="${col}" stroke="#fff" stroke-width="1.3"/>`);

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
    state.followLatestEpoch = ep >= n;
    $("#epoch-slider").value = String(ep);
    renderActiveRun();
  }
}

function renderInterventions(run) {
  const list = $("#interventions-list");
  list.innerHTML = "";
  const items = run.interventions || [];
  if (!items.length) {
    list.innerHTML = `<p class="panel-desc">${state.lang === "zh" ? "本次训练尚未触发中途热改参数或回滚。启动左侧实时训练后可随时体验中途热调参。" : "No mid-training interventions recorded yet. Start a live session on the left bench to steer training in-flight."}</p>`;
    return;
  }

  const isLive = Boolean(state.liveRunId === run.id && (state.liveStatus === "running" || state.liveStatus === "paused"));
  for (const ev of items) {
    const row = document.createElement("div");
    row.className = "intervention-row";
    const changeStr = Object.entries(ev.changes || {})
      .map(([k, v]) => (typeof v === "object" && v !== null ? `${k}: ${v.from} → ${v.to}` : `${k}=${v}`))
      .join(", ");
    row.innerHTML = `
      <div>
        <strong class="mono">⚡ Epoch ${ev.epoch} · [${ev.actor}] · ${ev.type}</strong>
        <div style="color:#4b5a6b;margin-top:2px">${ev.reason || ""} ${changeStr ? `<span class="mono" style="color:#c2410c">(${changeStr})</span>` : ""}</div>
      </div>
      ${ev.snapshot_id && isLive ? `<button type="button" class="ghost-btn rollback-one" data-snap="${ev.snapshot_id}">${state.lang === "zh" ? "回滚至此快照" : "Rollback"} (${ev.snapshot_id})</button>` : `<span class="mono" style="color:#64748b">${ev.snapshot_id || ""}</span>`}
    `;
    const btn = row.querySelector(".rollback-one");
    if (btn) {
      btn.addEventListener("click", () => sendControl(run.id, "rollback", { snapshot_id: ev.snapshot_id }, `Manual rollback to ${ev.snapshot_id}`));
    }
    list.appendChild(row);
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
    tr.addEventListener("click", () => loadRunById(r.id, false));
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
    state.followLatestEpoch = e.target.value === state.liveRunId;
    loadRunById(e.target.value, false);
  });

  $("#epoch-slider").addEventListener("input", (e) => {
    const val = Number(e.target.value);
    state.selectedEpoch = val;
    state.followLatestEpoch = val >= Number($("#epoch-slider").max);
    renderActiveRun();
  });

  $("#param-select").addEventListener("change", (e) => {
    const pair = PARAM_DEFAULTS[e.target.value] || [0.01, 0.02];
    $("#val-baseline").value = pair[0];
    $("#val-perturbed").value = pair[1];
  });

  // Live steering events
  $("#start-live-btn").addEventListener("click", startLiveSession);

  $("#live-mode-select").addEventListener("change", async (e) => {
    if (state.liveRunId && (state.liveStatus === "running" || state.liveStatus === "paused")) {
      await sendControl(state.liveRunId, "set_mode", { mode: e.target.value }, "Switched control mode");
    }
  });

  $("#btn-pause-resume").addEventListener("click", async () => {
    if (!state.liveRunId) return;
    await sendControl(state.liveRunId, state.livePaused ? "resume" : "pause");
  });

  $("#btn-rollback").addEventListener("click", async () => {
    if (!state.liveRunId) return;
    await sendControl(state.liveRunId, "rollback", {}, "User triggered snapshot rollback");
  });

  $("#btn-stop-live").addEventListener("click", async () => {
    if (!state.liveRunId) return;
    await sendControl(state.liveRunId, "stop", {}, "User stopped live run");
  });

  $("#hotpatch-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.liveRunId) return;
    const changes = {
      mosaic: Number($("#hp-mosaic").value),
      lr0: Number($("#hp-lr0").value),
      weight_decay: Number($("#hp-wd").value),
      cls_gain: Number($("#hp-cls").value),
      box_gain: Number($("#hp-box").value),
    };
    await sendControl(state.liveRunId, "patch_hyperparams", changes, "User manual hot-patch");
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
    runTwinFromConfigs(bCfg, pCfg, `${key}: ${va} → ${vb}`, key);
  });

  // Live SSE streaming
  try {
    const es = new EventSource("/api/events");
    es.addEventListener("live_epoch", async (ev) => {
      const msg = JSON.parse(ev.data);
      state.liveRunId = msg.run_id;
      state.liveStatus = msg.status || "running";
      $("#live-feedback").textContent = `E${msg.epoch}/${msg.total_epochs} · Faith=${msg.perturbed.faithfulness.toFixed(3)} · mAP=${msg.perturbed.map50.toFixed(3)} · ⚡${msg.interventions_count}`;
      if (!state.runsList.some((r) => r.id === msg.run_id)) {
        const runsData = await fetchJson("/api/runs");
        state.runsList = runsData.runs || [];
        renderRunSelector();
        renderLedger();
      }
      await loadRunById(msg.run_id, state.followLatestEpoch);
    });

    es.addEventListener("live_intervention", async (ev) => {
      const msg = JSON.parse(ev.data);
      $("#live-feedback").textContent = `⚡ E${msg.intervention.epoch} [${msg.intervention.actor}]: ${msg.intervention.reason}`;
      if (state.activeRun?.id === msg.run_id) {
        await loadRunById(msg.run_id, state.followLatestEpoch);
      }
    });

    es.addEventListener("run_complete", async (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.id === state.liveRunId) {
        state.liveStatus = msg.status || "completed";
        state.livePaused = false;
      }
      const runsData = await fetchJson("/api/runs");
      state.runsList = runsData.runs || [];
      renderRunSelector();
      renderLedger();
      updateLiveControlsUi();
      if (state.activeRun?.id === msg.id) {
        await loadRunById(msg.id, false);
      }
    });

    es.addEventListener("ingest_update", async (ev) => {
      const msg = JSON.parse(ev.data);
      state.liveRunId = msg.id;
      state.liveStatus = "running";
      const runsData = await fetchJson("/api/runs");
      state.runsList = runsData.runs || [];
      renderRunSelector();
      renderLedger();
      await loadRunById(msg.id, true);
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
