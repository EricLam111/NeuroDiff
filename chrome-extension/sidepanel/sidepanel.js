let serverUrl = "http://127.0.0.1:8765";
let activeLiveId = null;
let activeLivePaused = false;
let activeLiveMode = "advisor";
let currentTopRec = null;
let sseSource = null;

const $ = (sel) => document.querySelector(sel);

function fmtSigned(v, d = 3) {
  const n = Number(v || 0);
  return `${n >= 0 ? "+" : ""}${n.toFixed(d)}`;
}

async function getSettings() {
  const res = await chrome.runtime.sendMessage({ type: "GET_SETTINGS" });
  if (res?.ok && res.data?.serverUrl) {
    serverUrl = res.data.serverUrl;
    $("#server-url").value = serverUrl;
  }
}

async function fetchJson(path, opts) {
  const res = await fetch(`${serverUrl}${path}`, opts);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

function updateLiveControlButtons(session) {
  const badge = $("#sp-live-badge");
  const isLive = Boolean(session && (session.status === "running" || session.status === "paused"));
  activeLiveId = isLive ? session.run_id : null;
  activeLivePaused = Boolean(session?.paused);
  activeLiveMode = session?.mode || "advisor";

  if (isLive) {
    badge.className = `sp-badge ${activeLivePaused ? "paused" : "running"}`;
    badge.textContent = activeLivePaused ? `PAUSED E${session.epoch}` : `LIVE E${session.epoch}/${session.total_epochs || "?"}`;
    $("#sp-live-summary").textContent = `${session.name || session.run_id} · 已干预 ${session.interventions_count || 0} 次`;
    const cfg = session.current_config || {};
    if (cfg.mosaic !== undefined) $("#sp-hp-mosaic").value = cfg.mosaic;
    if (cfg.lr0 !== undefined) $("#sp-hp-lr0").value = cfg.lr0;
    if (cfg.cls_gain !== undefined) $("#sp-hp-cls").value = cfg.cls_gain;
    if (cfg.weight_decay !== undefined) $("#sp-hp-wd").value = cfg.weight_decay;
  } else {
    badge.className = "sp-badge idle";
    badge.textContent = "IDLE";
    $("#sp-live-summary").textContent = "当前无运行中训练；点击下方预设或在终端运行带回调的 YOLO 脚本即可实时接管。";
  }

  $("#sp-pause-btn").disabled = !isLive;
  $("#sp-pause-btn").textContent = activeLivePaused ? "继续" : "暂停";
  $("#sp-rollback-btn").disabled = !(isLive && (session?.snapshots?.length || 0) > 0);
  $("#sp-mode-btn").disabled = !isLive;
  $("#sp-mode-btn").textContent = activeLiveMode === "autopilot" ? "模式: 自动驾驶" : "模式: 顾问";
  $("#sp-hotpatch-btn").disabled = !isLive;
}

function renderTopRecommendation(rec, isLive) {
  currentTopRec = rec || null;
  const box = $("#sp-rec-box");
  if (!rec) {
    box.hidden = true;
    return;
  }
  box.hidden = false;
  $("#sp-rec-cause").textContent = rec.cause_code || "ADVICE";
  $("#sp-rec-conf").textContent = `Conf ${Math.round((rec.confidence || 0.75) * 100)}%`;
  $("#sp-rec-title").textContent = rec.title_zh || rec.title_en || "";
  $("#sp-rec-rationale").textContent = rec.rationale_zh || rec.rationale_en || "";
  $("#sp-rec-chips").innerHTML = Object.entries(rec.patch || {})
    .map(([k, v]) => `<span class="sp-chip">${k} → ${v}</span>`)
    .join("");
  const applyBtn = $("#sp-apply-rec-btn");
  applyBtn.disabled = !isLive;
  applyBtn.textContent = isLive ? "⚡ 一键采纳最佳改动到当前训练" : "（启动实时训练后可一键热应用）";
}

async function sendControl(op, payload = {}, reason = "") {
  if (!activeLiveId) return;
  const msgEl = $("#sp-action-msg");
  try {
    const res = await fetchJson(`/api/control/${encodeURIComponent(activeLiveId)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ op, payload, actor: "chrome_extension_user", reason }),
    });
    msgEl.textContent = `⚡ 已发送 [${op}] 到 ${activeLiveId}`;
    await refreshServerData();
    return res;
  } catch (err) {
    msgEl.textContent = `控制失败: ${err.message}`;
    return null;
  }
}

async function refreshServerData() {
  const statusEl = $("#conn-status");
  try {
    const [health, runsData, liveData] = await Promise.all([
      fetchJson("/api/health"),
      fetchJson("/api/runs"),
      fetchJson("/api/live/status"),
    ]);

    statusEl.textContent = `已连接 (${health.runs_count} 实验 · ${health.active_live_count || 0} 运行中)`;
    statusEl.style.color = "#0f766e";

    const liveSession = (liveData.sessions || []).find((s) => s.status === "running" || s.status === "paused");
    updateLiveControlButtons(liveSession);

    const sel = $("#sp-run-select");
    const prev = sel.value;
    sel.innerHTML = "";
    for (const r of runsData.runs || []) {
      const opt = document.createElement("option");
      opt.value = r.id;
      opt.textContent = `${r.changed_param}: ${r.baseline_value}→${r.perturbed_value} (${r.verdict})`;
      sel.appendChild(opt);
    }

    const targetId =
      liveSession?.run_id ||
      (prev && runsData.runs.some((r) => r.id === prev) ? prev : runsData.runs?.[0]?.id);
    if (targetId) {
      sel.value = targetId;
      await loadRunDetails(targetId, Boolean(liveSession && liveSession.run_id === targetId));
    }
  } catch (err) {
    statusEl.textContent = `未连接本地控制面 (${err.message})`;
    statusEl.style.color = "#b91c1c";
    $("#sp-verdict").textContent = "请先运行 `python -m neurodiff.server` 启动本地观测服务。";
    updateLiveControlButtons(null);
  }
}

async function loadRunDetails(runId, isLiveRun = false) {
  try {
    const run = await fetchJson(`/api/runs/${encodeURIComponent(runId)}`);
    const diag = run.diagnosis || {};
    const d = diag.deltas || {};

    const verdictEl = $("#sp-verdict");
    verdictEl.className = `sp-verdict ${diag.verdict || ""}`;
    verdictEl.innerHTML = `<strong>${diag.verdict_label_zh || run.name}</strong><br>${diag.summary_zh || ""}`;

    $("#sp-kpis").innerHTML = `
      <div class="sp-kpi"><div class="sp-kpi-k">ΔmAP@50</div><div class="sp-kpi-v">${fmtSigned(d.map50, 3)}</div></div>
      <div class="sp-kpi"><div class="sp-kpi-k">Δ因果忠实度</div><div class="sp-kpi-v">${fmtSigned(d.faithfulness, 3)}</div></div>
      <div class="sp-kpi"><div class="sp-kpi-k">ΔLLC 复杂度</div><div class="sp-kpi-v">${fmtSigned(d.llc, 2)}</div></div>
      <div class="sp-kpi"><div class="sp-kpi-k">最大分化层</div><div class="sp-kpi-v">${diag.peak_cka_layer || "-"}</div></div>
    `;

    const alertsEl = $("#sp-alerts");
    alertsEl.innerHTML = "";
    for (const a of diag.alerts || []) {
      const div = document.createElement("div");
      div.className = `sp-alert ${a.severity}`;
      div.innerHTML = `<strong>${a.title_zh}</strong>: ${a.detail_zh}`;
      alertsEl.appendChild(div);
    }

    const topRec = (run.recommendations || [])[0] || null;
    renderTopRecommendation(topRec, isLiveRun || (activeLiveId && activeLiveId === runId));
  } catch (err) {
    $("#sp-verdict").textContent = `加载失败: ${err.message}`;
  }
}

function connectSse() {
  if (sseSource) {
    sseSource.close();
    sseSource = null;
  }
  try {
    sseSource = new EventSource(`${serverUrl}/api/events`);
    const onLiveUpdate = () => {
      refreshServerData();
    };
    sseSource.addEventListener("live_epoch", onLiveUpdate);
    sseSource.addEventListener("live_intervention", onLiveUpdate);
    sseSource.addEventListener("ingest_update", onLiveUpdate);
    sseSource.addEventListener("run_complete", onLiveUpdate);
  } catch {
    // Fallback to manual refresh if server offline
  }
}

async function scanActiveTab() {
  const box = $("#tab-scan-result");
  box.textContent = "正在扫描当前标签页中的训练超参与指标...";
  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (!tab?.id || !tab.url) {
      box.textContent = "无法读取当前标签页（请确认已打开支持的 ML 面板或本地页面）。";
      return;
    }

    const [{ result }] = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      files: ["content/inspector.js"],
    });

    if (!result) {
      box.textContent = "当前页面未返回扫描结果。";
      return;
    }

    const keys = Object.keys(result.detected || {});
    if (keys.length === 0) {
      box.textContent = `页面：${result.title}\n未检测到显式 YOLO/PyTorch 超参键值对（如 lr0/mosaic/weight_decay）。`;
      return;
    }

    const lines = [
      `页面：${result.title}`,
      `已高亮敏感参数节点：${result.highlightedCount} 处`,
      "--- 检测到的参数与指标 ---",
      ...keys.map((k) => `${k}: ${result.detected[k].join(", ")}`),
    ];

    if (result.detected.mosaic?.some((v) => Number(v) === 0)) {
      lines.push("\n[预警] 检测到 mosaic=0：若存在背景相关性，极易触发 Clever-Hans 捷径陷阱！");
    }
    if (result.detected.weight_decay?.some((v) => Number(v) === 0)) {
      lines.push("[提示] 检测到 weight_decay=0：模型可能停留在高 LLC 死记硬背盆地。");
    }
    box.textContent = lines.join("\n");
  } catch (err) {
    box.textContent = `扫描受限：${err.message}\n（注：仅对 host_permissions 授权的 localhost 及主流 ML 平台生效）`;
  }
}

async function startLivePreset(presetId) {
  const msgEl = $("#sp-action-msg");
  msgEl.textContent = `正在启动实时可控训练 (${presetId})...`;
  try {
    const res = await fetchJson("/api/live/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ preset_id: presetId, mode: "advisor", epoch_delay_ms: 480 }),
    });
    msgEl.textContent = `⚡ 已启动 ${res.run_id}，可随时中途热调参`;
    await refreshServerData();
  } catch (err) {
    msgEl.textContent = `启动失败: ${err.message}`;
  }
}

document.addEventListener("DOMContentLoaded", async () => {
  await getSettings();
  await refreshServerData();
  connectSse();

  $("#refresh-btn").addEventListener("click", refreshServerData);
  $("#save-url-btn").addEventListener("click", async () => {
    const val = $("#server-url").value.trim().replace(/\/+$/, "");
    if (!val) return;
    await chrome.runtime.sendMessage({ type: "SAVE_SETTINGS", serverUrl: val, lang: "zh" });
    serverUrl = val;
    await refreshServerData();
    connectSse();
  });

  $("#scan-tab-btn").addEventListener("click", scanActiveTab);
  $("#sp-run-select").addEventListener("change", (e) => loadRunDetails(e.target.value, e.target.value === activeLiveId));

  $("#sp-pause-btn").addEventListener("click", () => sendControl(activeLivePaused ? "resume" : "pause"));
  $("#sp-rollback-btn").addEventListener("click", () => sendControl("rollback", {}, "Side panel rollback"));
  $("#sp-mode-btn").addEventListener("click", () => {
    const nextMode = activeLiveMode === "autopilot" ? "advisor" : "autopilot";
    sendControl("set_mode", { mode: nextMode }, `Switched mode to ${nextMode}`);
  });
  $("#sp-apply-rec-btn").addEventListener("click", () => {
    if (!currentTopRec) return;
    sendControl("apply_recommendation", { rec_id: currentTopRec.id }, currentTopRec.title_zh || "Apply best change");
  });

  $("#sp-hotpatch-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    await sendControl(
      "patch_hyperparams",
      {
        mosaic: Number($("#sp-hp-mosaic").value),
        lr0: Number($("#sp-hp-lr0").value),
        cls_gain: Number($("#sp-hp-cls").value),
        weight_decay: Number($("#sp-hp-wd").value),
      },
      "Side panel manual hot-patch"
    );
  });

  for (const btn of document.querySelectorAll(".sp-quick-btn")) {
    btn.addEventListener("click", () => startLivePreset(btn.dataset.preset));
  }
});
