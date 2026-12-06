let serverUrl = "http://127.0.0.1:8765";
let presetsCache = [];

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

async function refreshServerData() {
  const statusEl = $("#conn-status");
  try {
    const [health, runsData, presetData] = await Promise.all([
      fetchJson("/api/health"),
      fetchJson("/api/runs"),
      fetchJson("/api/presets"),
    ]);
    presetsCache = presetData.presets || [];
    statusEl.textContent = `已连接 (${health.runs_count} 组孪生实验)`;
    statusEl.style.color = "#0f766e";

    const sel = $("#sp-run-select");
    const prev = sel.value;
    sel.innerHTML = "";
    for (const r of runsData.runs || []) {
      const opt = document.createElement("option");
      opt.value = r.id;
      opt.textContent = `${r.changed_param}: ${r.baseline_value}→${r.perturbed_value} (${r.verdict})`;
      sel.appendChild(opt);
    }

    const targetId = prev && runsData.runs.some((r) => r.id === prev) ? prev : runsData.runs?.[0]?.id;
    if (targetId) {
      sel.value = targetId;
      await loadRunDetails(targetId);
    }
  } catch (err) {
    statusEl.textContent = `未连接本地服务 (${err.message})`;
    statusEl.style.color = "#b91c1c";
    $("#sp-verdict").textContent = "请先运行 `python -m neurodiff.server` 启动本地观测服务。";
  }
}

async function loadRunDetails(runId) {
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
  } catch (err) {
    $("#sp-verdict").textContent = `加载失败: ${err.message}`;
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

    // Add quick deterministic sensitivity hint based on detected params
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

async function triggerPreset(presetId) {
  const msgEl = $("#sp-action-msg");
  const preset = presetsCache.find((p) => p.id === presetId);
  if (!preset) {
    msgEl.textContent = "请先连接本地 NeuroDiff 服务。";
    return;
  }
  msgEl.textContent = `正在运行 ${preset.name_zh}...`;
  try {
    const res = await fetchJson("/api/run-twin", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: preset.name_zh,
        changed_param: preset.changed_param,
        baseline: preset.baseline,
        perturbed: preset.perturbed,
      }),
    });
    msgEl.textContent = `完成：${res.id}`;
    await refreshServerData();
    $("#sp-run-select").value = res.id;
    await loadRunDetails(res.id);
  } catch (err) {
    msgEl.textContent = `运行失败: ${err.message}`;
  }
}

document.addEventListener("DOMContentLoaded", async () => {
  await getSettings();
  await refreshServerData();

  $("#refresh-btn").addEventListener("click", refreshServerData);
  $("#save-url-btn").addEventListener("click", async () => {
    const val = $("#server-url").value.trim().replace(/\/+$/, "");
    if (!val) return;
    await chrome.runtime.sendMessage({ type: "SAVE_SETTINGS", serverUrl: val, lang: "zh" });
    serverUrl = val;
    await refreshServerData();
  });
  $("#scan-tab-btn").addEventListener("click", scanActiveTab);
  $("#sp-run-select").addEventListener("change", (e) => loadRunDetails(e.target.value));
  for (const btn of document.querySelectorAll(".sp-quick-btn")) {
    btn.addEventListener("click", () => triggerPreset(btn.dataset.preset));
  }
});
