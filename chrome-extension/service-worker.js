// NeuroDiff MV3 Service Worker (ephemeral-safe: all state in chrome.storage)

chrome.runtime.onInstalled.addListener(async () => {
  try {
    await chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: true });
    const existing = await chrome.storage.local.get(["serverUrl", "lang"]);
    if (!existing.serverUrl) {
      await chrome.storage.local.set({ serverUrl: "http://127.0.0.1:8765", lang: "zh" });
    }
  } catch (err) {
    console.error("NeuroDiff init error:", err);
  }
});

// Ensure behavior stays active after service worker restarts
chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: true }).catch((err) => {
  console.error("Failed to set sidePanel behavior:", err);
});

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  (async () => {
    try {
      if (message?.type === "GET_SETTINGS") {
        const data = await chrome.storage.local.get({
          serverUrl: "http://127.0.0.1:8765",
          lang: "zh",
        });
        sendResponse({ ok: true, data });
        return;
      }

      if (message?.type === "SAVE_SETTINGS") {
        const next = {
          serverUrl: String(message.serverUrl || "http://127.0.0.1:8765").replace(/\/+$/, ""),
          lang: message.lang === "en" ? "en" : "zh",
        };
        await chrome.storage.local.set(next);
        sendResponse({ ok: true, data: next });
        return;
      }

      sendResponse({ ok: false, error: "Unknown message type" });
    } catch (err) {
      sendResponse({ ok: false, error: err?.message || String(err) });
    }
  })();
  return true;
});
