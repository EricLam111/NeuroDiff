// Injected on demand via chrome.scripting.executeScript from the Side Panel.
// Extracts visible hyperparameter settings & training metrics and highlights risky terms
// using requestAnimationFrame batching so the host ML dashboard never stutters.

(() => {
  const PATTERNS = [
    { key: "lr0", regex: /\b(?:lr0|learning_rate|lr)\s*[:=]\s*([0-9]*\.?[0-9]+(?:e-?[0-9]+)?)/gi },
    { key: "weight_decay", regex: /\b(?:weight_decay|wd)\s*[:=]\s*([0-9]*\.?[0-9]+(?:e-?[0-9]+)?)/gi },
    { key: "mosaic", regex: /\b(?:mosaic)\s*[:=]\s*([0-9]*\.?[0-9]+)/gi },
    { key: "cls_gain", regex: /\b(?:cls_gain|cls)\s*[:=]\s*([0-9]*\.?[0-9]+)/gi },
    { key: "box_gain", regex: /\b(?:box_gain|box)\s*[:=]\s*([0-9]*\.?[0-9]+)/gi },
    { key: "mAP50", regex: /\b(?:mAP@?50(?:-95)?|map50)\s*[:=]\s*([0-9]*\.?[0-9]+)/gi },
    { key: "val_loss", regex: /\b(?:val_loss|val\/box_loss|loss)\s*[:=]\s*([0-9]*\.?[0-9]+)/gi },
  ];

  const text = (document.body?.innerText || "").slice(0, 60000);
  const detected = {};
  for (const p of PATTERNS) {
    const matches = [];
    let m;
    while ((m = p.regex.exec(text)) !== null && matches.length < 4) {
      matches.push(m[1]);
    }
    if (matches.length > 0) {
      detected[p.key] = matches;
    }
  }

  // rAF-batched subtle indicator on elements displaying high-sensitivity YOLO keys
  const candidates = Array.from(document.querySelectorAll("code, pre, td, dd, span")).filter((el) => {
    const t = el.textContent || "";
    return t.length < 80 && /\b(mosaic|weight_decay|cls_gain|lr0|mAP50)\b/i.test(t);
  }).slice(0, 40);

  const BATCH = 15;
  (async () => {
    for (let i = 0; i < candidates.length; i += BATCH) {
      await new Promise((resolve) => {
        requestAnimationFrame(() => {
          candidates.slice(i, i + BATCH).forEach((el) => {
            el.style.outline = "1px dashed #1b5e9e";
            el.style.outlineOffset = "1px";
          });
          resolve();
        });
      });
      if (globalThis.scheduler?.yield) {
        await scheduler.yield();
      }
    }
  })();

  return {
    title: document.title,
    url: location.href,
    detected,
    highlightedCount: candidates.length,
  };
})();
