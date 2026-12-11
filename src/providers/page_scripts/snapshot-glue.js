
window.__xb.snapshotAll = function () {
  var P = window.__xb;
  function call(thunk, fallback) { try { return thunk(); } catch (e) { return fallback; } }
  function normErr(e) {
    if (!e) return null;
    if (typeof e === "string") return e.slice(0, 500);
    if (e.textContent) return String(e.textContent).trim().slice(0, 500) || null;
    try { return String(e).slice(0, 500); } catch (_) { return "unknown provider error"; }
  }
  var ra = call(function () { return P.readAssistant ? P.readAssistant() : null; }, null);
  var reply = "", present = false;
  if (typeof ra === "string") { reply = ra; present = !!ra; }
  else if (ra) { reply = ra.reply || ra.text || ""; present = ra.present !== undefined ? !!ra.present : !!reply; }
  return {
    ready: !!call(function () { return P.getEditor ? P.getEditor() : false; }, false),
    reply: reply,
    present: present,
    generating: !!call(function () { return P.isGenerating ? P.isGenerating() : false; }, false),
    assistantCount: call(function () { return P.assistantCount ? P.assistantCount() : 0; }, 0),
    error: normErr(call(function () { return P.scanError ? P.scanError() : null; }, null)),
    tooLong: !!call(function () { return P.isTooLongMsg ? P.isTooLongMsg() : false; }, false),
    busy: !!call(function () { return P.isBusyMsg ? P.isBusyMsg() : false; }, false),
    warning: String(call(function () { return P.modeWarning ? P.modeWarning() : ""; }, "") || ""),
    timings: P.timings || null
  };
};
