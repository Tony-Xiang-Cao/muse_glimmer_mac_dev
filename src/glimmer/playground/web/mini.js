// The floating memory monitor (/mini): opened from the app as an always-on-top panel (macOS app),
// a picture-in-picture window (Chrome, Edge) or a small popup (other browsers).
(() => {
  "use strict";
  const box = document.getElementById("mm");
  const hist = [];          // free %, one sample a second, last two minutes
  let apps = [];
  let enginePid = null;     // the model's process: shown as the model, not as an app
  let failures = 0;

  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const gb = (v) => (v == null ? "–" : v >= 10 ? v.toFixed(1) : v.toFixed(2));

  // macOS's pressure level plus swap activity: a loaded model is wired on purpose, so "free" alone looks
  // alarming when nothing is wrong. Swapping is what makes the model (and the Mac) slow.
  function state(m) {
    const swap = (m.swap_in_mbs || 0) + (m.swap_out_mbs || 0);
    if (m.pressure === "critical") return ["bad", "Critical"];
    if (swap > 10) return ["warn", "Swapping"];
    if (m.pressure === "warning") return ["warn", "Tight"];
    if (m.free_pct == null) return ["", "–"];
    return ["ok", "Normal"];
  }

  function spark() {
    const W = 120, H = 28;
    if (hist.length < 2) return `<svg class="mm-spark" viewBox="0 0 ${W} ${H}"></svg>`;
    const y = (v) => (H - 2 - (H - 4) * Math.max(0, Math.min(100, v)) / 100).toFixed(1);
    const pts = hist.map((v, i) => `${(W * (120 - hist.length + i) / 119).toFixed(1)},${y(v)}`).join(" ");
    return `<svg class="mm-spark" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" aria-label="free memory, last two minutes">` +
      `<line x1="0" x2="${W}" y1="${y(25)}" y2="${y(25)}"/><polyline points="${pts}"/></svg>`;
  }

  function render(d) {
    const m = d.memory || {}, g = d.gpu || {}, p = d.process || {}, eng = d.engine || {}, gen = d.gen || {};
    enginePid = eng.pid || null;
    hist.push(m.free_pct ?? 0);
    if (hist.length > 120) hist.shift();
    const [cls, label] = state(m);
    const total = m.total_gib || 1;
    const free = Math.max(0, total - (m.used_gib || 0));
    const seg = (v, c, t) => `<i class="${c}" style="width:${(100 * (v || 0) / total).toFixed(2)}%" title="${t}"></i>`;
    const swapping = (m.swap_in_mbs || 0) + (m.swap_out_mbs || 0) > 1;
    const model = eng.status === "ready" || eng.status === "starting"
      ? `${esc(eng.title || "model")} ${p.footprint_gib != null ? gb(p.footprint_gib) + " GB" : ""}`
      : "no model loaded";
    box.innerHTML =
      `<div class="mm-top"><span class="mm-free ${cls}">${m.free_pct ?? "–"}%</span><span class="mm-label">free</span>` +
      `<span class="mm-state ${cls}">${label}</span></div>` +
      `<div class="mm-bar">${seg(m.wired_gib, "seg-wired", "wired (includes the model)")}${seg(m.app_gib, "seg-app", "apps")}` +
      `${seg(m.compressed_gib, "seg-cmp", "compressed")}</div>` +
      `<div class="mm-legend"><span><b class="seg-wired"></b>wired ${gb(m.wired_gib)}</span><span><b class="seg-app"></b>apps ${gb(m.app_gib)}</span>` +
      `<span><b class="seg-cmp"></b>compressed ${gb(m.compressed_gib)}</span><span>free ${gb(free)} GB</span></div>` +
      spark() +
      `<div class="mm-foot">${model}${g.util != null ? ` · GPU ${g.util}%` : ""}` +
      `${gen.active && gen.tps ? ` · ${gen.tps} tok/s` : ""} · swap ${gb(m.swap_used_gib)} GB` +
      `${swapping ? ` · <span class="swap">swapping ${Math.round((m.swap_in_mbs || 0) + (m.swap_out_mbs || 0))} MB/s</span>` : ""}</div>` +
      (apps.length ? `<div class="mm-apps" title="Biggest apps right now">${apps.map((a) => `${esc(a.name)} ${gb(a.gib)}`).join(" · ")}</div>` : "");
    document.title = `${m.free_pct ?? "–"}% free · Glimmer`;
  }

  async function tick() {
    try {
      const r = await fetch("/api/stats", { cache: "no-store" });
      if (!r.ok) throw new Error(r.status);
      render(await r.json());
      failures = 0;
    } catch {
      if (++failures > 2) box.innerHTML = '<div class="mm-off">Glimmer isn\'t running.<br>Start it with ./glimmer app</div>';
    }
    setTimeout(tick, 1000);
  }

  async function topApps() {
    try {
      const r = await fetch("/api/memory?details=1", { cache: "no-store" });
      const d = await r.json();
      apps = (d.top_apps || []).filter((a) => !enginePid || !(a.pids || [a.pid]).includes(enginePid)).slice(0, 3);
    } catch { /* keep the last list */ }
    setTimeout(topApps, 10000);
  }

  tick();
  topApps();
})();
