// Glimmer Playground front end: plain JS, no build step, talks only to the local Glimmer server.
(() => {
  "use strict";
  const $ = (sel, root = document) => root.querySelector(sel);
  const h = (tag, cls) => { const e = document.createElement(tag); if (cls) e.className = cls; return e; };
  const esc = window.MD.esc;
  const sleep = (ms, signal) => new Promise((resolve, reject) => {
    const t = setTimeout(resolve, ms);
    signal?.addEventListener("abort", () => { clearTimeout(t); reject(new DOMException("Aborted", "AbortError")); }, { once: true });
  });
  const gb = (x) => (x == null ? "–" : `${Number(x).toFixed(1)} GB`);
  const fmtK = (n) => (n >= 1000 ? `${(n / 1000).toFixed(n >= 10000 ? 0 : 1)}k` : String(n));
  const fmtCtx = (n) => (n % 1024 === 0 ? `${n / 1024}k` : fmtK(n));   // 32768 -> "32k"
  const fmtDur = (s) => (s < 60 ? `${s}s` : `${Math.floor(s / 60)}m ${s % 60}s`);
  const firstLine = (s) => String(s || "").split("\n")[0].slice(0, 240);

  // ------------------------------------------------------------------ constants
  const DEFAULTS = { system_prompt: "", temperature: 1.0, top_p: 0.95, top_k: 64, max_tokens: 8192,
    reasoning_effort: "low", show_thinking: false, theme: "system", nerds: false };
  const CONTINUE_PROMPT = "Continue exactly where you stopped, mid-sentence if needed. Don't repeat anything you already wrote.";
  const EFFORTS = [
    { id: "low", label: "Low", desc: "Quick answers after a short think" },
    { id: "medium", label: "Medium", desc: "Thinks a little for everyday tasks" },
    { id: "high", label: "High", desc: "Thinks longer on hard problems" },
    { id: "xhigh", label: "Max", desc: "Deepest reasoning: slowest, most tokens" },
  ];
  const SUGGESTIONS = [
    ["Write an email", "Draft a short, friendly email asking my landlord to fix the heating this week."],
    ["Write code", "Write a Python script that renames the photos in a folder by the date they were taken."],
    ["Explain a concept", "Explain speculative decoding to a new engineer, with a simple analogy."],
    ["Plan a trip", "Plan a relaxed 3-day trip to Kyoto in autumn, with one food highlight per day."],
  ];
  const ICON = {
    copy: '<svg viewBox="0 0 24 24"><rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h8"/></svg>',
    retry: '<svg viewBox="0 0 24 24"><path d="M3 12a9 9 0 0 1 15.5-6.2L21 8"/><path d="M21 3v5h-5"/><path d="M21 12a9 9 0 0 1-15.5 6.2L3 16"/><path d="M3 21v-5h5"/></svg>',
    edit: '<svg viewBox="0 0 24 24"><path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z"/></svg>',
    trash: '<svg viewBox="0 0 24 24"><path d="M3 6h18M8 6V4h8v2M6 6l1 14h10l1-14"/></svg>',
    chev: '<svg class="chev" viewBox="0 0 24 24"><path d="m6 9 6 6 6-6"/></svg>',
    check: '<svg viewBox="0 0 24 24"><path d="M20 6 9 17l-5-5"/></svg>',
    x: '<svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6 6 18"/></svg>',
  };

  const el = {
    app: $("#app"), main: $("#main"), thread: $("#thread"), messages: $("#messages"), input: $("#input"),
    send: $("#sendBtn"), composer: $("#composer"), chatList: $("#chatList"), search: $("#search"),
    panel: $("#enginePanel"), effortMenu: $("#effortMenu"), toast: $("#toast"), drop: $("#dropzone"),
    atts: $("#attachments"), file: $("#fileInput"), ctx: $("#ctxHint"), nerds: $("#nerds"), nerdsBody: $("#nerdsBody"),
  };

  // ------------------------------------------------------------------ state
  let settings = loadSettings();
  let S = null;          // last /api/state
  let engine = null;     // engine info
  let chats = [];        // sidebar list [{id,title,updated}]
  let chat = null;       // open chat {id,title,created,messages}
  let pending = [];      // images (data URLs) waiting in the composer
  let busy = null;       // {ctrl, c} while a reply streams
  let live = null;       // {m, el} the assistant message being streamed
  let stick = true;      // keep the thread pinned to the bottom while streaming
  let pollTimer = 0;

  function loadSettings() {
    try { return { ...DEFAULTS, ...JSON.parse(localStorage.getItem("glimmer.settings") || "{}") }; } catch { return { ...DEFAULTS }; }
  }
  function saveSettings() { localStorage.setItem("glimmer.settings", JSON.stringify(settings)); }

  async function api(path, opts = {}) {
    const init = { method: opts.method || "GET", headers: {} };
    if (opts.body !== undefined) { init.body = JSON.stringify(opts.body); init.headers["Content-Type"] = "application/json"; }
    let r;
    try { r = await fetch(path, init); } catch { throw new Error("Can't reach the Glimmer server. Is it still running?"); }
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(typeof j.detail === "string" ? j.detail : `HTTP ${r.status}`);
    return j;
  }

  // ------------------------------------------------------------------ theme, greeting, toast
  const darkMQ = matchMedia("(prefers-color-scheme: dark)");
  function applyTheme() {
    const t = settings.theme === "system" ? (darkMQ.matches ? "dark" : "light") : settings.theme;
    document.documentElement.dataset.theme = t;
  }
  darkMQ.addEventListener("change", () => settings.theme === "system" && applyTheme());
  $("#themeBtn").onclick = () => {
    settings.theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    saveSettings(); applyTheme(); $("#themeSel").value = settings.theme;
  };

  function greet() {
    const hr = new Date().getHours();
    $("#greeting").textContent = hr < 5 ? "Up late?" : hr < 12 ? "Good morning" : hr < 18 ? "Good afternoon" : "Good evening";
  }

  let toastTimer = 0;
  function toast(msg, opts = {}) {
    const t = el.toast;
    t.replaceChildren(document.createTextNode(msg));
    if (opts.action) {
      const b = h("button", "toast-act"); b.type = "button"; b.textContent = opts.action;
      b.onclick = () => { t.hidden = true; opts.onAction(); };
      t.append(b);
    }
    t.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { t.hidden = true; }, opts.ms || 2600);
  }

  async function copyText(text) {
    try { await navigator.clipboard.writeText(text); } catch {
      const ta = h("textarea"); ta.value = text; ta.style.cssText = "position:fixed;opacity:0";
      document.body.append(ta); ta.select(); document.execCommand("copy"); ta.remove();
    }
    toast("Copied");
  }

  // ------------------------------------------------------------------ engine
  async function refreshState() { S = await api("/api/state"); setEngine(S.engine); renderAbout(); return S; }

  function setEngine(e) {
    const was = engine?.status;
    engine = e;
    renderEngine();
    if (was === "starting" && e.status === "ready")
      toast(`${e.title} is ready${e.load_seconds ? ` · loaded in ${Math.round(e.load_seconds)} s` : ""}`);
    if (was && was !== "error" && e.status === "error") toast("The engine stopped. Click the model name for details.", { ms: 5000 });
    if (!el.panel.hidden) renderPanel();
  }

  async function pollLoop() {
    clearTimeout(pollTimer);
    try { setEngine(await api("/api/engine")); } catch (err) {
      if (engine?.status !== "error" || engine.error !== err.message) setEngine({ ...(engine || {}), status: "error", error: err.message });
    }
    pollTimer = setTimeout(pollLoop, engine?.status === "starting" ? 1000 : 6000);
  }

  function renderEngine() {
    const e = engine || {};
    $("#engineDot").className = "dot " + ({ ready: "ready", starting: "starting", error: "error" }[e.status] || "");
    $("#engineTitle").textContent = e.title || "No engine";
    let st = "";
    if (e.status === "starting") st = `Loading the model${e.since != null ? ` · ${Math.round(e.since)} s` : "…"}`;
    else if (e.status === "error") st = "Engine error";
    else if (e.status === "stopped") st = "Stopped";
    else if (e.adapter) st = `+ ${e.adapter.split("/").pop()} adapter`;
    $("#engineStatus").textContent = st;
    updateCtx();
  }

  function renderAbout() {
    if (!S) return;
    const s = S.system;
    $("#aboutLine").textContent = `Glimmer ${S.version} · ${s.chip} · macOS ${s.macos} · ${Math.round(s.ram_gib)} GB RAM · GPU budget ${s.gpu_budget_gib} GB`;
  }

  async function openPanel() {
    const r = $("#engineBtn").getBoundingClientRect();
    el.panel.style.top = `${r.bottom + 6}px`;
    el.panel.style.left = `${Math.max(8, Math.min(r.left, innerWidth - 408))}px`;
    el.panel.hidden = false;
    renderPanel();
    try { await refreshState(); } catch (err) { toast(err.message); }
  }
  const closePanel = () => { el.panel.hidden = true; };

  let panelSig = "";
  function renderPanel() {
    if (!S) return;
    // Redraw only when something changed, so a click never lands on a button that was just replaced.
    const sig = JSON.stringify([S.profiles, S.recommended, S.adapters, S.api_base,
      engine?.profile, engine?.status, engine?.adapter, engine?.error, engine?.load_seconds]);
    if (sig === panelSig && el.panel.querySelector(".profile")) return;
    panelSig = sig;
    const budget = S.system?.gpu_budget_gib || 0;
    const list = $("#profileList");
    list.replaceChildren();
    for (const p of S.profiles) {
      const b = h("button", "profile" + (engine?.profile === p.id && engine.status !== "stopped" ? " current" : ""));
      b.type = "button"; b.disabled = !p.available; b.dataset.profile = p.id;
      const badges = (p.id === S.recommended ? '<span class="badge">RECOMMENDED</span>' : "") +
        (budget && p.gpu_gib > budget - 1 ? '<span class="badge warn" title="Needs most of this Mac\'s GPU memory: quit big apps first">TIGHT FIT</span>' : "");
      b.innerHTML = `<span class="pt">${esc(p.title)}${badges}</span><span class="pm">${esc(p.decode_tps)} · ${p.gpu_gib} GB</span>` +
        `<span class="ps">${esc(p.available ? p.summary : `Not installed (${p.missing}). Run ./glimmer setup`)}</span>`;
      list.append(b);
    }
    const hint = $("#engineHint");
    const st = engine?.status;
    hint.classList.toggle("err-text", st === "error");
    hint.textContent = st === "error" ? (engine.error || "The engine stopped.")
      : st === "starting" ? "Loading the model into memory…"
      : st === "ready" && engine.load_seconds ? `Loaded in ${engine.load_seconds} s. One model runs at a time.`
      : "One model runs at a time; switching takes ~20 s.";
    const row = $("#adapterRow"), sel = $("#adapterSelect");
    row.hidden = !(S.adapters && S.adapters.length);
    sel.innerHTML = '<option value="">None (base model)</option>' +
      S.adapters.map((a) => `<option value="${esc(a.path)}">${esc(a.name)}</option>`).join("");
    sel.value = engine?.profile === "mlx" && engine.adapter ? engine.adapter : "";
    $("#apiBase").textContent = S.api_base;
    $("#unloadBtn").hidden = !(st === "ready" || st === "starting");
  }

  async function switchEngine(profile, adapter = null) {
    if (busy) { toast("Stop the current reply first"); return; }
    if (engine && engine.profile === profile && (engine.adapter || null) === adapter &&
        (engine.status === "ready" || engine.status === "starting")) { closePanel(); return; }
    try {
      setEngine(await api("/api/engine", { method: "POST", body: { profile, adapter } }));
      closePanel();
      toast(`Loading ${engine.title}${adapter ? ` with ${adapter.split("/").pop()}` : ""}…`, { ms: 4000 });
      pollLoop();
    } catch (err) { toast(err.message, { ms: 6000 }); }
  }

  async function waitForEngine(signal) {
    for (;;) {
      const e = await api("/api/engine");
      setEngine(e);
      if (e.status === "ready") return;
      if (e.status !== "starting") {
        throw new Error(e.status === "error"
          ? `The engine isn't running (${firstLine(e.error)}). Pick an engine from the menu at the top.`
          : "No engine is running. Pick one from the menu at the top.");
      }
      await sleep(1000, signal);
    }
  }

  $("#engineBtn").onclick = () => (el.panel.hidden ? openPanel() : closePanel());
  $("#profileList").addEventListener("click", (e) => {
    const b = e.target.closest("[data-profile]");
    if (b && !b.disabled) switchEngine(b.dataset.profile, b.dataset.profile === "mlx" ? ($("#adapterSelect").value || null) : null);
  });
  $("#adapterSelect").addEventListener("change", (e) => switchEngine("mlx", e.target.value || null));
  $("#unloadBtn").onclick = async () => {
    if (busy) { toast("Stop the current reply first"); return; }
    try {
      setEngine(await api("/api/engine/stop", { method: "POST" }));
      closePanel();
      toast("Model unloaded. Pick an engine to load it again.", { ms: 4000 });
      setTimeout(refreshMemory, 1500);
    } catch (err) { toast(err.message); }
  };

  // ------------------------------------------------------------------ memory
  async function refreshMemory() {
    if (document.hidden) return;
    try {
      const m = await api("/api/memory");
      const free = m.free_pct;
      const verdict = { normal: "Normal", warning: "Tight", critical: "Critical" }[m.pressure] || "";
      $("#memText").textContent = free == null ? "–" : verdict ? `${verdict} · ${free}% free` : `${free}% free`;
      const fill = $("#memFill");
      fill.style.width = `${free == null ? 0 : 100 - free}%`;
      fill.style.background = free == null ? "" : m.pressure === "critical" ? "var(--bad)" : m.pressure === "warning" ? "var(--warn)" : "var(--ok)";
      $("#memCard").title = `Memory pressure: ${m.pressure || "–"} · wired ${gb(m.wired_gib)} · compressed ${gb(m.compressed_gib)} · swap ${gb(m.swap_used_gib)}`;
    } catch { /* the engine poll reports a dead server */ }
  }

  async function showMemory() {
    $("#memDialog").showModal();
    const box = $("#memDetails");
    box.textContent = "Measuring…";
    try {
      const m = await api("/api/memory?details=1");
      const rows = [
        ["Free (macOS estimate)", m.free_pct == null ? "–" : `${m.free_pct}%`],
        ["Wired (model + system)", gb(m.wired_gib)],
        ["Compressed", gb(m.compressed_gib)],
        ["Swap in use", gb(m.swap_used_gib)],
        ["GPU memory budget", gb(S?.system?.gpu_budget_gib)],
        ["Installed RAM", gb(m.ram_gib)],
      ];
      // macOS reports GPU-resident weights poorly per process, so the model row uses the measured GPU footprint.
      const prof = S?.profiles?.find((p) => p.id === engine?.profile);
      const running = engine && (engine.status === "ready" || engine.status === "starting") && prof;
      const apps = (m.top_apps || []).filter((a) => !(engine && (a.pids || [a.pid]).includes(engine.pid)));
      const appRows = (running ? [`<tr><td>Glimmer model · ${esc(prof.title)} <span class="badge">MODEL</span></td><td>~${gb(prof.gpu_gib)}</td></tr>`] : [])
        .concat(apps.map((a) => `<tr><td>${esc(a.name)}</td><td>${gb(a.gib)}</td></tr>`));
      box.innerHTML = `<table>${rows.map(([k, v]) => `<tr><td>${esc(k)}</td><td>${esc(v)}</td></tr>`).join("")}</table>` +
        (appRows.length ? `<div class="sb-label flush">Biggest apps right now</div><table>${appRows.join("")}</table>` : "") +
        '<p class="tip">The model keeps 14–18 GB in GPU memory. If replies slow down or swap keeps growing, quit the biggest apps above, or switch to the Balanced (MLX) or Lean engine.</p>';
    } catch (err) { box.textContent = err.message; }
  }
  $("#memCard").onclick = showMemory;
  $("#memPop").onclick = popOutMemory;

  // A small always-on-top memory monitor: a native panel in the macOS app, picture-in-picture in Chrome
  // and Edge, a popup window elsewhere.
  async function popOutMemory() {
    const native = window.webkit?.messageHandlers?.glimmer;
    if (native) { native.postMessage({ window: "memory" }); return; }
    if ("documentPictureInPicture" in window) {
      try {
        const pip = await window.documentPictureInPicture.requestWindow({ width: 300, height: 220 });
        pip.document.title = "Memory · Glimmer";
        pip.document.body.style.margin = "0";
        const frame = pip.document.createElement("iframe");
        frame.src = "/mini";
        frame.title = "Memory";
        frame.style.cssText = "border:0;display:block;width:100vw;height:100vh";
        pip.document.body.append(frame);
        return;
      } catch { /* fall back to a popup */ }
    }
    const w = window.open("/mini", "glimmer-memory", "popup,width=320,height=232");
    if (!w) toast("Allow pop-ups for this page to open the memory monitor");
  }

  // ------------------------------------------------------------------ sidebar + chats
  function setSidebar(open, persist = true) {
    el.app.classList.toggle("sb-collapsed", !open);
    if (persist) localStorage.setItem("glimmer.sidebar", open ? "1" : "0");
  }
  $("#collapseSidebar").onclick = () => setSidebar(false);
  $("#expandSidebar").onclick = () => setSidebar(true);

  async function loadChats() {
    try { chats = await api("/api/chats"); } catch { chats = []; }
    renderChatList();
  }

  function renderChatList() {
    const q = el.search.value.trim().toLowerCase();
    const items = chats.filter((c) => !q || c.title.toLowerCase().includes(q));
    el.chatList.replaceChildren();
    if (!items.length) {
      const d = h("div", "chat-empty"); d.textContent = q ? "No chats match" : "Your chats will show up here";
      el.chatList.append(d);
      return;
    }
    for (const c of items) {
      const a = h("div", "chat-item" + (chat && chat.id === c.id ? " active" : ""));
      a.dataset.id = c.id; a.title = c.title; a.tabIndex = 0; a.setAttribute("role", "button");
      a.innerHTML = `<span class="t"></span><button class="del" type="button" aria-label="Delete chat" title="Delete chat">${ICON.trash}</button>`;
      a.querySelector(".t").textContent = c.title;
      el.chatList.append(a);
    }
  }

  el.chatList.addEventListener("click", (e) => {
    const item = e.target.closest(".chat-item");
    if (!item) return;
    if (e.target.closest(".del")) { deleteChat(item.dataset.id); return; }
    openChat(item.dataset.id);
  });
  el.chatList.addEventListener("keydown", (e) => {
    const item = e.target.closest(".chat-item");
    if (item && e.key === "Enter") openChat(item.dataset.id);
  });
  el.search.addEventListener("input", renderChatList);

  function renderAll() {
    el.main.classList.toggle("is-empty", !chat || !chat.messages.length);
    renderMessages();
    renderChatList();
    updateCtx();
    document.title = chat?.title ? `${chat.title} · Glimmer` : "Glimmer";
  }

  function newChat() {
    if (busy) stop();
    chat = null;
    history.replaceState(null, "", location.pathname);
    greet();
    renderAll();
    el.input.focus();
  }

  async function openChat(id) {
    if (busy) stop();
    try { chat = await api(`/api/chats/${encodeURIComponent(id)}`); } catch { toast("That chat couldn't be opened"); newChat(); return; }
    chat.messages = chat.messages || [];
    history.replaceState(null, "", `#${id}`);
    if (innerWidth <= 820) setSidebar(false, false);
    stick = true;
    renderAll();
    el.thread.scrollTop = el.thread.scrollHeight;
    el.input.focus();
  }

  async function saveChat(c) {
    if (!c) return;
    try {
      const r = await api(`/api/chats/${c.id}`, { method: "PUT", body: { title: c.title, created: c.created, messages: c.messages } });
      c.updated = r.updated;
      chats = [{ id: c.id, title: c.title || "New chat", updated: r.updated }, ...chats.filter((x) => x.id !== c.id)];
      renderChatList();
    } catch (err) { toast(`Couldn't save this chat: ${err.message}`, { ms: 5000 }); }
  }

  async function deleteChat(id) {
    let backup = null;
    try { backup = await api(`/api/chats/${id}`); } catch { /* deleting anyway */ }
    try { await api(`/api/chats/${id}`, { method: "DELETE" }); } catch (err) { toast(err.message); return; }
    chats = chats.filter((c) => c.id !== id);
    if (chat && chat.id === id) newChat(); else renderChatList();
    toast("Chat deleted", backup ? { action: "Undo", ms: 6000, onAction: async () => {
      await api(`/api/chats/${id}`, { method: "PUT", body: backup });
      await loadChats();
      openChat(id);
    } } : {});
  }

  // ------------------------------------------------------------------ messages
  const toolBtn = (act, icon, label) => `<button type="button" data-act="${act}" title="${label}" aria-label="${label}">${icon}</button>`;

  function renderMessages() {
    el.messages.replaceChildren();
    if (!chat) return;
    chat.messages.forEach((m, i) => el.messages.append(m.role === "user" ? userNode(m, i) : assistantNode(m, i)));
    const last = el.messages.lastElementChild;
    if (last) last.classList.add("last");
  }

  function userNode(m, i) {
    const n = h("div", "msg user");
    n.dataset.i = i;
    const b = h("div", "bubble");
    if (m.images?.length) {
      const imgs = h("div", "imgs");
      for (const src of m.images) { const im = new Image(); im.src = src; im.alt = "Attached image"; imgs.append(im); }
      b.append(imgs);
    }
    b.append(document.createTextNode(m.content || ""));
    const tools = h("div", "msg-tools");
    tools.innerHTML = toolBtn("copy", ICON.copy, "Copy") + toolBtn("edit", ICON.edit, "Edit");
    n.append(b, tools);
    return n;
  }

  function assistantNode(m, i) {
    const streaming = !!(live && live.m === m);
    const n = h("div", "msg assistant" + (streaming ? " streaming" : ""));
    n.dataset.i = i;
    n.innerHTML = '<div class="avatar"><img src="/static/icon.svg" alt=""></div><div class="a-body"></div>';
    if (streaming) live.el = n;
    paint(n, m, streaming);
    return n;
  }

  function slots(n) {
    if (!n._s) {
      const s = { notice: h("div", "notice"), think: null, md: h("div", "md"), err: h("div", "err"), tools: h("div", "msg-tools") };
      n.querySelector(".a-body").append(s.notice, s.md, s.err, s.tools);
      n._s = s;
    }
    return n._s;
  }

  function addCaret(root) {
    let node = root;
    for (;;) {
      const c = node.lastChild;
      if (!c || c.nodeType !== 1 || c.matches("hr, br, img, button, .code-head")) break;
      node = c;
    }
    node.append(h("span", "caret"));
  }

  function paint(n, m, streaming) {
    const s = slots(n);
    s.notice.hidden = !m.notice;
    s.notice.textContent = m.notice || "";

    if (m.reasoning) {
      if (!s.think) {
        s.think = h("details", "thinking");
        s.think.innerHTML = `<summary><span class="lbl"></span>${ICON.chev}</summary><div class="tk"></div>`;
        s.think.open = streaming && settings.show_thinking;
        s.autoOpen = s.think.open;
        s.md.before(s.think);
      }
      const thinkingNow = streaming && !m.content;
      const lbl = s.think.querySelector(".lbl");
      lbl.textContent = thinkingNow ? "Thinking…" : m.thought_s != null ? `Thought for ${fmtDur(m.thought_s)}` : "Thoughts";
      lbl.classList.toggle("shimmer", thinkingNow);
      const tk = s.think.querySelector(".tk");
      tk.textContent = m.reasoning;
      if (thinkingNow && s.think.open) tk.scrollTop = tk.scrollHeight;
      if (!thinkingNow && s.autoOpen) { s.think.open = false; s.autoOpen = false; }
    }

    if (m.content) {
      s.md.innerHTML = window.MD.render(m.content);
    } else if (!streaming && m.reasoning && !m.stopped && !m.error) {
      s.md.innerHTML = '<p class="muted">The model spent its whole token budget thinking. Raise <b>Max reply tokens</b> in Settings, or pick a lower thinking level.</p>';
    } else {
      s.md.replaceChildren();
    }
    if (streaming && (m.content || !m.reasoning)) addCaret(s.md);

    s.err.hidden = !m.error;
    s.err.textContent = m.error || "";

    s.tools.hidden = streaming;
    if (!streaming) {
      const isLast = chat && chat.messages[chat.messages.length - 1] === m;
      const hitLimit = m.stats?.finish === "length";
      s.tools.innerHTML = (m.content ? toolBtn("copy", ICON.copy, "Copy") : "") +
        (isLast ? toolBtn("retry", ICON.retry, "Retry") : "") +
        (m.stopped ? '<span class="stats">Stopped</span>' : "") +
        (hitLimit ? `<span class="stats warn" title="Raise “Max reply tokens” in Settings to allow longer replies">Reached the ${fmtInt(m.stats.max_tokens)}-token limit</span>` +
          (isLast ? '<button type="button" class="chip-btn" data-act="continue">Continue</button>' : "") : "") +
        (m.stats ? `<span class="stats" title="${esc(statsTitle(m.stats))}">${esc(statsText(m.stats))}</span>` : "");
    }
  }

  const fmtInt = (n) => Number(n || 0).toLocaleString();
  function statsText(st) {
    const p = [];
    if (st.tps) p.push(`${st.tps} tok/s`);
    if (st.completion_tokens) p.push(`${fmtInt(st.completion_tokens)} tokens`);
    if (settings.nerds) {   // the full picture, inline
      if (st.reasoning_tokens) p.push(`≈${fmtInt(st.reasoning_tokens)} thinking`);
      if (st.prompt_tokens) p.push(`prompt ${fmtInt(st.prompt_tokens)}${st.prompt_tps ? ` @ ${st.prompt_tps} tok/s` : ""}`);
      if (st.ttft_s != null) p.push(`first token ${st.ttft_s}s`);
      if (st.elapsed_s != null) p.push(`${st.elapsed_s}s total`);
      if (st.draft_accept != null) p.push(`${Math.round(st.draft_accept * 100)}% drafts accepted`);
      if (st.ctx && st.prompt_tokens) p.push(`context ${fmtInt(st.prompt_tokens + (st.completion_tokens || 0))} / ${fmtCtx(st.ctx)}`);
      if (st.continued) p.push(`continued ×${st.continued}`);
    }
    return p.join(" · ");
  }

  function statsTitle(st) {
    const prof = S?.profiles?.find((p) => p.id === st.engine);
    const lines = [`Engine: ${prof ? prof.title : st.engine}`];
    if (st.adapter) lines.push(`Adapter: ${st.adapter}`);
    lines.push(`Thinking: ${(EFFORTS.find((e) => e.id === st.effort) || {}).label || st.effort}`);
    if (st.ttft_s != null) lines.push(`First token after ${st.ttft_s} s`);
    if (st.prompt_tokens) lines.push(`Prompt: ${st.prompt_tokens} tokens${st.prompt_tps ? ` at ${st.prompt_tps} tok/s` : ""}`);
    if (st.draft_accept != null) lines.push(`Draft tokens accepted: ${Math.round(st.draft_accept * 100)}%`);
    if (st.completion_tokens) lines.push(`Reply: ${fmtInt(st.completion_tokens)} tokens` +
      (st.reasoning_tokens ? ` (≈${fmtInt(st.reasoning_tokens)} thinking, ≈${fmtInt(st.content_tokens)} answer)` : ""));
    if (st.elapsed_s != null) lines.push(`Total time: ${st.elapsed_s} s`);
    if (st.finish) lines.push(`Stopped because: ${st.finish === "length" ? `it reached the ${fmtInt(st.max_tokens)}-token limit` : st.finish === "stop" ? "the model finished" : st.finish}`);
    return lines.join("\n");
  }

  el.messages.addEventListener("click", (e) => {
    const cc = e.target.closest(".copy-code");
    if (cc) {
      copyText(cc.closest(".codeblock").querySelector("pre code").textContent);
      cc.textContent = "Copied";
      setTimeout(() => { cc.textContent = "Copy"; }, 1200);
      return;
    }
    const b = e.target.closest("[data-act]");
    if (!b || !chat) return;
    const i = Number(b.closest(".msg").dataset.i);
    const m = chat.messages[i];
    if (b.dataset.act === "copy") copyText(m.content || "");
    else if (b.dataset.act === "retry") regenerate(i);
    else if (b.dataset.act === "continue") { if (!busy) streamReply(m); }
    else if (b.dataset.act === "edit") editMessage(i);
  });

  // ------------------------------------------------------------------ scrolling
  let frame = 0;
  function scheduleRender() {
    if (frame) return;
    frame = requestAnimationFrame(() => {
      frame = 0;
      if (live?.el) { paint(live.el, live.m, true); stickScroll(); }
    });
  }
  function stickScroll() { if (stick) el.thread.scrollTop = el.thread.scrollHeight; }
  el.thread.addEventListener("scroll", () => {
    const d = el.thread.scrollHeight - el.thread.scrollTop - el.thread.clientHeight;
    stick = d < 60;
    $("#toBottom").classList.toggle("show", d > 240);
  });
  $("#toBottom").onclick = () => { stick = true; el.thread.scrollTo({ top: el.thread.scrollHeight, behavior: "smooth" }); };

  // ------------------------------------------------------------------ sending + streaming
  const makeTitle = (text) => text.replace(/\s+/g, " ").trim().slice(0, 60) || "Image chat";

  async function send() {
    const text = el.input.value.trim();
    if (busy || (!text && !pending.length)) return;
    if (!chat) {
      let id;
      try { ({ id } = await api("/api/chats", { method: "POST" })); } catch (err) { toast(err.message, { ms: 5000 }); return; }
      chat = { id, title: makeTitle(text), created: Date.now() / 1000, messages: [] };
      history.replaceState(null, "", `#${id}`);
    }
    const last = chat.messages[chat.messages.length - 1];
    if (last && last.role === "assistant" && !last.content) chat.messages.pop();   // drop a failed, empty reply
    chat.messages.push({ role: "user", content: text, ...(pending.length ? { images: pending } : {}) });
    el.input.value = "";
    pending = [];
    renderAttachments();
    autosize();
    saveChat(chat);
    streamReply();
  }

  function regenerate(i) {
    if (busy || !chat) return;
    chat.messages.splice(i);
    streamReply();
  }

  function editMessage(i) {
    if (busy) { toast("Stop the current reply first"); return; }
    const n = el.messages.querySelector(`.msg[data-i="${i}"]`);
    const m = chat.messages[i];
    const box = h("div", "edit-box");
    const ta = h("textarea"); ta.value = m.content || "";
    const row = h("div", "row");
    row.innerHTML = '<button type="button" class="btn ghost" data-x="cancel">Cancel</button><button type="button" class="btn" data-x="save">Send</button>';
    box.append(ta, row);
    n.replaceChildren(box);
    ta.style.height = `${Math.min(ta.scrollHeight + 4, innerHeight * 0.5)}px`;
    ta.focus();
    ta.setSelectionRange(ta.value.length, ta.value.length);
    const save = () => {
      const v = ta.value.trim();
      if (!v && !m.images?.length) return;
      chat.messages.splice(i);
      chat.messages.push({ ...m, content: v });
      saveChat(chat);
      streamReply();
    };
    row.addEventListener("click", (e) => {
      const x = e.target.closest("[data-x]")?.dataset.x;
      if (x === "cancel") renderMessages(); else if (x === "save") save();
    });
    ta.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); save(); }
      if (e.key === "Escape") { e.stopPropagation(); renderMessages(); }
    });
  }

  function stop() { busy?.ctrl.abort(); }

  function setBusy(on) {
    el.main.classList.toggle("busy", on);
    updateSend();
  }

  // cont: an assistant message that hit the token limit; its continuation streams into the same bubble
  async function streamReply(cont = null) {
    const c = chat;
    const m = cont || { role: "assistant", content: "", reasoning: "" };
    const history_ = c.messages.slice(0, cont ? c.messages.indexOf(cont) + 1 : c.messages.length)
      .filter((x) => x.role === "user" || x.content)
      .map((x) => ({ role: x.role, content: x.content || "", ...(x.images ? { images: x.images } : {}) }));
    // Cut off while still thinking: there is no answer to continue from, so try again with more room.
    const thinkingOnly = cont && !cont.content;
    const prevStats = cont && !thinkingOnly ? cont.stats : null;
    let budget = settings.max_tokens;
    if (thinkingOnly) {
      budget = Math.max(settings.max_tokens * 2, settings.max_tokens + 2048);
      Object.assign(m, { reasoning: "", stats: null, stopped: false, error: "", thought_s: null });
    } else if (cont) {
      history_.push({ role: "user", content: CONTINUE_PROMPT });
      Object.assign(m, { stats: null, stopped: false, error: "", thought_s: null });
      if (m.reasoning) m.reasoning += "\n\n";
    } else c.messages.push(m);
    live = { m, el: null };
    const ctrl = new AbortController();
    busy = { ctrl, c };
    stick = true;
    renderAll();
    setBusy(true);
    stickScroll();

    let thinkStart = 0, contentStart = 0;
    const handle = (ev) => {
      if (ev.t === "reasoning") { if (!thinkStart) thinkStart = performance.now(); m.reasoning += ev.v; }
      else if (ev.t === "content") {
        if (!contentStart) {
          contentStart = performance.now();
          if (thinkStart) m.thought_s = Math.max(1, Math.round((contentStart - thinkStart) / 1000));
        }
        m.content += ev.v;
      }
      else if (ev.t === "notice") m.notice = m.notice ? `${m.notice} ${ev.v}` : ev.v;
      else if (ev.t === "stats") {
        m.stats = ev.v;
        if (prevStats) {   // a continuation: count the whole reply
          for (const k of ["completion_tokens", "reasoning_tokens", "content_tokens", "elapsed_s"])
            if (prevStats[k] != null) m.stats[k] = Math.round(((m.stats[k] || 0) + prevStats[k]) * 10) / 10;
          m.stats.continued = (prevStats.continued || 0) + 1;
        }
      }
      else if (ev.t === "error") m.error = ev.v;
      scheduleRender();
    };

    try {
      if (!engine || engine.status !== "ready") {
        m.notice = "Waiting for the model to finish loading…";
        scheduleRender();
        await waitForEngine(ctrl.signal);
        m.notice = "";
      }
      const res = await fetch("/api/chat", {
        method: "POST", headers: { "Content-Type": "application/json" }, signal: ctrl.signal,
        body: JSON.stringify({ messages: history_, settings: {
          system_prompt: settings.system_prompt, temperature: settings.temperature, top_p: settings.top_p,
          top_k: settings.top_k, max_tokens: budget, reasoning_effort: settings.reasoning_effort } }),
      });
      if (!res.ok) {
        const j = await res.json().catch(() => ({}));
        throw new Error(typeof j.detail === "string" ? j.detail : `HTTP ${res.status}`);
      }
      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let k;
        while ((k = buf.indexOf("\n\n")) >= 0) {
          const block = buf.slice(0, k);
          buf = buf.slice(k + 2);
          for (const line of block.split("\n")) {
            if (!line.startsWith("data:")) continue;
            try { handle(JSON.parse(line.slice(5))); } catch { /* ignore a malformed event */ }
          }
        }
      }
    } catch (err) {
      if (err.name === "AbortError") m.stopped = true;
      else m.error = String(err.message || err);
    } finally {
      if (thinkStart && m.thought_s == null) m.thought_s = Math.max(1, Math.round((performance.now() - thinkStart) / 1000));
      if (!m.content && !m.reasoning && !m.error && !m.stopped) m.error = "The model returned an empty reply. Try again, or switch engines.";
      if (m.notice === "Waiting for the model to finish loading…") m.notice = "";
      const node = live?.el;
      live = null;
      busy = null;
      setBusy(false);
      if (node?.isConnected) {
        node.classList.remove("streaming");
        paint(node, m, false);
      }
      saveChat(c);
      stickScroll();
    }
  }

  // ------------------------------------------------------------------ composer
  function autosize() {
    el.input.style.height = "auto";
    el.input.style.height = `${Math.min(el.input.scrollHeight, innerHeight * 0.4)}px`;
  }
  function updateSend() {
    el.send.disabled = !busy && !(el.input.value.trim() || pending.length);
    const label = busy ? "Stop (Esc)" : "Send (Enter)";
    el.send.setAttribute("aria-label", label);
    el.send.title = label;
  }

  function estTokens() {
    if (!chat) return 0;
    let chars = (settings.system_prompt || "").length, imgs = 0;
    for (const m of chat.messages) { chars += (m.content || "").length + 12; imgs += (m.images || []).length; }
    return Math.round(chars / 3.6 + imgs * 1000);
  }
  function updateCtx() {
    const n = estTokens() + Math.round(el.input.value.length / 3.6);
    const max = S?.profiles?.find((p) => p.id === engine?.profile)?.ctx || 0;
    if (n < 500 || !max) { el.ctx.textContent = ""; return; }
    const full = n > max * 0.85;
    el.ctx.textContent = `~${fmtK(n)} / ${fmtCtx(max)} tokens`;
    el.ctx.classList.toggle("full", full);
    el.ctx.title = full ? "This chat is close to the model's context limit. Start a new chat for best results." : "Approximate context used by this chat";
  }

  el.input.addEventListener("input", () => { autosize(); updateSend(); updateCtx(); });
  el.input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229) { e.preventDefault(); if (!busy) send(); }
  });
  el.composer.addEventListener("submit", (e) => { e.preventDefault(); if (busy) stop(); else send(); });

  function renderEffort() {
    const cur = EFFORTS.find((x) => x.id === settings.reasoning_effort) || EFFORTS[0];
    $("#effortLabel").textContent = `Thinking · ${cur.label}`;
    el.effortMenu.innerHTML = EFFORTS.map((x) =>
      `<button type="button" role="menuitemradio" aria-checked="${x.id === cur.id}" data-effort="${x.id}"><span>${x.label}</span>` +
      `<span class="d">${x.desc}</span>${x.id === cur.id ? `<span class="ck">${ICON.check}</span>` : ""}</button>`).join("");
  }
  $("#effortBtn").onclick = () => { el.effortMenu.hidden = !el.effortMenu.hidden; };
  el.effortMenu.addEventListener("click", (e) => {
    const b = e.target.closest("[data-effort]");
    if (!b) return;
    settings.reasoning_effort = b.dataset.effort;
    saveSettings();
    renderEffort();
    el.effortMenu.hidden = true;
    el.input.focus();
  });

  function renderSuggestions() {
    const box = $("#suggestions");
    box.innerHTML = SUGGESTIONS.map(([label], i) => `<button type="button" data-s="${i}">${esc(label)}</button>`).join("");
    box.onclick = (e) => {
      const b = e.target.closest("[data-s]");
      if (!b) return;
      el.input.value = SUGGESTIONS[Number(b.dataset.s)][1];
      autosize(); updateSend(); el.input.focus();
    };
  }

  // ------------------------------------------------------------------ images
  function renderAttachments() {
    el.atts.replaceChildren(...pending.map((src, i) => {
      const d = h("div", "att");
      d.innerHTML = `<img alt="Attachment ${i + 1}"><button type="button" aria-label="Remove image" data-rm="${i}">${ICON.x}</button>`;
      d.querySelector("img").src = src;
      return d;
    }));
    updateSend();
  }
  el.atts.addEventListener("click", (e) => {
    const b = e.target.closest("[data-rm]");
    if (b) { pending.splice(Number(b.dataset.rm), 1); renderAttachments(); }
  });

  function loadImage(file) {
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(file);
      const im = new Image();
      im.onload = () => { URL.revokeObjectURL(url); resolve(im); };
      im.onerror = () => { URL.revokeObjectURL(url); reject(new Error("unsupported image")); };
      im.src = url;
    });
  }
  async function downscale(file, max = 1280) {
    const im = await loadImage(file);
    const k = Math.min(1, max / Math.max(im.naturalWidth, im.naturalHeight));
    const cv = h("canvas");
    cv.width = Math.max(1, Math.round(im.naturalWidth * k));
    cv.height = Math.max(1, Math.round(im.naturalHeight * k));
    const g = cv.getContext("2d");
    g.fillStyle = "#fff";
    g.fillRect(0, 0, cv.width, cv.height);
    g.drawImage(im, 0, 0, cv.width, cv.height);
    return cv.toDataURL("image/jpeg", 0.88);
  }
  async function addFiles(files) {
    const imgs = [...files].filter((f) => f.type.startsWith("image/"));
    if (!imgs.length) { toast("Only images can be attached"); return; }
    const room = Math.max(0, 4 - pending.length);
    for (const f of imgs.slice(0, room)) {
      try { pending.push(await downscale(f)); } catch { toast(`Couldn't read ${f.name}`); }
    }
    renderAttachments();
    el.input.focus();
    if (imgs.length > room) toast("Up to 4 images per message");
    else if (engine && !engine.vision) {
      const v = S?.profiles?.find((p) => p.id === "vision");
      toast("Pictures need the Vision engine.", v?.available ? { action: "Switch", onAction: () => switchEngine("vision"), ms: 6000 } : { ms: 5000 });
    }
  }
  $("#attachBtn").onclick = () => el.file.click();
  el.file.addEventListener("change", () => { addFiles(el.file.files); el.file.value = ""; });
  el.input.addEventListener("paste", (e) => {
    const files = [...(e.clipboardData?.files || [])].filter((f) => f.type.startsWith("image/"));
    if (!files.length) return;
    if (!e.clipboardData.getData("text/plain")) e.preventDefault();
    addFiles(files);
  });
  let dragDepth = 0;
  const hasFiles = (e) => [...(e.dataTransfer?.types || [])].includes("Files");
  window.addEventListener("dragenter", (e) => { if (hasFiles(e)) { e.preventDefault(); dragDepth++; el.drop.hidden = false; } });
  window.addEventListener("dragover", (e) => { if (hasFiles(e)) e.preventDefault(); });
  window.addEventListener("dragleave", (e) => { if (hasFiles(e) && --dragDepth <= 0) { dragDepth = 0; el.drop.hidden = true; } });
  window.addEventListener("drop", (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault(); dragDepth = 0; el.drop.hidden = true;
    addFiles(e.dataTransfer.files);
  });

  // ------------------------------------------------------------------ settings dialog
  const FIELDS = [["sysPrompt", "system_prompt", "text"], ["temp", "temperature", "float"], ["topP", "top_p", "float"],
    ["topK", "top_k", "int"], ["maxTok", "max_tokens", "int"], ["showThinking", "show_thinking", "bool"], ["themeSel", "theme", "text"]];
  function fillSettings() {
    for (const [id, key, type] of FIELDS) {
      const f = $(`#${id}`);
      if (type === "bool") f.checked = !!settings[key]; else f.value = settings[key];
    }
    $("#tempVal").textContent = Number(settings.temperature).toFixed(2);
    $("#topPVal").textContent = Number(settings.top_p).toFixed(2);
  }
  for (const [id, key, type] of FIELDS) {
    $(`#${id}`).addEventListener(type === "bool" || id === "themeSel" ? "change" : "input", (e) => {
      let v = type === "bool" ? e.target.checked : e.target.value;
      if (type === "float") v = parseFloat(v);
      if (type === "int") v = parseInt(v, 10);
      if ((type === "float" || type === "int") && !Number.isFinite(v)) return;
      settings[key] = v;
      saveSettings();
      $("#tempVal").textContent = Number(settings.temperature).toFixed(2);
      $("#topPVal").textContent = Number(settings.top_p).toFixed(2);
      if (key === "theme") applyTheme();
      if (key === "system_prompt") updateCtx();
    });
  }
  $("#openSettings").onclick = () => { fillSettings(); $("#settings").showModal(); };
  $("#resetSettings").onclick = () => {
    for (const k of ["temperature", "top_p", "top_k", "max_tokens"]) settings[k] = DEFAULTS[k];
    saveSettings(); fillSettings();
    toast("Sampling reset to Meta's recommended values");
  };

  // ------------------------------------------------------------------ stats for nerds
  const nerdHist = { gpu: [], cpu: [], tps: [] };
  let nerdTimer = 0, nerdBusy = false;
  function setNerds(on) {
    settings.nerds = on;
    saveSettings();
    el.nerds.hidden = !on;
    $("#nerdBtn").classList.toggle("on", on);
    $("#nerdBtn").setAttribute("aria-pressed", String(on));
    clearTimeout(nerdTimer);
    if (on) pollNerds();
    renderAll();   // message stats switch between short and full
  }
  async function pollNerds() {
    clearTimeout(nerdTimer);
    if (!settings.nerds) return;
    if (!document.hidden && !nerdBusy) {
      nerdBusy = true;
      try { renderNerds(await api("/api/stats")); } catch { /* the server is restarting */ }
      nerdBusy = false;
    }
    nerdTimer = setTimeout(pollNerds, 1000);
  }
  const keep = (arr, v) => { arr.push(v); if (arr.length > 60) arr.shift(); };
  function spark(arr, max) {
    if (arr.length < 2) return '<svg class="spark"></svg>';
    const W = 120, H = 22, top = Math.max(max || 0, ...arr, 1);
    const pts = arr.map((v, i) => `${(W * (60 - arr.length + i) / 59).toFixed(1)},${(H - 1.5 - (H - 3) * Math.min(1, (v || 0) / top)).toFixed(1)}`);
    return `<svg class="spark" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none"><polyline points="${pts.join(" ")}"/></svg>`;
  }
  const lv = (v, warn, bad, invert) => {
    if (v == null) return "";
    const x = invert ? -v : v, w = invert ? -warn : warn, b = invert ? -bad : bad;
    return x >= b ? "lv-bad" : x >= w ? "lv-warn" : "";
  };
  const nrow = (k, v, ...subs) => `<div class="nr"><span class="k">${k}</span><span class="v">${v}</span>` +
    subs.filter(Boolean).map((x) => x.startsWith("<div") ? x : `<span class="sub">${x}</span>`).join("") + "</div>";
  function renderNerds(d) {
    const g = d.gpu || {}, c = d.cpu || {}, mem = d.memory || {}, th = d.thermal || {}, eng = d.engine || {};
    const gen = d.gen || {}, pr = d.process || {};
    keep(nerdHist.gpu, g.util ?? 0); keep(nerdHist.cpu, c.total ?? 0); keep(nerdHist.tps, gen.active ? gen.tps || 0 : 0);
    const rows = [];
    rows.push(nrow("GPU", `<b>${g.util ?? "–"}%</b>${spark(nerdHist.gpu, 100)}`,
      g.renderer || g.tiler ? `renderer ${g.renderer}% · tiler ${g.tiler}%` : "",
      g.in_use_gib != null ? `${g.in_use_gib} GB in use · ${g.alloc_gib} GB allocated${g.cores ? ` · ${g.cores} cores` : ""}` : ""));
    const levels = c.levels || [];
    const coreBars = (c.cores || []).map((v, i) => `<i style="--v:${v}%" title="core ${i}: ${v}%"></i>`).join("");
    rows.push(nrow("CPU", `<b>${c.total ?? "–"}%</b>${spark(nerdHist.cpu, 100)}`,
      coreBars ? `<div class="cores">${coreBars}</div>` : "",
      levels.length ? levels.map((l) => `${l.count} ${l.name}`).join(" + ") + " cores" : ""));
    const swapping = (mem.swap_in_mbs || 0) + (mem.swap_out_mbs || 0) > 1;
    const pcls = mem.pressure === "critical" ? "lv-bad" : mem.pressure === "warning" ? "lv-warn" : "";
    rows.push(nrow("Memory", `<b>${mem.used_gib != null ? mem.used_gib.toFixed(1) : "–"} / ${mem.total_gib ?? "–"} GB</b>` +
      `<span>${mem.free_pct ?? "–"}% free</span><span class="${pcls}" title="macOS memory pressure">${mem.pressure || ""}</span>`,
      `wired ${mem.wired_gib} · compressed ${mem.compressed_gib} · cached ${mem.cached_gib} GB`,
      `swap ${mem.swap_used_gib ?? 0} GB` + (swapping ? ` · <span class="lv-warn">swapping in ${mem.swap_in_mbs} / out ${mem.swap_out_mbs} MB/s</span>` : "")));
    if (th.soc_avg_c != null || th.pressure) {
      const p = th.pressure;
      rows.push(nrow("Thermal", th.soc_avg_c != null ? `<b class="${lv(th.soc_max_c, 85, 95)}">${th.soc_avg_c} °C</b><span>hottest ${th.soc_max_c} °C</span>` : `<b>${p}</b>`,
        [th.ssd_c != null ? `SSD ${th.ssd_c} °C` : "", th.battery_c != null ? `battery ${th.battery_c} °C` : "",
          p ? `pressure <span class="${p === "nominal" ? "" : p === "moderate" ? "lv-warn" : "lv-bad"}">${p}</span>` : ""].filter(Boolean).join(" · ")));
    }
    if (eng.status && eng.status !== "stopped") {
      rows.push(nrow("Model", `<b>${esc(eng.title || "–")}</b><span>${eng.status}</span>`,
        [pr.pid ? `pid ${pr.pid}` : "", pr.footprint_gib != null ? `${pr.footprint_gib} GB footprint` : "",
          pr.cpu_pct != null ? `CPU ${pr.cpu_pct}%` : "", eng.ctx ? `context ${fmtCtx(eng.ctx)}` : "",
          eng.load_seconds ? `loaded in ${eng.load_seconds} s` : ""].filter(Boolean).join(" · "),
        eng.adapter ? `adapter ${esc(eng.adapter)}` : ""));
    } else rows.push(nrow("Model", "<b>not loaded</b>"));
    if (gen.active) {
      rows.push(nrow("Reply", `<b>${gen.tps ?? "–"} tok/s</b>${spark(nerdHist.tps)}`,
        `${fmtInt(gen.tokens)} tokens${gen.reasoning ? ` (≈${fmtInt(gen.reasoning)} thinking)` : ""} · ${gen.elapsed_s}s` +
        (gen.ttft_s != null ? ` · first token ${gen.ttft_s}s` : " · reading the prompt…")));
    } else if (gen.last) {
      const L = gen.last;
      rows.push(nrow("Last reply", `<b>${L.tps ?? "–"} tok/s</b><span>${fmtInt(L.completion_tokens)} tokens</span>`,
        [L.prompt_tokens ? `prompt ${fmtInt(L.prompt_tokens)}` : "", L.ttft_s != null ? `first token ${L.ttft_s}s` : "",
          L.elapsed_s != null ? `${L.elapsed_s}s total` : "", L.finish ? `ended: ${L.finish === "length" ? "token limit" : L.finish}` : ""].filter(Boolean).join(" · ")));
    }
    el.nerdsBody.innerHTML = rows.join("");
  }
  $("#nerdBtn").onclick = () => setNerds(!settings.nerds);
  el.nerds.addEventListener("click", (e) => { if (e.target.closest("[data-pop]")) popOutMemory(); });
  $("#nerdsClose").onclick = () => setNerds(false);

  // ------------------------------------------------------------------ global keys + clicks
  document.addEventListener("keydown", (e) => {
    const mod = e.metaKey || e.ctrlKey, k = e.key.toLowerCase();
    if (mod && e.shiftKey && k === "o") { e.preventDefault(); newChat(); }
    else if (mod && e.altKey && e.code === "KeyN") { e.preventDefault(); setNerds(!settings.nerds); }
    else if (mod && e.altKey && e.code === "KeyM") { e.preventDefault(); popOutMemory(); }
    else if (mod && !e.shiftKey && k === "k") { e.preventDefault(); setSidebar(true); el.search.focus(); el.search.select(); }
    else if (e.key === "Escape") {
      if (!el.panel.hidden) closePanel();
      else if (!el.effortMenu.hidden) el.effortMenu.hidden = true;
      else if (busy) stop();
    } else if (!mod && !e.altKey && e.key.length === 1 && document.activeElement === document.body) {
      el.input.focus();   // start typing anywhere
    }
  });
  document.addEventListener("click", (e) => {
    if (!el.panel.hidden && !el.panel.contains(e.target) && !e.target.closest("#engineBtn")) closePanel();
    if (!el.effortMenu.hidden && !e.target.closest(".effort")) el.effortMenu.hidden = true;
  });
  $("#newChat").onclick = newChat;
  window.addEventListener("hashchange", () => {
    const id = location.hash.slice(1);
    if (id && (!chat || chat.id !== id)) openChat(id);
  });
  window.addEventListener("resize", autosize);
  document.addEventListener("visibilitychange", () => { if (!document.hidden) { refreshMemory(); pollLoop(); if (settings.nerds) pollNerds(); } });

  // hooks for the native macOS app
  window.glimmer = { newChat, stop, focus: () => el.input.focus(), openSettings: () => $("#openSettings").click(),
    toggleStats: () => setNerds(!settings.nerds), popOutMemory };

  // ------------------------------------------------------------------ boot
  async function init() {
    applyTheme();
    greet();
    renderEffort();
    renderSuggestions();
    const sb = localStorage.getItem("glimmer.sidebar");
    setSidebar(sb ? sb === "1" && innerWidth > 820 : innerWidth > 820, false);
    try { await refreshState(); } catch (err) { setEngine({ status: "error", error: err.message }); }
    await loadChats();
    const id = location.hash.slice(1);
    if (id) await openChat(id); else renderAll();
    updateSend();
    pollLoop();
    refreshMemory();
    setInterval(refreshMemory, 5000);
    if (settings.nerds) setNerds(true);
    el.input.focus();
  }
  init();
})();
