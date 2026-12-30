/* Agent Harness Studio — Frontend ES Module (DeepSeek Harness UX) */

const state = {
  appRoot: "",
  activeWorkspaceId: null,
  activeThreadId: null,
  threads: [],
  workspaces: [],
  settings: null,
  snapshot: null,
  slashCommands: [],
  selectedMode: "chat",
  permissionMode: "ask_dangerous",
  attachments: [],
  plugins: [],
  termHistory: [],
  termHistoryIdx: -1,
  termWs: null,
  running: false,
  eventSource: null,
  events: [],
  skills: [],
  selectedSkillCat: "All",
  acItems: [],
  acIndex: 0,
  acTriggerStart: -1,
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function esc(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderMarkdown(raw) {
  const src = String(raw || "").replace(/\r\n/g, "\n");
  const codeBlocks = [];
  let text = src.replace(/```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
    const idx = codeBlocks.length;
    const cleanCode = code.replace(/\n$/, "");
    codeBlocks.push(
      `<div class="md-code-block"><div class="md-code-head"><span>${esc(lang || "text")}</span><button type="button" class="md-copy-btn" data-copy-code>Copy</button></div><pre><code>${esc(cleanCode)}</code></pre></div>`
    );
    return `\u0000CB_${idx}\u0000`;
  });

  const inlineCodes = [];
  text = text.replace(/`([^`\n]+)`/g, (_, code) => {
    const idx = inlineCodes.length;
    inlineCodes.push(`<code>${esc(code)}</code>`);
    return `\u0000IC_${idx}\u0000`;
  });

  const fmtInline = (line) => {
    let s = esc(line);
    s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, (_, label, url) => {
      return `<a href="${esc(url)}" target="_blank" rel="noopener noreferrer">${label}</a>`;
    });
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");
    return s.replace(/\u0000IC_(\d+)\u0000/g, (_, i) => inlineCodes[Number(i)] || "");
  };

  const lines = text.split("\n");
  const out = [];
  let listTag = null;
  const closeList = () => {
    if (listTag) {
      out.push(`</${listTag}>`);
      listTag = null;
    }
  };

  for (const ln of lines) {
    const trimmed = ln.trim();
    const cbMatch = trimmed.match(/^\u0000CB_(\d+)\u0000$/);
    if (cbMatch) {
      closeList();
      out.push(codeBlocks[Number(cbMatch[1])] || "");
      continue;
    }
    const hMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
    if (hMatch) {
      closeList();
      const lvl = hMatch[1].length;
      out.push(`<h${lvl}>${fmtInline(hMatch[2])}</h${lvl}>`);
      continue;
    }
    if (trimmed.startsWith("> ")) {
      closeList();
      out.push(`<blockquote>${fmtInline(trimmed.slice(2))}</blockquote>`);
      continue;
    }
    const ulMatch = trimmed.match(/^[-*]\s+(.+)$/);
    if (ulMatch) {
      if (listTag !== "ul") {
        closeList();
        listTag = "ul";
        out.push("<ul>");
      }
      out.push(`<li>${fmtInline(ulMatch[1])}</li>`);
      continue;
    }
    const olMatch = trimmed.match(/^\d+\.\s+(.+)$/);
    if (olMatch) {
      if (listTag !== "ol") {
        closeList();
        listTag = "ol";
        out.push("<ol>");
      }
      out.push(`<li>${fmtInline(olMatch[1])}</li>`);
      continue;
    }
    closeList();
    if (!trimmed) continue;
    out.push(`<p>${fmtInline(ln)}</p>`);
  }
  closeList();
  return out.join("").replace(/\u0000CB_(\d+)\u0000/g, (_, i) => codeBlocks[Number(i)] || "");
}

function toast(msg, ms = 2800) {
  const el = $("#toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(toast._timer);
  toast._timer = setTimeout(() => el.classList.add("hidden"), ms);
}

async function api(url, options = {}) {
  const res = await fetch(url, {
    headers: { "content-type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Lỗi HTTP ${res.status}`);
  }
  return data;
}

/* ==================== INITIALIZATION ==================== */
async function init() {
  initTheme();
  initColumnResizers();
  bindEvents();
  await loadState();
  await loadSkills();
  if (state.activeWorkspaceId) {
    await refreshSnapshot();
    await loadThreads();
  }
  await replayExistingEvents();
  if (!state.events.length && state.activeWorkspaceId) {
    await loadWorkspaceChat();
  }
  checkForUpdates();
  connectSSE();
}

async function loadThreads(query = "") {
  if (!state.activeWorkspaceId) return;
  try {
    const data = await api(
      `/api/workspaces/${state.activeWorkspaceId}/threads?q=${encodeURIComponent(query)}`
    );
    state.threads = data.threads || [];
    if (!state.activeThreadId && state.threads.length) {
      state.activeThreadId = state.threads[0].id;
    }
    renderThreads();
  } catch {
    /* ignore */
  }
}

function renderThreads() {
  const host = $("#thread-list");
  if (!host) return;
  if (!state.threads.length) {
    host.innerHTML = `<div class="empty-note" style="padding:4px 2px">Chưa có cuộc trò chuyện.</div>`;
    return;
  }
  host.innerHTML = state.threads
    .map(
      (t) => `
      <div class="thread-item ${t.id === state.activeThreadId ? "active" : ""}" data-thread-id="${esc(t.id)}" role="option" aria-selected="${t.id === state.activeThreadId}">
        <span class="thread-title" title="${esc(t.title)}">${esc(t.title)}</span>
        <button type="button" class="thread-del" data-del-thread="${esc(t.id)}" title="Xoá hội thoại">✕</button>
      </div>`
    )
    .join("");
}

async function selectThread(tid) {
  if (!state.activeWorkspaceId || !tid) return;
  state.activeThreadId = tid;
  renderThreads();
  try {
    const data = await api(`/api/workspaces/${state.activeWorkspaceId}/threads/${encodeURIComponent(tid)}`);
    state.events = data.events || [];
    renderAllEvents();
  } catch (err) {
    toast(err.message);
  }
}

async function createNewThread() {
  if (!state.activeWorkspaceId) return;
  try {
    const res = await api(`/api/workspaces/${state.activeWorkspaceId}/threads`, {
      method: "POST",
      body: JSON.stringify({ title: "Cuộc trò chuyện mới" }),
    });
    state.activeThreadId = res.thread?.id || null;
    state.events = [];
    renderAllEvents();
    await loadThreads($("#thread-search")?.value || "");
    switchView("studio");
    $("#composer-input").focus();
  } catch (err) {
    toast(err.message);
  }
}

async function rewindTurn(turnIndex = null) {
  if (!state.activeWorkspaceId || !state.activeThreadId) {
    toast("Chưa có lượt chat nào để hoàn tác.");
    return;
  }
  if (state.running) {
    toast("Không thể hoàn tác khi tác vụ đang chạy.");
    return;
  }
  try {
    const res = await api(
      `/api/workspaces/${state.activeWorkspaceId}/threads/${encodeURIComponent(state.activeThreadId)}/rewind`,
      {
        method: "POST",
        body: JSON.stringify({ turn_index: turnIndex }),
      }
    );
    state.events = res.events || [];
    renderAllEvents();
    await refreshSnapshot();
    await loadThreads($("#thread-search")?.value || "");
    const count = (res.restored_files || []).length;
    toast(`Đã hoàn tác về trước lượt #${res.rewound_to_turn} (${count} tệp được khôi phục).`);
  } catch (err) {
    toast(err.message, 3500);
  }
}

async function loadWorkspaceChat() {
  if (!state.activeWorkspaceId) return;
  try {
    const data = await api(`/api/workspaces/${state.activeWorkspaceId}/chat`);
    if (data.thread_id) state.activeThreadId = data.thread_id;
    if (Array.isArray(data.events) && data.events.length > 0) {
      state.events = data.events;
      renderAllEvents();
    } else if (!state.running) {
      state.events = [];
      renderAllEvents();
    }
    renderThreads();
  } catch {
    /* ignore */
  }
}

let desktopUpdatePhase = "idle"; // idle | available | downloading | downloaded
let desktopUpdateVersion = "";

async function checkForUpdates() {
  const pill = $("#update-pill");
  if (window.harnessDesktop?.onUpdateStatus && pill) {
    window.harnessDesktop.onUpdateStatus((info) => {
      if (!info || !info.status) return;
      if (info.status === "available" && info.version) {
        desktopUpdatePhase = "available";
        desktopUpdateVersion = info.version;
        pill.href = "#";
        pill.textContent = `Tải bản mới v${info.version} ↓`;
        pill.classList.remove("hidden");
      } else if (info.status === "downloading") {
        desktopUpdatePhase = "downloading";
        pill.href = "#";
        pill.textContent = `Đang tải v${desktopUpdateVersion} (${info.percent || 0}%)...`;
        pill.classList.remove("hidden");
      } else if (info.status === "downloaded") {
        desktopUpdatePhase = "downloaded";
        const ver = info.version || desktopUpdateVersion;
        pill.href = "#";
        pill.textContent = `Cài đặt & khởi động lại v${ver}`;
        pill.classList.remove("hidden");
      }
    });
    if (!pill.dataset.updaterBound) {
      pill.dataset.updaterBound = "1";
      pill.addEventListener("click", (e) => {
        if (desktopUpdatePhase === "available") {
          e.preventDefault();
          desktopUpdatePhase = "downloading";
          pill.textContent = `Đang tải v${desktopUpdateVersion}...`;
          window.harnessDesktop.downloadUpdate();
        } else if (desktopUpdatePhase === "downloading") {
          e.preventDefault();
        } else if (desktopUpdatePhase === "downloaded") {
          e.preventDefault();
          window.harnessDesktop.installUpdate();
        }
      });
    }
  }
  try {
    const res = await api("/api/updates/check");
    if (pill && res.update_available && res.release_url && desktopUpdatePhase === "idle") {
      pill.href = res.release_url;
      pill.textContent = `Có bản mới v${res.latest_version} →`;
      pill.classList.remove("hidden");
    }
  } catch {
    /* ignore */
  }
}

function initColumnResizers() {
  const shell = $("#app-shell");
  if (!shell) return;
  const savedLeft = Number(localStorage.getItem("caltra_sidebar_w") || 0);
  const savedRight = Number(localStorage.getItem("caltra_inspector_w") || 0);
  if (savedLeft >= 200 && savedLeft <= 420) shell.style.setProperty("--sidebar-w", `${savedLeft}px`);
  if (savedRight >= 260 && savedRight <= 560) shell.style.setProperty("--inspector-w", `${savedRight}px`);

  const bindDrag = (handle, side) => {
    if (!handle) return;
    handle.addEventListener("pointerdown", (e) => {
      e.preventDefault();
      handle.classList.add("dragging");
      const onMove = (ev) => {
        if (side === "left") {
          const w = Math.max(200, Math.min(420, ev.clientX));
          shell.style.setProperty("--sidebar-w", `${w}px`);
          localStorage.setItem("caltra_sidebar_w", String(w));
        } else {
          const w = Math.max(260, Math.min(560, window.innerWidth - ev.clientX));
          shell.style.setProperty("--inspector-w", `${w}px`);
          localStorage.setItem("caltra_inspector_w", String(w));
        }
      };
      const onUp = () => {
        handle.classList.remove("dragging");
        window.removeEventListener("pointermove", onMove);
        window.removeEventListener("pointerup", onUp);
      };
      window.addEventListener("pointermove", onMove);
      window.addEventListener("pointerup", onUp);
    });
  };
  bindDrag($("#resizer-left"), "left");
  bindDrag($("#resizer-right"), "right");
}

function applyThemePref(pref) {
  localStorage.setItem("harness_theme_pref", pref);
  const sysDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  const effective = pref === "system" ? (sysDark ? "dark" : "light") : pref;
  document.documentElement.dataset.theme = effective;
  $$("[data-theme-pref]").forEach((b) => b.classList.toggle("active", b.dataset.themePref === pref));
}

function initTheme() {
  const saved = localStorage.getItem("harness_theme_pref") || localStorage.getItem("harness_theme") || "system";
  applyThemePref(saved);
  if (window.matchMedia) {
    window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
      if ((localStorage.getItem("harness_theme_pref") || "system") === "system") {
        applyThemePref("system");
      }
    });
  }
}

function toggleTheme() {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  applyThemePref(next);
}

async function loadState() {
  const data = await api("/api/state");
  state.appRoot = data.app_root;
  state.activeWorkspaceId = data.active_workspace_id;
  state.workspaces = data.workspaces;
  state.settings = data.settings;
  state.slashCommands = data.slash_commands || [];
  state.permissionMode = data.permission_mode || "ask_dangerous";
  if ($("#opt-permission")) $("#opt-permission").value = state.permissionMode;
  setRunningState(Boolean(data.run_status?.running), data.run_status?.mode);
  renderWorkspaces();
  renderSidebarProvider();
}

async function refreshSnapshot() {
  if (!state.activeWorkspaceId) return;
  try {
    const snap = await api(`/api/workspaces/${state.activeWorkspaceId}/snapshot`);
    state.snapshot = snap;
    renderTopbar();
    renderInspector();
    renderRules();
    renderLogsList();
    if ($("#term-cwd")) $("#term-cwd").textContent = snap.workspace?.path || "-";
    loadPlugins();
    refreshDiff();
    loadSchedules();
  } catch (err) {
    toast(`Không đọc được workspace: ${err.message}`);
  }
}

async function refreshDiff() {
  if (!state.activeWorkspaceId) return;
  try {
    const diff = await api(`/api/workspaces/${state.activeWorkspaceId}/diff`);
    renderDiff(diff);
  } catch {
    /* ignore */
  }
}

function renderDiff(diff) {
  const summaryEl = $("#diff-summary");
  const listEl = $("#diff-files-list");
  if (!summaryEl || !listEl) return;
  if (!diff.has_git) {
    summaryEl.textContent = "Chưa khởi tạo Git";
    listEl.innerHTML = `<div class="empty-note">Workspace chưa có repo Git hoặc chưa có thay đổi.</div>`;
    return;
  }
  const s = diff.summary || { files: 0, added: 0, removed: 0 };
  summaryEl.textContent = `${diff.branch || "HEAD"} · ${s.files} tệp (+${s.added} / -${s.removed})`;
  if (!diff.files || !diff.files.length) {
    listEl.innerHTML = `<div class="empty-note">Working tree sạch (không có thay đổi so với HEAD).</div>`;
    return;
  }
  listEl.innerHTML = diff.files
    .map((f) => {
      const hunks = Array.isArray(f.hunks) ? f.hunks : [];
      const bodyHtml = hunks.length
        ? hunks
            .map((h) => {
              const hunkLines = (h.lines || [])
                .map((ln) => {
                  let cls = "ctx";
                  if (ln.startsWith("@@")) cls = "hunk";
                  else if (ln.startsWith("+") && !ln.startsWith("+++")) cls = "add";
                  else if (ln.startsWith("-") && !ln.startsWith("---")) cls = "del";
                  return `<div class="diff-line ${cls}">${esc(ln)}</div>`;
                })
                .join("");
              const actionBar =
                f.status !== "??"
                  ? `<span class="diff-hunk-actions"><button type="button" class="text-action" data-hunk-action="stage" data-hunk-path="${esc(f.path)}" data-hunk-idx="${h.index}">Chấp nhận</button><button type="button" class="text-action" data-hunk-action="discard" data-hunk-path="${esc(f.path)}" data-hunk-idx="${h.index}">Bỏ</button></span>`
                  : "";
              return `<div class="diff-hunk-block"><div class="diff-hunk-head"><span class="mono-sm">Hunk #${h.index + 1} (+${h.added}/-${h.removed})</span>${actionBar}</div><div class="diff-patch">${hunkLines}</div></div>`;
            })
            .join("")
        : `<div class="diff-patch">${String(f.patch || "")
            .split("\n")
            .map((ln) => {
              let cls = "ctx";
              if (ln.startsWith("@@")) cls = "hunk";
              else if (ln.startsWith("+") && !ln.startsWith("+++")) cls = "add";
              else if (ln.startsWith("-") && !ln.startsWith("---")) cls = "del";
              return `<div class="diff-line ${cls}">${esc(ln)}</div>`;
            })
            .join("")}</div>`;
      return `
        <details class="diff-file-card" open>
          <summary>
            <span><span class="badge neutral">${esc(f.status)}</span> ${esc(f.path)}</span>
            <span><span class="diff-stat-add">+${f.added}</span><span class="diff-stat-del">-${f.removed}</span></span>
          </summary>
          ${bodyHtml}
        </details>`;
    })
    .join("");
}

async function loadSchedules() {
  const host = $("#env-schedule-list");
  if (!host) return;
  try {
    const jobs = await api("/api/schedules");
    host.innerHTML = jobs.length
      ? jobs
          .map(
            (j) => `
          <div class="mem-item">
            <div class="mem-item-text">
              <span class="badge ${j.enabled ? "passing" : "neutral"}">${j.interval_minutes}m · ${esc(j.last_status)}</span>
              <div>${esc(j.prompt)}</div>
            </div>
            <div style="display:flex;gap:4px;">
              <button type="button" class="text-action" data-toggle-sched="${esc(j.id)}">${j.enabled ? "Tạm dừng" : "Bật"}</button>
              <button type="button" class="text-action" data-del-sched="${esc(j.id)}">✕</button>
            </div>
          </div>`
          )
          .join("")
      : `<div class="empty-note">Chưa có tác vụ định kỳ nào.</div>`;
  } catch {
    /* ignore */
  }
}

function ansiToHtml(raw) {
  let s = esc(raw);
  s = s.replace(/\x1b\[1m/g, '<span class="ansi-bold">');
  s = s.replace(/\x1b\[(31|91)m/g, '<span class="ansi-red">');
  s = s.replace(/\x1b\[(32|92)m/g, '<span class="ansi-green">');
  s = s.replace(/\x1b\[(33|93)m/g, '<span class="ansi-yellow">');
  s = s.replace(/\x1b\[(34|36|94|96)m/g, '<span class="ansi-blue">');
  s = s.replace(/\x1b\[0?m/g, "</span>");
  s = s.replace(/\x1b\[[0-9;?]*[A-Za-z]/g, "");
  return s;
}

function appendTerminalChunk(out, chunk) {
  let text = String(chunk || "");
  if (text.includes("\x1b[2J") || text.includes("\x1b[H\x1b[J")) {
    out.innerHTML = "";
    text = text.replace(/\x1b\[(?:2J|H\x1b\[J)/g, "");
  }
  const parts = text.split("\n");
  for (let i = 0; i < parts.length; i++) {
    let seg = parts[i];
    if (seg.includes("\r")) {
      const sub = seg.split("\r");
      seg = sub[sub.length - 1];
      const prev = out.lastElementChild;
      if (prev && prev.classList.contains("term-entry-out")) {
        prev.innerHTML = ansiToHtml(seg);
        continue;
      }
    }
    if (!seg && i === parts.length - 1) continue;
    const lineEl = document.createElement("div");
    lineEl.className = "term-entry-out";
    lineEl.innerHTML = ansiToHtml(seg);
    out.appendChild(lineEl);
  }
  out.scrollTop = out.scrollHeight;
}

function connectTerminalWs() {
  if (!state.activeWorkspaceId) return;
  if (state.termWs) {
    try {
      state.termWs.close();
    } catch {
      /* ignore */
    }
    state.termWs = null;
  }
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${proto}//${location.host}/ws/workspaces/${encodeURIComponent(state.activeWorkspaceId)}/terminal`;
  const dot = $("#term-ws-status");
  try {
    const ws = new WebSocket(wsUrl);
    state.termWs = ws;
    ws.onopen = () => {
      dot?.classList.remove("warn", "offline");
      dot?.classList.add("online");
      const out = $("#term-output");
      const cols = out ? Math.max(40, Math.floor(out.clientWidth / 7.5)) : 100;
      const rows = out ? Math.max(12, Math.floor(out.clientHeight / 18)) : 28;
      ws.send(JSON.stringify({ type: "resize", cols, rows }));
    };
    ws.onmessage = (evt) => {
      const msg = JSON.parse(evt.data);
      const out = $("#term-output");
      if (!out) return;
      if (msg.type === "ready") {
        if ($("#term-cwd") && msg.cwd) {
          const modeTag = msg.mode === "pty" ? "PTY" : "Pipe";
          $("#term-cwd").textContent = `${msg.cwd} (${modeTag})`;
        }
      } else if (msg.type === "output") {
        appendTerminalChunk(out, msg.data || "");
      }
    };
    ws.onclose = () => {
      dot?.classList.remove("online");
      dot?.classList.add("warn");
      if (state.termWs === ws) state.termWs = null;
    };
  } catch {
    dot?.classList.remove("online");
    dot?.classList.add("warn");
  }
}

async function execTerminal(rawCmd) {
  const cmd = String(rawCmd || "").trim();
  if (!cmd || !state.activeWorkspaceId) return;
  const out = $("#term-output");
  if (state.termWs && state.termWs.readyState === WebSocket.OPEN) {
    const hdr = document.createElement("div");
    hdr.className = "term-entry-cmd";
    hdr.textContent = `$ ${cmd}`;
    out.appendChild(hdr);
    out.scrollTop = out.scrollHeight;
    state.termWs.send(JSON.stringify({ type: "input", command: cmd }));
    state.termHistory.push(cmd);
    state.termHistoryIdx = state.termHistory.length;
    setTimeout(refreshDiff, 350);
    return;
  }
  try {
    const res = await api(`/api/workspaces/${state.activeWorkspaceId}/terminal/exec`, {
      method: "POST",
      body: JSON.stringify({ command: cmd }),
    });
    const entry = document.createElement("div");
    entry.className = "term-entry";
    const errCls = res.exit_code !== 0 ? " err" : "";
    entry.innerHTML = `
      <div><span class="term-entry-cmd">$ ${esc(cmd)}</span><span class="term-entry-meta">exit ${res.exit_code} · ${res.duration_ms}ms</span></div>
      <div class="term-entry-out${errCls}">${esc(res.output || "(không có output)")}</div>`;
    out.appendChild(entry);
    out.scrollTop = out.scrollHeight;
    state.termHistory.push(cmd);
    state.termHistoryIdx = state.termHistory.length;
    refreshDiff();
    loadSchedules();
  } catch (err) {
    toast(err.message, 3500);
  }
}

async function loadPlugins() {
  if (!state.activeWorkspaceId) return;
  try {
    const data = await api(`/api/workspaces/${state.activeWorkspaceId}/plugins`);
    state.plugins = data.plugins || [];
    renderPlugins();
  } catch {
    /* ignore */
  }
}

function renderPlugins() {
  const host = $("#plugins-grid");
  if (!host) return;
  if (!state.plugins.length) {
    host.innerHTML = `<div class="empty-note">Chưa có plugin nào.</div>`;
    return;
  }
  host.innerHTML = state.plugins
    .map(
      (p) => `
      <div class="plugin-card">
        <div class="plugin-card-head">
          <div>
            <div class="plugin-card-title">${esc(p.name)}</div>
            <code>${esc(p.id)}</code>
          </div>
          <label class="switch" title="${p.enabled ? "Tắt plugin" : "Bật plugin"}">
            <input type="checkbox" data-toggle-plugin="${esc(p.id)}" ${p.enabled ? "checked" : ""} />
            <span class="switch-slider"></span>
          </label>
        </div>
        <div class="plugin-card-desc">${esc(p.description)}</div>
        <div class="plugin-card-foot">
          <span>${p.builtin ? "Tích hợp sẵn" : "Tùy chỉnh"}${p.tools?.length ? ` · ${p.tools.length} tool` : ""}</span>
          ${p.builtin ? "" : `<button type="button" class="text-action" style="color:var(--state-error)" data-del-plugin="${esc(p.id)}">Xoá</button>`}
        </div>
      </div>`
    )
    .join("");
}

async function loadSkills(query = "") {
  try {
    const data = await api(`/api/skills?q=${encodeURIComponent(query)}`);
    state.skills = data.skills || [];
    $("#nav-skills-count").textContent = String(data.total ?? state.skills.length);
    renderSkills();
  } catch {
    /* ignore */
  }
}

async function replayExistingEvents() {
  try {
    const data = await api("/api/runs/events");
    if (Array.isArray(data.events) && data.events.length > 0) {
      state.events = data.events;
      renderAllEvents();
    }
  } catch {
    /* ignore */
  }
}

/* ==================== SSE REAL-TIME STREAM ==================== */
function connectSSE() {
  if (state.eventSource) state.eventSource.close();
  const es = new EventSource("/api/runs/stream");
  state.eventSource = es;

  es.addEventListener("hello", () => {
    $("#conn-dot").classList.add("online");
  });

  es.addEventListener("harness", (evt) => {
    const envelope = JSON.parse(evt.data);
    handleIncomingEvent(envelope);
  });

  es.onerror = () => {
    $("#conn-dot").classList.remove("online");
  };
}

function handleIncomingEvent(envelope) {
  const { event, data } = envelope;

  if (event === "assistant_delta") {
    $("#studio-stage").classList.remove("is-hero");
    $("#btn-clear-timeline").classList.remove("hidden");
    const feed = $("#timeline-feed");
    let turn = $("#streaming-assistant-turn");
    if (!turn) {
      state._streamBuffer = "";
      turn = document.createElement("div");
      turn.id = "streaming-assistant-turn";
      turn.className = "chat-turn is-assistant";
      turn.innerHTML = `<div class="chat-bubble is-streaming"></div>`;
      feed.appendChild(turn);
    }
    state._streamBuffer = (state._streamBuffer || "") + (data.delta || "");
    const bubble = turn.querySelector(".chat-bubble");
    if (bubble) bubble.textContent = state._streamBuffer;
    const scroll = $("#timeline-scroll");
    scroll.scrollTop = scroll.scrollHeight;
    return;
  }

  if (event === "approval_resolved" || event === "question_resolved") {
    const card = document.querySelector(`.gate-card[data-gate-id="${CSS.escape(data.id || "")}"]`);
    if (card) markGateCardResolved(card, data.decision || data.answer || "Đã xác nhận");
    return;
  }

  state.events.push(envelope);

  if (event === "run_started") {
    setRunningState(true, data.mode);
    $("#studio-stage").classList.remove("is-hero");
    $("#btn-clear-timeline").classList.remove("hidden");
    if (data.workspace_id && data.workspace_id !== state.activeWorkspaceId) {
      state.activeWorkspaceId = data.workspace_id;
      loadState();
    }
  } else if (event === "assistant_reply" || event === "run_error" || event === "run_stopped") {
    $("#streaming-assistant-turn")?.remove();
    state._streamBuffer = "";
    if (event === "run_error" || event === "run_stopped") {
      setRunningState(false, null);
      refreshSnapshot();
    }
  } else if (event === "run_complete") {
    setRunningState(false, null);
    if (data.thread_id) state.activeThreadId = data.thread_id;
    refreshSnapshot();
    if (data.mode === "chat") loadThreads($("#thread-search")?.value || "");
  } else if (event === "thinking_delta") {
    return;
  } else if (event === "memory_saved") {
    const cnt = (data.entries || []).length;
    if (cnt) toast(`Đã ghi nhớ ${cnt} quy ước mới cho phiên sau.`);
    refreshSnapshot();
    return;
  } else if (event === "budget_exceeded") {
    toast("Đã chạm trần ngân sách phiên (cost/token cap).");
  } else if (event === "phase_complete" || event === "sprint_passed" || event === "sprint_rejected" || event === "tool_call") {
    if (event === "tool_call") {
      if ($("#ipane-diff")?.classList.contains("active")) refreshDiff();
    } else {
      refreshSnapshot();
    }
  }

  appendEventNode(envelope);
  const scroll = $("#timeline-scroll");
  scroll.scrollTop = scroll.scrollHeight;
}

function markGateCardResolved(card, summaryText) {
  card.classList.add("resolved");
  card.querySelectorAll("button, input").forEach((el) => (el.disabled = true));
  if (!card.querySelector(".gate-resolved-note")) {
    const note = document.createElement("div");
    note.className = "gate-resolved-note";
    note.textContent = `✓ Đã xử lý: ${summaryText}`;
    card.appendChild(note);
  }
}

function setRunningState(running, mode) {
  state.running = running;
  $("#run-badge").classList.toggle("hidden", !running);
  if (mode) $("#run-badge-text").textContent = `Đang chạy (${mode})`;
  $("#btn-stop-run").classList.toggle("hidden", !running);
  $("#btn-send-run").disabled = running;
}

/* ==================== RENDERING ==================== */
function renderWorkspaces() {
  const host = $("#workspace-list");
  if (!state.workspaces.length) {
    host.innerHTML = `<div class="empty-note">Chưa có workspace nào. Nhấn <strong>+ Thêm</strong> để chọn thư mục.</div>`;
    return;
  }
  host.innerHTML = state.workspaces
    .map(
      (ws) => `
      <div class="ws-item ${ws.id === state.activeWorkspaceId ? "active" : ""}" data-ws-id="${esc(ws.id)}" role="option" aria-selected="${ws.id === state.activeWorkspaceId}">
        <div class="ws-info">
          <div class="ws-name">${esc(ws.name)}</div>
          <div class="ws-sub">${esc(ws.path)}</div>
        </div>
        ${ws.exists ? "" : `<span class="ws-missing">Thiếu</span>`}
        <button class="ws-del" data-del-ws="${esc(ws.id)}" title="Gỡ khỏi danh sách (không xoá file trên đĩa)">✕</button>
      </div>`
    )
    .join("");
}

function renderSidebarProvider() {
  if (!state.settings) return;
  const gen = state.settings.roles?.generator || {};
  const keys = state.settings.api_keys || {};
  const activeKeyConfigured = Boolean(keys[gen.provider]?.configured);
  const dot = $("#conn-dot");
  dot.classList.remove("online", "warn", "offline");
  if (gen.provider === "ollama") {
    dot.classList.add("online");
    $("#sidebar-model-label").textContent = `${gen.provider} · ${gen.model}`;
  } else if (activeKeyConfigured) {
    dot.classList.add("online");
    $("#sidebar-model-label").textContent = `${gen.provider} · ${gen.model}`;
  } else {
    dot.classList.add("warn");
    $("#sidebar-model-label").textContent = `${gen.provider} · chưa đặt key`;
  }
}

function renderTopbar() {
  const ws = state.snapshot?.workspace;
  const label = state.snapshot?.project_name || ws?.name || "Chưa chọn workspace";
  $("#topbar-ws-name").textContent = label;
  $("#topbar-ws-path").textContent = ws?.path || "";
  const heroLabel = $("#hero-ws-label");
  if (heroLabel) heroLabel.textContent = ws ? ws.name : "Chọn workspace";
}

function renderAllEvents() {
  const feed = $("#timeline-feed");
  feed.innerHTML = "";
  const hasEvents = state.events.length > 0;
  $("#studio-stage").classList.toggle("is-hero", !hasEvents);
  $("#btn-clear-timeline").classList.toggle("hidden", !hasEvents);
  for (const env of state.events) appendEventNode(env);
  const scroll = $("#timeline-scroll");
  scroll.scrollTop = scroll.scrollHeight;
}

function appendEventNode(envelope) {
  const { event, data } = envelope;
  const feed = $("#timeline-feed");
  const el = document.createElement("div");

  if (event === "run_started") {
    if (data.mode === "chat") return;
    el.className = "ev-section-header";
    el.innerHTML = `<span>${esc(data.mode?.toUpperCase())} · ${esc(data.workspace_name)}</span><span class="ev-section-meta">${esc(data.goal || "")}</span>`;
  } else if (event === "user_turn") {
    el.className = "chat-turn is-user";
    const imgs = (data.attachments || [])
      .filter((a) => a.media_type?.startsWith("image/") && a.data_base64)
      .map((a) => `<img class="chat-attach-img" src="data:${esc(a.media_type)};base64,${a.data_base64}" alt="${esc(a.name)}" />`)
      .join("");
    const docs = (data.attachments || [])
      .filter((a) => !a.media_type?.startsWith("image/"))
      .map((a) => `<span class="badge neutral">${a.media_type === "application/pdf" ? "📑 " : "📎 "}${esc(a.name)}</span>`)
      .join(" ");
    const rewindBtn = data.turn_index
      ? `<button type="button" class="rewind-btn" data-rewind-turn="${esc(data.turn_index)}" title="Hoàn tác hội thoại và tệp về trước lượt #${esc(data.turn_index)}">↺ Hoàn tác lượt #${esc(data.turn_index)}</button>`
      : "";
    el.innerHTML = `<div class="chat-bubble">${esc(data.text || "(đính kèm tệp)")}${imgs ? `<div class="chat-attach-gallery">${imgs}</div>` : ""}${docs ? `<div class="chat-attach-gallery">${docs}</div>` : ""}</div>${rewindBtn ? `<div class="chat-user-foot">${rewindBtn}</div>` : ""}`;
  } else if (event === "assistant_reply") {
    el.className = "chat-turn is-assistant";
    el.innerHTML = `<div class="chat-bubble md-content">${renderMarkdown(data.text || "")}</div><div class="chat-meta">${Number(data.tokens_used || 0).toLocaleString()} tokens · ${esc(data.turns || 1)} lượt tool</div>`;
  } else if (event === "approval_required") {
    el.className = `gate-card${data.resolved ? " resolved" : ""}`;
    el.dataset.gateId = data.id || "";
    const disabled = data.resolved ? " disabled" : "";
    const resolvedText = data.cancelled ? "Đã huỷ" : (data.decision || "Đã phê duyệt");
    el.innerHTML = `
      <div class="gate-head">
        <span>Cần phê duyệt công cụ: <code>${esc(data.tool)}</code></span>
        <span class="badge failing">${esc(data.role)}</span>
      </div>
      <pre class="gate-args">${esc(JSON.stringify(data.arguments || {}, null, 2))}</pre>
      <div class="gate-actions">
        <button type="button" class="btn-primary" data-approve="${esc(data.id)}" data-decision="allow"${disabled}>Cho phép</button>
        <button type="button" class="btn-subtle" data-approve="${esc(data.id)}" data-decision="allow_session"${disabled}>Cho phép cả phiên</button>
        <button type="button" class="btn-danger" data-approve="${esc(data.id)}" data-decision="deny"${disabled}>Từ chối</button>
      </div>
      ${data.resolved ? `<div class="gate-resolved-note">✓ Đã xử lý: ${esc(resolvedText)}</div>` : ""}`;
  } else if (event === "user_question_required") {
    el.className = `gate-card is-question${data.resolved ? " resolved" : ""}`;
    el.dataset.gateId = data.id || "";
    const disabled = data.resolved ? " disabled" : "";
    const resolvedText = data.cancelled ? "Đã huỷ" : (data.answer || "Đã trả lời");
    const opts = (data.options || [])
      .map((opt) => `<button type="button" class="quick-chip" data-qopt="${esc(data.id)}" data-val="${esc(opt)}"${disabled}>${esc(opt)}</button>`)
      .join("");
    el.innerHTML = `
      <div class="gate-head">
        <span>Caltra cần bạn xác nhận</span>
        <span class="badge neutral">Hỏi đáp</span>
      </div>
      <div style="font-size:13px">${esc(data.question)}</div>
      ${opts ? `<div class="gate-options">${opts}</div>` : ""}
      <div class="gate-input-row">
        <input type="text" placeholder="Hoặc nhập câu trả lời của bạn..." data-qinput="${esc(data.id)}"${disabled} />
        <button type="button" class="btn-primary" data-qsend="${esc(data.id)}"${disabled}>Trả lời</button>
      </div>
      ${data.resolved ? `<div class="gate-resolved-note">✓ Đã xử lý: ${esc(resolvedText)}</div>` : ""}`;
  } else if (event === "phase_start") {
    el.className = "ev-section-header";
    el.innerHTML = `<span>Pha ${esc(String(data.phase).toUpperCase())}</span><span class="ev-section-meta">${esc(data.model || "")}</span>`;
  } else if (event === "phase_complete") {
    el.className = "ev-row";
    el.innerHTML = `<div class="ev-row-static"><span class="ev-icon">✓</span><span class="ev-title-inline">Hoàn tất ${esc(data.phase)}</span><span class="ev-dot-sep"></span><span class="ev-summary-inline">${Number(data.tokens || 0).toLocaleString()} tokens</span></div>`;
  } else if (event === "contract_negotiation") {
    el.className = "ev-row";
    el.innerHTML = `<div class="ev-row-static"><span class="ev-icon">◇</span><span class="ev-title-inline">Đàm phán hợp đồng</span><span class="ev-dot-sep"></span><span class="ev-summary-inline">Sprint #${esc(data.sprint)} · ${esc(data.feature_id)}</span></div>`;
  } else if (event === "sprint_start") {
    el.className = "ev-section-header";
    el.innerHTML = `<span>Sprint #${esc(data.sprint)} · ${esc(data.feature_id)}: ${esc(data.title)}</span><span class="ev-section-meta">Lần ${esc(data.attempt)}${data.negotiated ? " · Đã ký" : ""}${data.worktree ? " · Worktree" : ""}</span>`;
  } else if (event === "evaluation_start") {
    el.className = "ev-row";
    el.innerHTML = `<div class="ev-row-static"><span class="ev-icon">◎</span><span class="ev-title-inline">Kiểm toán Adversarial QA</span><span class="ev-dot-sep"></span><span class="ev-summary-inline">${esc(data.feature_id)} · ${esc(data.judges || 1)} giám khảo</span></div>`;
  } else if (event === "assistant_thinking") {
    el.className = "ev-row";
    const snippet = String(data.thinking || "").replace(/\s+/g, " ").slice(0, 72);
    el.innerHTML = `<details><summary><span class="ev-icon">◌</span><span class="ev-title-inline">Suy luận</span><span class="ev-dot-sep"></span><span class="ev-summary-inline">${esc(snippet)}</span></summary><div class="ev-row-body">${esc(data.thinking)}</div></details>`;
  } else if (event === "tool_call") {
    el.className = "ev-row";
    const preview = Object.entries(data.args || {})
      .map(([k, v]) => `${k}=${JSON.stringify(v).slice(0, 48)}`)
      .join(", ");
    el.innerHTML = `<details><summary><span class="ev-icon">›</span><span class="ev-title-inline">${esc(data.tool)}</span><span class="ev-dot-sep"></span><span class="ev-summary-inline">${esc(preview)}</span></summary><div class="ev-row-body">[${esc(data.role)}] ${esc(JSON.stringify(data.args || {}, null, 2))}</div></details>`;
  } else if (event === "hook_blocked") {
    el.className = "ev-card ev-fail";
    el.innerHTML = `<div class="ev-title"><span>Hook chặn công cụ ${esc(data.tool)}</span></div><div class="ev-row-body" style="padding-left:0">${esc(data.reason)}</div>`;
  } else if (event === "context_compacted") {
    el.className = "ev-row";
    el.innerHTML = `<div class="ev-row-static"><span class="ev-icon">≡</span><span class="ev-title-inline">Đã nén ngữ cảnh</span><span class="ev-dot-sep"></span><span class="ev-summary-inline">${esc(data.role)} · lần ${esc(data.compactions)}</span></div>`;
  } else if (event === "sprint_passed") {
    el.className = "ev-card ev-pass";
    el.innerHTML = `<div class="ev-title"><span class="badge passing">Đạt QA</span><span>${esc(data.feature_id)} · ${esc(data.score)}/10</span>${data.commit_sha ? `<span class="ev-section-meta">git ${esc(data.commit_sha)}</span>` : ""}</div>`;
  } else if (event === "sprint_rejected") {
    el.className = "ev-card ev-fail";
    const items = (data.defects || []).map((d) => `<li>${esc(d)}</li>`).join("");
    el.innerHTML = `<div class="ev-title"><span class="badge blocked">Chưa đạt QA</span><span>${esc(data.feature_id)} · ${esc(data.score)}/10 → ${esc(data.next_status)}</span></div>${items ? `<ul class="ev-defects">${items}</ul>` : ""}`;
  } else if (event === "run_complete") {
    if (data.mode === "chat") return;
    el.className = "ev-card ev-pass";
    const summary =
      data.mode === "run"
        ? `<span><strong>${esc(data.passing_features)}/${esc(data.total_features)}</strong> tính năng đạt</span><span><strong>${esc(data.sprints_executed)}</strong> ca Sprint</span><span><strong>${Number(data.total_tokens_used || 0).toLocaleString()}</strong> tokens</span><span><strong>$${Number(data.estimated_cost_usd || 0).toFixed(4)}</strong></span>`
        : `<span>Chế độ <strong>${esc(data.mode)}</strong> đã hoàn tất.</span>`;
    el.innerHTML = `<div class="ev-title"><span class="badge passing">Hoàn tất</span><span>${esc(data.project_name || "Phiên chạy xong")}</span></div><div class="ev-summary-metrics">${summary}</div>`;
  } else if (event === "run_error") {
    el.className = "ev-card ev-fail";
    el.innerHTML = `<div class="ev-title"><span class="badge blocked">Lỗi</span><span>${esc(data.message)}</span></div>`;
  } else if (event === "run_stopped") {
    el.className = "ev-card";
    el.innerHTML = `<div class="ev-title"><span class="badge failing">Đã dừng</span><span>${esc(data.message)}</span></div>`;
  } else {
    return;
  }

  feed.appendChild(el);
}

function renderInspector() {
  const s = state.snapshot;
  if (!s) return;

  // Features tab
  const c = s.counts || { total: 0, passing: 0 };
  const pct = c.total ? Math.round((c.passing / c.total) * 100) : 0;
  $("#feature-progress-summary").innerHTML = `
    <div class="progress-text"><span>Tiến độ tính năng</span><span>${c.passing}/${c.total} đạt (${pct}%)</span></div>
    <div class="progress-bar-track"><div class="progress-bar-fill" style="width:${pct}%"></div></div>`;

  const fHost = $("#feature-list");
  if (!s.features.length) {
    fHost.innerHTML = `<div class="empty-note">Chưa có feature list. Hãy chạy <strong>Full</strong> hoặc <strong>Kế hoạch</strong>.</div>`;
  } else {
    fHost.innerHTML = s.features
      .map(
        (f) => `
        <details class="feat-card">
          <summary>
            <div class="feat-top">
              <span class="feat-id">${esc(f.id)} · ${esc(f.complexity)}</span>
              <span class="badge ${esc(f.status)}">${esc(f.status)}</span>
            </div>
            <div class="feat-title">${esc(f.title)}</div>
          </summary>
          <div class="feat-detail">
            <div>${esc(f.description)}</div>
            <ul>${(f.acceptance_criteria || []).map((a) => `<li>${esc(a)}</li>`).join("")}</ul>
            <div>Số lần thử: <strong>${esc(f.attempts)}</strong>${f.commit_sha ? ` · Commit: <code>${esc(f.commit_sha)}</code>` : ""}</div>
            ${f.last_evaluator_feedback ? `<div class="feat-feedback">${esc(f.last_evaluator_feedback)}</div>` : ""}
          </div>
        </details>`
      )
      .join("");
  }

  // Env tab
  $("#env-ws-path").textContent = s.workspace?.path || "-";
  $("#env-rules-status").textContent = s.has_project_rules
    ? `Đã nạp ${s.rules?.length || 0} file quy tắc dự án.`
    : "Chưa có HARNESS.md hoặc .harness/rules/*.md.";
  $("#env-verify-cmd").textContent = s.verification_command || "(chưa thiết lập)";
  $("#env-git-log").textContent = s.git_log || "(chưa có commit)";
  const lspEl = $("#env-lsp-status");
  if (lspEl && s.lsp_servers) {
    lspEl.innerHTML = Object.entries(s.lsp_servers)
      .map(([lang, bin]) => `<span class="badge ${bin ? "passing" : "neutral"}">${esc(lang)}: ${bin ? "sẵn sàng" : "chưa cài"}</span>`)
      .join(" ");
  }
  const memListEl = $("#env-memory-list");
  if (memListEl) {
    const mems = s.memories || [];
    memListEl.innerHTML = mems.length
      ? mems
          .map(
            (m) => `
          <div class="mem-item">
            <div class="mem-item-text">
              <span class="badge neutral">${esc(m.scope)} · ${esc(m.category)}</span>
              <div>${esc(m.content)}</div>
            </div>
            <button type="button" class="text-action" data-del-memory="${esc(m.id)}" title="Xoá ghi nhớ">✕</button>
          </div>`
          )
          .join("")
      : `<div class="empty-note">Chưa có ghi nhớ dài hạn nào.</div>`;
  }
  $("#env-contract-json").textContent = s.sprint_contract
    ? JSON.stringify(s.sprint_contract, null, 2)
    : "(chưa ký hợp đồng)";

  // Files tab
  const fileHost = $("#file-list");
  fileHost.innerHTML = (s.files || [])
    .map(
      (f) =>
        `<button class="file-row" data-open-file="${esc(f.path)}"><span>${esc(f.path)}</span><span>${f.size} B</span></button>`
    )
    .join("") || `<div class="empty-note">Workspace đang trống.</div>`;

  // Telemetry tab
  const t = s.telemetry || {};
  $("#telemetry-cards").innerHTML = `
    <div class="metric-box"><span>Phiên chạy</span><strong>${t.sessions || 0}</strong></div>
    <div class="metric-box"><span>Ước tính chi phí</span><strong>$${Number(t.total_estimated_cost_usd || 0).toFixed(4)}</strong></div>
    <div class="metric-box"><span>Input / Output</span><strong>${((t.total_input_tokens || 0) + (t.total_output_tokens || 0)).toLocaleString()}</strong></div>
    <div class="metric-box"><span>Cache Hit</span><strong>${Number(t.cache_hit_ratio_pct || 0).toFixed(1)}%</strong></div>
    <div class="metric-box"><span>TTFT trung bình</span><strong>${Number(t.avg_ttft_ms || 0).toFixed(0)} ms</strong></div>
    <div class="metric-box"><span>Tốc độ (TPS)</span><strong>${Number(t.avg_tps || 0).toFixed(1)} tok/s</strong></div>`;

  $("#telemetry-list").innerHTML = (s.telemetry_entries || [])
    .slice()
    .reverse()
    .map(
      (e) =>
        `<div class="telem-row"><span><strong>${esc(e.role)}</strong> ${e.feature_id ? `(${esc(e.feature_id)})` : ""}</span><span class="mono-sm">${(e.input_tokens + e.output_tokens).toLocaleString()} tok</span></div>`
    )
    .join("");
}

function renderRules() {
  const host = $("#rules-grid");
  const rules = state.snapshot?.rules || [];
  if (!rules.length) {
    host.innerHTML = `<div class="empty-note">Workspace này chưa có quy tắc riêng. Nhấn <strong>+ Tạo quy tắc mới</strong> để thêm.</div>`;
    return;
  }
  host.innerHTML = rules
    .map(
      (r) => `
      <div class="rule-card">
        <div class="rule-card-head">
          <code>${esc(r.filename)}</code>
          ${
            r.editable
              ? `<div><button class="text-action" data-edit-rule="${esc(r.filename)}">Sửa</button><button class="text-action" style="color:var(--fail)" data-del-rule="${esc(r.filename)}">Xoá</button></div>`
              : `<span class="badge neutral">Chỉ đọc</span>`
          }
        </div>
        <p>${esc(r.content)}</p>
      </div>`
    )
    .join("");
}

function renderSkills() {
  const host = $("#skills-grid");
  const filtered = state.skills.filter(
    (sk) => state.selectedSkillCat === "All" || sk.category === state.selectedSkillCat
  );
  if (!filtered.length) {
    host.innerHTML = `<div class="empty-note">Không tìm thấy skill phù hợp.</div>`;
    return;
  }
  host.innerHTML = filtered
    .map(
      (sk) => `
      <div class="skill-card">
        <div class="skill-card-head">
          <strong>${esc(sk.name)}</strong>
          <span class="badge neutral">${esc(sk.category)}</span>
        </div>
        <p>${esc(sk.description || "Không có mô tả.")}</p>
      </div>`
    )
    .join("");
}

function renderLogsList() {
  const logs = state.snapshot?.logs || [];
  $("#nav-logs-count").textContent = String(logs.length);
  const host = $("#logs-list");
  if (!logs.length) {
    host.innerHTML = `<div class="empty-note">Chưa có file log phiên nào.</div>`;
    return;
  }
  host.innerHTML = logs
    .map(
      (l) => `<button class="log-item" data-open-log="${esc(l.name)}">${esc(l.name)}</button>`
    )
    .join("");
}

/* ==================== SETTINGS MODAL ==================== */
function openSettingsModal() {
  const s = state.settings;
  if (!s) return;
  for (const prov of ["anthropic", "gemini", "openai"]) {
    const info = s.api_keys?.[prov];
    $(`#status-key-${prov}`).textContent = info?.configured ? `Đã lưu (${info.masked})` : "Chưa đặt";
    $(`#key-${prov}`).value = "";
  }
  $("#url-ollama").value = s.ollama_base_url || "http://localhost:11434/v1";
  $("#url-openai").value = s.openai_base_url || "https://api.openai.com/v1";
  const secBadge = $("#secret-backend-badge");
  if (secBadge) {
    const labels = {
      "electron-keychain": "Mã hóa OS Keychain",
      "windows-dpapi": "Mã hóa Windows DPAPI",
      plaintext: "Lưu cục bộ (.harness)",
    };
    secBadge.textContent = labels[s.secret_storage_backend] || "Mã hóa cục bộ";
  }
  $("#openai-test-status")?.classList.add("hidden");
  $("#discovered-models")?.classList.add("hidden");

  const roleLabels = {
    planner: "Planner (Kiến trúc sư)",
    initializer: "Initializer (Khởi tạo)",
    generator: "Generator (Lập trình viên)",
    evaluator: "Evaluator (Giám khảo QA)",
  };
  $("#settings-roles-grid").innerHTML = ["planner", "initializer", "generator", "evaluator"]
    .map((role) => {
      const rc = s.roles[role];
      return `
      <div class="role-cfg-card">
        <strong>${roleLabels[role]}</strong>
        <label class="field"><span>Provider</span>
          <select data-role="${role}" data-field="provider">
            ${["anthropic", "gemini", "openai", "ollama"]
              .map((p) => `<option value="${p}" ${rc.provider === p ? "selected" : ""}>${p}</option>`)
              .join("")}
          </select>
        </label>
        <label class="field"><span>Model</span>
          <input type="text" data-role="${role}" data-field="model" value="${esc(rc.model)}" />
        </label>
        <label class="field"><span>Thinking Budget (tokens)</span>
          <input type="number" min="0" step="512" data-role="${role}" data-field="thinking_budget_tokens" value="${rc.thinking_budget_tokens || 0}" />
        </label>
      </div>`;
    })
    .join("");

  $("#tog-negotiate").checked = Boolean(s.harness?.negotiate_sprint_contracts);
  $("#tog-routing").checked = Boolean(s.harness?.enable_complexity_routing);
  $("#tog-browser").checked = Boolean(s.harness?.enable_browser_qa_tools);
  if ($("#tog-web-tools")) $("#tog-web-tools").checked = s.harness?.enable_web_tools !== false;
  $("#tog-rules").checked = Boolean(s.harness?.load_project_rules_md);
  $("#tog-git").checked = Boolean(s.harness?.auto_git_commit);

  if ($("#tog-docker-sandbox")) {
    if ($("#tog-os-sandbox")) $("#tog-os-sandbox").checked = Boolean(s.sandbox?.use_os_sandbox);
    if ($("#tog-os-net-off")) $("#tog-os-net-off").checked = s.sandbox?.os_sandbox_block_network !== false;
    if ($("#os-sandbox-note")) {
      const b = s.sandbox?.os_sandbox_backend || "none";
      $("#os-sandbox-note").textContent = b !== "none" ? `(${b})` : "(không hỗ trợ)";
    }
    $("#tog-docker-sandbox").checked = Boolean(s.sandbox?.use_docker_sandbox);
    $("#tog-docker-net-off").checked = s.sandbox?.docker_network_disabled !== false;
    $("#docker-image-input").value = s.sandbox?.docker_image || "python:3.12-slim";
    $("#docker-avail-note").textContent = s.sandbox?.docker_available
      ? "(Docker sẵn sàng)"
      : "(Chưa thấy lệnh docker)";
  }

  $("#rub-weighted").value = s.rubric?.weighted_pass_threshold ?? 7.5;
  $("#rub-func").value = s.rubric?.min_functional_correctness ?? 7.0;
  $("#rub-ac").value = s.rubric?.min_acceptance_criteria ?? 7.5;
  $("#rub-ver").value = s.rubric?.min_verification_evidence ?? 7.0;
  $("#rub-qual").value = s.rubric?.min_code_quality_and_safety ?? 6.5;
  $("#rub-ux").value = s.rubric?.min_product_depth_and_ux ?? 6.5;

  $("#settings-error").classList.add("hidden");
  $("#modal-settings").classList.remove("hidden");

  if (!openSettingsModal._licenseLoaded) {
    api("/api/license")
      .then((lic) => {
        if ($("#license-mit-text")) $("#license-mit-text").textContent = lic.license_text || "MIT License";
        if ($("#license-third-party-text")) {
          $("#license-third-party-text").textContent = lic.third_party_text || "";
        }
        openSettingsModal._licenseLoaded = true;
      })
      .catch(() => {});
  }
}

/* ==================== `/` & `@` AUTOCOMPLETE ==================== */
function updateAutocomplete() {
  const input = $("#composer-input");
  const pos = input.selectionStart || 0;
  const before = input.value.slice(0, pos);
  const slashMatch = before.match(/(^|\s)(\/[a-z]*)$/i);
  const mentionMatch = before.match(/(^|\s)(@[a-zA-Z0-9._/-]*)$/);

  let items = [];
  if (slashMatch) {
    const q = slashMatch[2].slice(1).toLowerCase();
    state.acTriggerStart = pos - slashMatch[2].length;
    items = state.slashCommands
      .filter((c) => c.cmd.slice(1).startsWith(q))
      .map((c) => ({ insert: `${c.cmd} `, title: c.cmd, desc: c.label, mode: c.mode }));
  } else if (mentionMatch) {
    const q = mentionMatch[2].slice(1).toLowerCase();
    state.acTriggerStart = pos - mentionMatch[2].length;
    const feats = (state.snapshot?.features || []).map((f) => ({
      insert: `@${f.id} `,
      title: `@${f.id}`,
      desc: f.title,
    }));
    const files = (state.snapshot?.files || []).slice(0, 60).map((f) => ({
      insert: `@${f.path} `,
      title: `@${f.path}`,
      desc: `${f.size} B`,
    }));
    items = [...feats, ...files].filter((it) => it.title.toLowerCase().includes(q)).slice(0, 12);
  }

  state.acItems = items;
  state.acIndex = 0;
  const pop = $("#autocomplete-popover");
  if (!items.length) {
    pop.classList.add("hidden");
    return;
  }
  pop.innerHTML = items
    .map(
      (it, idx) =>
        `<button type="button" class="pop-item ${idx === 0 ? "selected" : ""}" data-ac-idx="${idx}"><strong>${esc(it.title)}</strong><span>${esc(it.desc)}</span></button>`
    )
    .join("");
  pop.classList.remove("hidden");
}

function applyAutocomplete(idx) {
  const item = state.acItems[idx];
  if (!item) return;
  const input = $("#composer-input");
  const pos = input.selectionStart || 0;
  const before = input.value.slice(0, state.acTriggerStart);
  const after = input.value.slice(pos);
  input.value = `${before}${item.insert}${after}`;
  const cursor = before.length + item.insert.length;
  input.setSelectionRange(cursor, cursor);
  if (item.mode) selectMode(item.mode);
  $("#autocomplete-popover").classList.add("hidden");
  state.acItems = [];
  input.focus();
}

function selectMode(mode) {
  state.selectedMode = mode;
  $$(".mode-pill").forEach((p) => p.classList.toggle("active", p.dataset.mode === mode));
}

function renderAttachments() {
  const rail = $("#attachment-rail");
  if (!rail) return;
  if (!state.attachments.length) {
    rail.classList.add("hidden");
    rail.innerHTML = "";
    return;
  }
  rail.classList.remove("hidden");
  rail.innerHTML = state.attachments
    .map((att, idx) => {
      let thumb = "<span>📄</span>";
      if (att.media_type.startsWith("image/") && att.data_base64) {
        thumb = `<img class="attach-thumb" src="data:${esc(att.media_type)};base64,${att.data_base64}" alt="" />`;
      } else if (att.media_type === "application/pdf") {
        thumb = "<span>📑</span>";
      }
      return `<div class="attach-chip">${thumb}<span class="attach-name">${esc(att.name)}</span><button type="button" class="attach-remove" data-rm-att="${idx}" aria-label="Gỡ tệp">✕</button></div>`;
    })
    .join("");
}

async function addAttachmentFiles(fileList) {
  for (const file of Array.from(fileList || [])) {
    if (state.attachments.length >= 6) {
      toast("Tối đa 6 tệp đính kèm mỗi lượt.");
      break;
    }
    const isPdf = file.type === "application/pdf" || /\.pdf$/i.test(file.name || "");
    if (file.type && file.type.startsWith("image/")) {
      if (file.size > 6 * 1024 * 1024) {
        toast(`Ảnh ${file.name} vượt quá 6MB.`);
        continue;
      }
      const dataUrl = await new Promise((resolve) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result || ""));
        reader.readAsDataURL(file);
      });
      const b64 = dataUrl.includes(",") ? dataUrl.split(",", 2)[1] : "";
      state.attachments.push({
        name: file.name || "pasted-image.png",
        media_type: file.type || "image/png",
        data_base64: b64,
        text_content: "",
      });
    } else if (isPdf) {
      if (file.size > 10 * 1024 * 1024) {
        toast(`PDF ${file.name} vượt quá 10MB.`);
        continue;
      }
      const dataUrl = await new Promise((resolve) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result || ""));
        reader.readAsDataURL(file);
      });
      const b64 = dataUrl.includes(",") ? dataUrl.split(",", 2)[1] : "";
      state.attachments.push({
        name: file.name || "document.pdf",
        media_type: "application/pdf",
        data_base64: b64,
        text_content: "",
      });
    } else {
      if (file.size > 256 * 1024) {
        toast(`Tệp văn bản ${file.name} vượt quá 256KB.`);
        continue;
      }
      const txt = await file.text();
      state.attachments.push({
        name: file.name,
        media_type: file.type || "text/plain",
        data_base64: "",
        text_content: txt,
      });
    }
  }
  renderAttachments();
}

/* ==================== RUN EXECUTION ==================== */
async function triggerRun(modeOverride = null, goalOverride = null) {
  let mode = modeOverride || state.selectedMode;
  let goal = goalOverride !== null ? goalOverride : $("#composer-input").value.trim();

  // Support slash commands typed directly at the start of composer input
  const cmdMatch = goal.match(/^\/(chat|rewind|run|plan|bootstrap|step|evaluate)\b\s*(.*)/i);
  if (cmdMatch) {
    mode = cmdMatch[1].toLowerCase();
    goal = cmdMatch[2].trim();
  }
  if (mode === "rewind") {
    $("#composer-input").value = "";
    await rewindTurn(goal ? Number(goal) : null);
    return;
  }

  const attachmentsPayload = state.attachments.slice();
  const permMode = $("#opt-permission") ? $("#opt-permission").value : state.permissionMode;

  try {
    await api("/api/runs/start", {
      method: "POST",
      body: JSON.stringify({
        workspace_id: state.activeWorkspaceId,
        thread_id: state.activeThreadId,
        mode,
        goal,
        parallel: Number($("#opt-parallel").value),
        judges: Number($("#opt-judges").value),
        attachments: attachmentsPayload,
        permission_mode: permMode,
      }),
    });
    if (mode !== "chat") {
      state.events = [];
      $("#timeline-feed").innerHTML = "";
    }
    state.attachments = [];
    renderAttachments();
    switchView("studio");
    if (goalOverride === null) $("#composer-input").value = "";
  } catch (err) {
    toast(err.message, 4000);
  }
}

function switchView(viewName) {
  $$(".nav-item").forEach((btn) => btn.classList.toggle("active", btn.dataset.view === viewName));
  $$(".view-panel").forEach((p) => p.classList.toggle("active", p.id === `view-${viewName}`));
  $("#app-shell").classList.remove("sidebar-open");
}

/* ==================== EVENT BINDINGS ==================== */
function bindEvents() {
  // Sidebar navigation
  $$(".nav-item").forEach((btn) => btn.addEventListener("click", () => switchView(btn.dataset.view)));
  $("#btn-open-sidebar").addEventListener("click", () => $("#app-shell").classList.add("sidebar-open"));
  $("#btn-close-sidebar").addEventListener("click", () => $("#app-shell").classList.remove("sidebar-open"));
  $("#btn-toggle-theme").addEventListener("click", toggleTheme);
  $("#btn-new-session").addEventListener("click", async () => {
    if (!state.running) await createNewThread();
  });
  $("#btn-new-thread")?.addEventListener("click", async () => {
    if (!state.running) await createNewThread();
  });
  let threadSearchTimer;
  $("#thread-search")?.addEventListener("input", (e) => {
    clearTimeout(threadSearchTimer);
    threadSearchTimer = setTimeout(() => loadThreads(e.target.value), 160);
  });
  $("#thread-list")?.addEventListener("click", async (e) => {
    const delBtn = e.target.closest("[data-del-thread]");
    if (delBtn) {
      e.stopPropagation();
      const tid = delBtn.dataset.delThread;
      await api(`/api/workspaces/${state.activeWorkspaceId}/threads/${encodeURIComponent(tid)}`, {
        method: "DELETE",
      });
      if (state.activeThreadId === tid) {
        state.activeThreadId = null;
        state.events = [];
        renderAllEvents();
      }
      await loadThreads($("#thread-search")?.value || "");
      return;
    }
    const item = e.target.closest("[data-thread-id]");
    if (item && !state.running) await selectThread(item.dataset.threadId);
  });
  $("#hero-ws-chip").addEventListener("click", () => {
    $("#ws-form-error").classList.add("hidden");
    $("#modal-workspace").classList.remove("hidden");
    $("#ws-path-input").focus();
  });
  $$("[data-theme-pref]").forEach((btn) =>
    btn.addEventListener("click", () => applyThemePref(btn.dataset.themePref))
  );
  $("#btn-toggle-inspector").addEventListener("click", () => {
    const shell = $("#app-shell");
    if (window.innerWidth <= 1120) shell.classList.toggle("inspector-mobile-open");
    else shell.classList.toggle("inspector-collapsed");
  });

  // Inspector tabs
  $$(".itab").forEach((tab) => {
    tab.addEventListener("click", () => {
      $$(".itab").forEach((t) => {
        const active = t === tab;
        t.classList.toggle("active", active);
        t.setAttribute("aria-selected", String(active));
      });
      $$(".ipane").forEach((p) => p.classList.toggle("active", p.id === `ipane-${tab.dataset.itab}`));
      if (tab.dataset.itab === "diff") refreshDiff();
      if (tab.dataset.itab === "terminal") {
        if (!state.termWs || state.termWs.readyState !== WebSocket.OPEN) connectTerminalWs();
        $("#term-input")?.focus();
      }
    });
  });

  // Timeline interactive approval, question, rewind & copy code buttons
  $("#timeline-feed").addEventListener("click", async (e) => {
    const rewindBtn = e.target.closest("[data-rewind-turn]");
    if (rewindBtn) {
      await rewindTurn(Number(rewindBtn.dataset.rewindTurn));
      return;
    }
    const copyBtn = e.target.closest("[data-copy-code]");
    if (copyBtn) {
      const codeEl = copyBtn.closest(".md-code-block")?.querySelector("pre code");
      if (codeEl) {
        await navigator.clipboard.writeText(codeEl.textContent || "").catch(() => {});
        const orig = copyBtn.textContent;
        copyBtn.textContent = "Đã chép";
        setTimeout(() => (copyBtn.textContent = orig), 1500);
      }
      return;
    }

    const aprBtn = e.target.closest("[data-approve]");
    if (aprBtn) {
      const id = aprBtn.dataset.approve;
      const decision = aprBtn.dataset.decision;
      const card = aprBtn.closest(".gate-card");
      try {
        await api(`/api/runs/approvals/${encodeURIComponent(id)}`, {
          method: "POST",
          body: JSON.stringify({ decision }),
        });
        markGateCardResolved(card, decision);
      } catch (err) {
        toast(err.message, 3000);
      }
      return;
    }

    const qOpt = e.target.closest("[data-qopt]");
    if (qOpt) {
      const id = qOpt.dataset.qopt;
      const answer = qOpt.dataset.val;
      const card = qOpt.closest(".gate-card");
      try {
        await api(`/api/runs/questions/${encodeURIComponent(id)}`, {
          method: "POST",
          body: JSON.stringify({ answer }),
        });
        markGateCardResolved(card, answer);
      } catch (err) {
        toast(err.message, 3000);
      }
      return;
    }

    const qSend = e.target.closest("[data-qsend]");
    if (qSend) {
      const id = qSend.dataset.qsend;
      const card = qSend.closest(".gate-card");
      const inp = card.querySelector(`[data-qinput="${CSS.escape(id)}"]`);
      const answer = inp?.value.trim() || "";
      if (!answer) return;
      try {
        await api(`/api/runs/questions/${encodeURIComponent(id)}`, {
          method: "POST",
          body: JSON.stringify({ answer }),
        });
        markGateCardResolved(card, answer);
      } catch (err) {
        toast(err.message, 3000);
      }
    }
  });

  // Diff & Terminal controls
  $("#btn-refresh-diff")?.addEventListener("click", refreshDiff);
  $("#diff-files-list")?.addEventListener("click", async (e) => {
    const btn = e.target.closest("[data-hunk-action]");
    if (!btn || !state.activeWorkspaceId) return;
    try {
      const res = await api(`/api/workspaces/${state.activeWorkspaceId}/diff/hunk`, {
        method: "POST",
        body: JSON.stringify({
          path: btn.dataset.hunkPath,
          hunk_index: Number(btn.dataset.hunkIdx),
          action: btn.dataset.hunkAction,
        }),
      });
      if (res.diff) renderDiff(res.diff);
      toast(btn.dataset.hunkAction === "stage" ? "Đã chấp nhận (stage) hunk." : "Đã bỏ thay đổi hunk.");
    } catch (err) {
      toast(err.message);
    }
  });
  $("#btn-term-interrupt")?.addEventListener("click", () => {
    if (state.termWs && state.termWs.readyState === WebSocket.OPEN) {
      state.termWs.send(JSON.stringify({ type: "interrupt" }));
    }
  });
  $("#btn-term-reset")?.addEventListener("click", () => {
    $("#term-output").innerHTML = "";
    if (state.termWs && state.termWs.readyState === WebSocket.OPEN) {
      state.termWs.send(JSON.stringify({ type: "reset" }));
    } else {
      connectTerminalWs();
    }
  });
  $("#term-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const inp = $("#term-input");
    const cmd = inp.value;
    inp.value = "";
    await execTerminal(cmd);
  });
  $("#term-input")?.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "c" && !window.getSelection()?.toString()) {
      if (state.termWs && state.termWs.readyState === WebSocket.OPEN) {
        e.preventDefault();
        state.termWs.send(JSON.stringify({ type: "interrupt" }));
        return;
      }
    }
    if (!state.termHistory.length) return;
    if (e.key === "ArrowUp") {
      e.preventDefault();
      state.termHistoryIdx = Math.max(0, state.termHistoryIdx - 1);
      e.target.value = state.termHistory[state.termHistoryIdx] || "";
    } else if (e.key === "ArrowDown") {
      e.preventDefault();
      state.termHistoryIdx = Math.min(state.termHistory.length, state.termHistoryIdx + 1);
      e.target.value = state.termHistory[state.termHistoryIdx] || "";
    }
  });
  $$("[data-term-cmd]").forEach((btn) =>
    btn.addEventListener("click", () => execTerminal(btn.dataset.termCmd))
  );

  // Multimodal attachments (picker, drag-drop, clipboard paste, rail delete)
  $("#btn-attach-file")?.addEventListener("click", () => $("#composer-file-input")?.click());
  $("#composer-file-input")?.addEventListener("change", async (e) => {
    await addAttachmentFiles(e.target.files);
    e.target.value = "";
  });
  $("#attachment-rail")?.addEventListener("click", (e) => {
    const rm = e.target.closest("[data-rm-att]");
    if (!rm) return;
    state.attachments.splice(Number(rm.dataset.rmAtt), 1);
    renderAttachments();
  });
  const formEl = $("#composer-form");
  formEl?.addEventListener("dragover", (e) => {
    e.preventDefault();
    formEl.classList.add("drag-over");
  });
  formEl?.addEventListener("dragleave", () => formEl.classList.remove("drag-over"));
  formEl?.addEventListener("drop", async (e) => {
    e.preventDefault();
    formEl.classList.remove("drag-over");
    if (e.dataTransfer?.files?.length) await addAttachmentFiles(e.dataTransfer.files);
  });
  $("#composer-input")?.addEventListener("paste", async (e) => {
    const items = Array.from(e.clipboardData?.items || []);
    const files = items.filter((it) => it.kind === "file").map((it) => it.getAsFile()).filter(Boolean);
    if (files.length) {
      e.preventDefault();
      await addAttachmentFiles(files);
    }
  });

  // Plugins toggle & Creator Mode
  $("#plugins-grid")?.addEventListener("change", async (e) => {
    const sw = e.target.closest("[data-toggle-plugin]");
    if (!sw || !state.activeWorkspaceId) return;
    const pid = sw.dataset.togglePlugin;
    await api(`/api/workspaces/${state.activeWorkspaceId}/plugins/${encodeURIComponent(pid)}/toggle`, {
      method: "POST",
      body: JSON.stringify({ enabled: sw.checked }),
    });
    await loadPlugins();
    toast(`Plugin "${pid}" đã ${sw.checked ? "bật" : "tắt"}.`);
  });
  $("#plugins-grid")?.addEventListener("click", async (e) => {
    const del = e.target.closest("[data-del-plugin]");
    if (!del || !state.activeWorkspaceId) return;
    const pid = del.dataset.delPlugin;
    await api(`/api/workspaces/${state.activeWorkspaceId}/plugins/${encodeURIComponent(pid)}`, {
      method: "DELETE",
    });
    await loadPlugins();
    toast(`Đã xoá plugin "${pid}".`);
  });
  $("#btn-new-plugin")?.addEventListener("click", () => {
    $("#plugin-form-error").classList.add("hidden");
    $("#form-plugin").reset();
    $("#modal-plugin").classList.remove("hidden");
  });
  $("#form-plugin")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.activeWorkspaceId) return;
    const toolName = $("#plugin-tool-name").value.trim();
    const toolCmd = $("#plugin-tool-cmd").value.trim();
    const tools = toolName && toolCmd ? [{ name: toolName, description: $("#plugin-desc").value.trim(), command_template: toolCmd }] : [];
    try {
      await api(`/api/workspaces/${state.activeWorkspaceId}/plugins`, {
        method: "POST",
        body: JSON.stringify({
          id: $("#plugin-id").value.trim(),
          name: $("#plugin-name").value.trim(),
          description: $("#plugin-desc").value.trim(),
          system_prompt_addon: $("#plugin-prompt").value.trim(),
          tools,
        }),
      });
      $("#modal-plugin").classList.add("hidden");
      await loadPlugins();
      toast("Đã tạo Plugin tùy chỉnh trong .harness/plugins/");
    } catch (err) {
      $("#plugin-form-error").textContent = err.message;
      $("#plugin-form-error").classList.remove("hidden");
    }
  });

  // Native Desktop OS Folder Picker (Electron IPC bridge)
  if (window.harnessDesktop?.pickFolder) {
    const browseBtn = $("#btn-browse-folder");
    browseBtn.classList.remove("hidden");
    browseBtn.addEventListener("click", async () => {
      const picked = await window.harnessDesktop.pickFolder();
      if (picked) {
        $("#ws-path-input").value = picked;
        if (!$("#ws-name-input").value.trim()) {
          const parts = picked.split(/[\\/]/).filter(Boolean);
          $("#ws-name-input").value = parts[parts.length - 1] || "";
        }
      }
    });
  }

  // Workspace click / delete
  $("#workspace-list").addEventListener("click", async (e) => {
    const delBtn = e.target.closest("[data-del-ws]");
    if (delBtn) {
      e.stopPropagation();
      await api(`/api/workspaces/${delBtn.dataset.delWs}`, { method: "DELETE" });
      await loadState();
      await refreshSnapshot();
      if (!state.running) await loadWorkspaceChat();
      toast("Đã gỡ workspace khỏi danh sách (tệp trên ổ đĩa vẫn giữ nguyên).");
      return;
    }
    const item = e.target.closest("[data-ws-id]");
    if (!item) return;
    await api(`/api/workspaces/${item.dataset.wsId}`, {
      method: "PATCH",
      body: JSON.stringify({ set_active: true }),
    });
    state.activeWorkspaceId = item.dataset.wsId;
    state.activeThreadId = null;
    renderWorkspaces();
    await refreshSnapshot();
    if (!state.running) {
      await loadThreads();
      await loadWorkspaceChat();
    }
    if ($("#ipane-terminal")?.classList.contains("active")) connectTerminalWs();
  });

  // Add workspace modal
  $("#btn-add-workspace").addEventListener("click", () => {
    $("#ws-form-error").classList.add("hidden");
    $("#modal-workspace").classList.remove("hidden");
    $("#ws-path-input").focus();
  });
  $("#form-workspace").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const ws = await api("/api/workspaces", {
        method: "POST",
        body: JSON.stringify({
          path: $("#ws-path-input").value.trim(),
          name: $("#ws-name-input").value.trim() || null,
          create_if_missing: $("#ws-create-check").checked,
        }),
      });
      $("#modal-workspace").classList.add("hidden");
      $("#ws-path-input").value = "";
      $("#ws-name-input").value = "";
      await loadState();
      state.activeWorkspaceId = ws.id;
      await refreshSnapshot();
      if (!state.running) await loadWorkspaceChat();
      toast(`Đã chuyển sang workspace "${ws.name}"`);
    } catch (err) {
      $("#ws-form-error").textContent = err.message;
      $("#ws-form-error").classList.remove("hidden");
    }
  });

  // Settings modal
  $("#btn-open-settings").addEventListener("click", openSettingsModal);
  $("#btn-test-openai")?.addEventListener("click", async () => {
    const btn = $("#btn-test-openai");
    const statusEl = $("#openai-test-status");
    const modelsEl = $("#discovered-models");
    const baseUrl = $("#url-openai").value.trim();
    if (!baseUrl) {
      toast("Hãy nhập Base URL trước khi kiểm tra.");
      return;
    }
    btn.disabled = true;
    btn.textContent = "Đang thử...";
    statusEl.className = "endpoint-status hidden";
    modelsEl.classList.add("hidden");
    try {
      const res = await api("/api/providers/test-openai", {
        method: "POST",
        body: JSON.stringify({
          base_url: baseUrl,
          api_key: $("#key-openai").value.trim(),
        }),
      });
      if (res.base_url) $("#url-openai").value = res.base_url;
      if (res.ok) {
        statusEl.className = "endpoint-status ok";
        statusEl.textContent = `✓ Kết nối thành công (${res.latency_ms}ms) — tìm thấy ${res.models.length} model tại ${res.base_url}`;
        if (res.models.length) {
          modelsEl.innerHTML =
            `<span>Chọn nhanh cho 4 vai:</span>` +
            res.models
              .map(
                (m) =>
                  `<button type="button" class="quick-chip" data-apply-openai-model="${esc(m)}">${esc(m)}</button>`
              )
              .join("");
          modelsEl.classList.remove("hidden");
        }
      } else {
        statusEl.className = "endpoint-status err";
        statusEl.textContent = `✕ Không kết nối được: ${res.error || `HTTP ${res.status_code}`}`;
      }
    } catch (err) {
      statusEl.className = "endpoint-status err";
      statusEl.textContent = `✕ Lỗi: ${err.message}`;
    } finally {
      btn.disabled = false;
      btn.textContent = "Kiểm tra";
    }
  });
  $("#discovered-models")?.addEventListener("click", (e) => {
    const chip = e.target.closest("[data-apply-openai-model]");
    if (!chip) return;
    const modelId = chip.dataset.applyOpenaiModel;
    for (const role of ["planner", "initializer", "generator", "evaluator"]) {
      const provSel = $(`[data-role="${role}"][data-field="provider"]`);
      const modelInp = $(`[data-role="${role}"][data-field="model"]`);
      const thinkInp = $(`[data-role="${role}"][data-field="thinking_budget_tokens"]`);
      if (provSel) provSel.value = "openai";
      if (modelInp) modelInp.value = modelId;
      if (thinkInp) thinkInp.value = "0";
    }
    toast(`Đã chọn "${modelId}" cho cả 4 vai — bấm Lưu cài đặt để áp dụng.`);
  });
  $("#form-settings").addEventListener("submit", async (e) => {
    e.preventDefault();
    const roles = {};
    for (const role of ["planner", "initializer", "generator", "evaluator"]) {
      const base = { ...state.settings.roles[role] };
      base.provider = $(`[data-role="${role}"][data-field="provider"]`).value;
      base.model = $(`[data-role="${role}"][data-field="model"]`).value.trim();
      base.thinking_budget_tokens = Number($(`[data-role="${role}"][data-field="thinking_budget_tokens"]`).value || 0);
      roles[role] = base;
    }
    try {
      const res = await api("/api/settings", {
        method: "POST",
        body: JSON.stringify({
          api_keys: {
            anthropic: $("#key-anthropic").value.trim(),
            gemini: $("#key-gemini").value.trim(),
            openai: $("#key-openai").value.trim(),
          },
          ollama_base_url: $("#url-ollama").value.trim(),
          openai_base_url: $("#url-openai").value.trim(),
          roles,
          harness: {
            negotiate_sprint_contracts: $("#tog-negotiate").checked,
            enable_complexity_routing: $("#tog-routing").checked,
            enable_browser_qa_tools: $("#tog-browser").checked,
            enable_web_tools: $("#tog-web-tools") ? $("#tog-web-tools").checked : true,
            load_project_rules_md: $("#tog-rules").checked,
            auto_git_commit: $("#tog-git").checked,
          },
          sandbox: {
            use_os_sandbox: $("#tog-os-sandbox") ? $("#tog-os-sandbox").checked : false,
            os_sandbox_block_network: $("#tog-os-net-off") ? $("#tog-os-net-off").checked : true,
            use_docker_sandbox: $("#tog-docker-sandbox") ? $("#tog-docker-sandbox").checked : false,
            docker_network_disabled: $("#tog-docker-net-off") ? $("#tog-docker-net-off").checked : true,
            docker_image: $("#docker-image-input")?.value.trim() || "python:3.12-slim",
          },
          rubric: {
            weighted_pass_threshold: Number($("#rub-weighted").value),
            min_functional_correctness: Number($("#rub-func").value),
            min_acceptance_criteria: Number($("#rub-ac").value),
            min_verification_evidence: Number($("#rub-ver").value),
            min_code_quality_and_safety: Number($("#rub-qual").value),
            min_product_depth_and_ux: Number($("#rub-ux").value),
          },
        }),
      });
      state.settings = res.settings;
      renderSidebarProvider();
      $("#modal-settings").classList.add("hidden");
      toast("Đã lưu & áp dụng cài đặt ngay.");
    } catch (err) {
      $("#settings-error").textContent = err.message;
      $("#settings-error").classList.remove("hidden");
    }
  });

  // Close modals
  $$("[data-close-modal]").forEach((btn) =>
    btn.addEventListener("click", () => $(`#${btn.dataset.closeModal}`).classList.add("hidden"))
  );

  // Composer & mode pills
  $$(".mode-pill").forEach((pill) => pill.addEventListener("click", () => selectMode(pill.dataset.mode)));
  $("#composer-input").addEventListener("input", updateAutocomplete);
  $("#composer-input").addEventListener("keydown", (e) => {
    const popVisible = !$("#autocomplete-popover").classList.contains("hidden");
    if (popVisible && (e.key === "ArrowDown" || e.key === "ArrowUp")) {
      e.preventDefault();
      state.acIndex =
        (state.acIndex + (e.key === "ArrowDown" ? 1 : -1) + state.acItems.length) %
        state.acItems.length;
      $$(".pop-item").forEach((el, i) => el.classList.toggle("selected", i === state.acIndex));
      return;
    }
    if (popVisible && (e.key === "Tab" || e.key === "Enter")) {
      e.preventDefault();
      applyAutocomplete(state.acIndex);
      return;
    }
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      triggerRun();
    }
  });
  $("#autocomplete-popover").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-ac-idx]");
    if (btn) applyAutocomplete(Number(btn.dataset.acIdx));
  });
  $("#composer-form").addEventListener("submit", (e) => {
    e.preventDefault();
    triggerRun();
  });
  $("#btn-stop-run").addEventListener("click", async () => {
    await api("/api/runs/stop", { method: "POST" });
  });
  $("#btn-clear-timeline").addEventListener("click", async () => {
    const qsParts = [];
    if (state.activeWorkspaceId) qsParts.push(`workspace_id=${encodeURIComponent(state.activeWorkspaceId)}`);
    if (state.activeThreadId) qsParts.push(`thread_id=${encodeURIComponent(state.activeThreadId)}`);
    qsParts.push("clear_chat=true");
    await api(`/api/runs/clear?${qsParts.join("&")}`, { method: "POST" });
    state.activeThreadId = null;
    state.events = [];
    renderAllEvents();
    await loadThreads();
  });

  // Welcome quick cards
  $$("[data-preset]").forEach((card) => {
    card.addEventListener("click", () => {
      const p = card.dataset.preset;
      if (p === "chat") {
        selectMode("chat");
        $("#composer-input").value = "Kiểm tra cấu trúc codebase này và tóm tắt những tệp quan trọng nhất.";
        $("#composer-input").focus();
      } else if (p === "settings") openSettingsModal();
      else if (p === "api") {
        selectMode("run");
        $("#composer-input").value = "Xây dựng REST API quản lý công việc bằng FastAPI và SQLite kèm bộ test pytest đầy đủ";
        $("#composer-input").focus();
      } else if (p === "web") {
        selectMode("run");
        $("#composer-input").value = "Xây dựng Web Dashboard theo dõi chi tiêu cá nhân, giao diện đáp ứng, chuẩn WCAG 2.2 AA và Playwright E2E test";
        $("#composer-input").focus();
      }
    });
  });

  // File preview
  $("#file-list").addEventListener("click", async (e) => {
    const btn = e.target.closest("[data-open-file]");
    if (!btn) return;
    const data = await api(
      `/api/workspaces/${state.activeWorkspaceId}/file?path=${encodeURIComponent(btn.dataset.openFile)}`
    );
    $("#file-preview-name").textContent = data.path;
    $("#file-preview-content").textContent = data.content;
    $("#file-preview").classList.remove("hidden");
  });
  $("#btn-close-preview").addEventListener("click", () => $("#file-preview").classList.add("hidden"));

  // Skills search & filter
  let skillTimer;
  $("#skills-search").addEventListener("input", (e) => {
    clearTimeout(skillTimer);
    skillTimer = setTimeout(() => loadSkills(e.target.value), 160);
  });
  $("#skill-category-chips").addEventListener("click", (e) => {
    const chip = e.target.closest("[data-cat]");
    if (!chip) return;
    state.selectedSkillCat = chip.dataset.cat;
    $$("#skill-category-chips .chip").forEach((c) => c.classList.toggle("active", c === chip));
    renderSkills();
  });

  // Rules & Auto-Memory Creator Mode
  $("#form-add-memory")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.activeWorkspaceId) return;
    const inp = $("#memory-content-input");
    const content = inp.value.trim();
    if (!content) return;
    const scope = $("#memory-scope-select")?.value || "workspace";
    await api(`/api/workspaces/${state.activeWorkspaceId}/memories`, {
      method: "POST",
      body: JSON.stringify({ content, category: "convention", scope }),
    });
    inp.value = "";
    await refreshSnapshot();
    toast("Đã lưu ghi nhớ dài hạn.");
  });
  $("#env-memory-list")?.addEventListener("click", async (e) => {
    const del = e.target.closest("[data-del-memory]");
    if (!del || !state.activeWorkspaceId) return;
    await api(`/api/workspaces/${state.activeWorkspaceId}/memories/${encodeURIComponent(del.dataset.delMemory)}`, {
      method: "DELETE",
    });
    await refreshSnapshot();
    toast("Đã xoá ghi nhớ.");
  });
  $("#form-add-schedule")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.activeWorkspaceId) return;
    const prompt = $("#sched-prompt-input")?.value.trim();
    const interval = Number($("#sched-interval-input")?.value || 60);
    if (!prompt) return;
    await api("/api/schedules", {
      method: "POST",
      body: JSON.stringify({
        name: prompt.slice(0, 40),
        workspace_id: state.activeWorkspaceId,
        prompt,
        mode: "chat",
        interval_minutes: interval,
      }),
    });
    $("#sched-prompt-input").value = "";
    await loadSchedules();
    toast("Đã đặt lịch tác vụ định kỳ.");
  });
  $("#env-schedule-list")?.addEventListener("click", async (e) => {
    const tog = e.target.closest("[data-toggle-sched]");
    if (tog) {
      await api(`/api/schedules/${encodeURIComponent(tog.dataset.toggleSched)}/toggle`, { method: "POST" });
      await loadSchedules();
      return;
    }
    const del = e.target.closest("[data-del-sched]");
    if (del) {
      await api(`/api/schedules/${encodeURIComponent(del.dataset.delSched)}`, { method: "DELETE" });
      await loadSchedules();
    }
  });
  $("#btn-new-rule").addEventListener("click", () => {
    $("#rule-filename").value = "";
    $("#rule-content").value = "";
    $("#modal-rule").classList.remove("hidden");
  });
  $("#rules-grid").addEventListener("click", async (e) => {
    const editBtn = e.target.closest("[data-edit-rule]");
    if (editBtn) {
      const rule = (state.snapshot?.rules || []).find((r) => r.filename === editBtn.dataset.editRule);
      if (rule) {
        $("#rule-filename").value = rule.filename;
        $("#rule-content").value = rule.content;
        $("#modal-rule").classList.remove("hidden");
      }
      return;
    }
    const delBtn = e.target.closest("[data-del-rule]");
    if (delBtn) {
      await api(`/api/workspaces/${state.activeWorkspaceId}/rules/${encodeURIComponent(delBtn.dataset.delRule)}`, {
        method: "DELETE",
      });
      await refreshSnapshot();
      toast("Đã xoá quy tắc.");
    }
  });
  $("#form-rule").addEventListener("submit", async (e) => {
    e.preventDefault();
    await api(`/api/workspaces/${state.activeWorkspaceId}/rules`, {
      method: "POST",
      body: JSON.stringify({
        filename: $("#rule-filename").value.trim(),
        content: $("#rule-content").value,
      }),
    });
    $("#modal-rule").classList.add("hidden");
    await refreshSnapshot();
    toast("Đã lưu quy tắc vào .harness/rules/");
  });

  // Session log replay inspector
  $("#logs-list").addEventListener("click", async (e) => {
    const btn = e.target.closest("[data-open-log]");
    if (!btn) return;
    $$(".log-item").forEach((b) => b.classList.toggle("active", b === btn));
    const data = await api(
      `/api/workspaces/${state.activeWorkspaceId}/logs/${encodeURIComponent(btn.dataset.openLog)}`
    );
    $("#logs-detail-pane").innerHTML = `
      <h3 style="margin:0 0 6px">${esc(data.log_name)}</h3>
      <p class="ev-meta" style="margin:0 0 14px">Role: ${esc(data.role)} · Model: ${esc(data.model)} · Tái tạo: ${esc(data.reconstructed_count)} messages</p>
      <div style="display:flex;flex-direction:column;gap:8px">
        ${(data.events || [])
          .map(
            (ev) => `<div class="ev-card"><div class="ev-title"><span class="role-tag">#${ev.seq}</span><strong>${esc(ev.event_type)}</strong><span class="ev-meta">${esc(ev.ts)}</span></div><pre class="code-box" style="margin-top:6px">${esc(JSON.stringify(ev.payload, null, 2).slice(0, 1800))}</pre></div>`
          )
          .join("")}
      </div>`;
  });

  // Global keyboard shortcuts
  window.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      openSettingsModal();
    } else if (e.key === "Escape") {
      $$(".modal-backdrop").forEach((m) => m.classList.add("hidden"));
      $("#autocomplete-popover").classList.add("hidden");
    }
  });
}

init();
