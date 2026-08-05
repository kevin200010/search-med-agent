/* PubMed FAQ Agent — chat client.
 *
 * Talks to POST /api/chat, which answers with a Server-Sent Events stream of
 * {type: start|status|tool_call|tool_result|token|done|error} objects. Those
 * are the same events the CLI renders; here they become tool cards, a streamed
 * markdown answer, and source chips.
 *
 * Conversations live in localStorage. The server keeps graph memory per
 * thread_id, so when a thread is unknown to it (fresh process) the stored
 * transcript is replayed once and the conversation carries on.
 */
(function () {
  "use strict";

  const STORE_KEY = "pubmed-agent.chats.v1";
  const THEME_KEY = "pubmed-agent.theme";

  const SUGGESTIONS = [
    { kind: "Overview", text: "What is community-acquired pneumonia?" },
    {
      kind: "Comparison",
      text: "In adults with atrial fibrillation, do DOACs lower stroke risk versus warfarin?",
    },
    {
      kind: "Evidence",
      text: "What is the evidence for SGLT2 inhibitors in heart failure with preserved ejection fraction?",
    },
    {
      kind: "Trial detail",
      text: "What were the inclusion criteria and primary endpoint of EMPA-REG OUTCOME?",
    },
  ];

  const $ = (id) => document.getElementById(id);
  const el = (tag, cls, text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  };

  const dom = {
    thread: $("thread"),
    scroll: $("scroll"),
    welcome: $("welcome"),
    suggestions: $("suggestions"),
    chatList: $("chatList"),
    input: $("input"),
    send: $("send"),
    stop: $("stop"),
    composer: $("composer"),
    sidebar: $("sidebar"),
  };

  /* ── State ─────────────────────────────────────────────────────────────── */
  let chats = load();
  let activeId = chats.length ? chats[0].id : null;
  let controller = null; // AbortController for the in-flight turn
  let streaming = false;

  function load() {
    try {
      const raw = JSON.parse(localStorage.getItem(STORE_KEY) || "[]");
      return Array.isArray(raw) ? raw : [];
    } catch (e) {
      return [];
    }
  }
  function save() {
    try {
      localStorage.setItem(STORE_KEY, JSON.stringify(chats.slice(0, 50)));
    } catch (e) {
      /* quota — the transcript on screen still works */
    }
  }
  const active = () => chats.find((c) => c.id === activeId) || null;

  function newChat() {
    const chat = {
      id: (crypto.randomUUID ? crypto.randomUUID() : String(Date.now())).replace(/-/g, ""),
      title: "New chat",
      messages: [],
      created: Date.now(),
    };
    chats.unshift(chat);
    activeId = chat.id;
    save();
    renderChatList();
    renderThread();
    dom.input.focus();
    return chat;
  }

  /* ── Sidebar ───────────────────────────────────────────────────────────── */
  function renderChatList() {
    dom.chatList.innerHTML = "";
    chats.forEach((chat) => {
      const item = el("div", "chat-item" + (chat.id === activeId ? " active" : ""));
      item.appendChild(el("span", "label", chat.title));
      const del = el("button", "del");
      del.title = "Delete conversation";
      del.innerHTML =
        '<svg viewBox="0 0 24 24" class="icon"><path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3"/></svg>';
      del.addEventListener("click", (ev) => {
        ev.stopPropagation();
        chats = chats.filter((c) => c.id !== chat.id);
        if (activeId === chat.id) activeId = chats.length ? chats[0].id : null;
        save();
        renderChatList();
        renderThread();
      });
      item.appendChild(del);
      item.addEventListener("click", () => {
        if (streaming) stopTurn();
        activeId = chat.id;
        renderChatList();
        renderThread();
      });
      dom.chatList.appendChild(item);
    });
  }

  /* ── Thread rendering ──────────────────────────────────────────────────── */
  function renderThread() {
    dom.thread.innerHTML = "";
    const chat = active();
    const empty = !chat || chat.messages.length === 0;
    dom.welcome.hidden = !empty;
    if (!chat) return;
    chat.messages.forEach((m) => {
      if (m.role === "user") dom.thread.appendChild(userNode(m.content));
      else dom.thread.appendChild(assistantNode(m));
    });
    scrollToEnd(true);
  }

  function userNode(text) {
    const wrap = el("div", "msg user");
    wrap.appendChild(el("div", "bubble", text));
    return wrap;
  }

  /** Build a finished assistant message from stored data. */
  function assistantNode(m) {
    const wrap = el("div", "msg assistant" + (m.tools && m.tools.length ? "" : " asking"));
    const head = el("div", "head");
    head.appendChild(el("span", "mark", "⏺"));
    head.appendChild(
      el("span", "label", m.tools && m.tools.length ? "Answer" : "Needs more detail")
    );
    if (m.meta) head.appendChild(el("span", "meta", m.meta));
    wrap.appendChild(head);

    if (m.tools && m.tools.length) {
      const tools = el("div", "tools");
      m.tools.forEach((t) => tools.appendChild(toolNode(t)));
      wrap.appendChild(tools);
    }

    const body = el("div", "body");
    body.innerHTML = MD.render(m.content || "");
    wrap.appendChild(body);

    const chips = sourceChips(m.tools || []);
    if (chips) wrap.appendChild(chips);
    if (m.content) wrap.appendChild(actions(m.content));
    if (m.error) {
      wrap.appendChild(el("div", "error-box", m.error));
    }
    return wrap;
  }

  function toolNode(t) {
    const card = el("div", "tool" + (t.ok === false ? " bad" : ""));
    const head = el("button", "tool-head");
    head.type = "button";

    const icon = t.done
      ? (() => {
          const s = el("span", "check");
          s.innerHTML =
            '<svg viewBox="0 0 24 24" class="icon"><path d="M20 6L9 17l-5-5"/></svg>';
          return s;
        })()
      : el("span", "spinner");
    head.appendChild(icon);
    head.appendChild(el("span", "name", t.label || t.name));
    head.appendChild(el("span", "query", queryOf(t.args)));
    if (t.summary) {
      const stat = t.summary + (t.elapsed ? " · " + t.elapsed + "s" : "");
      head.appendChild(el("span", "stat", stat));
    }
    const chev = el("span", "chev");
    chev.innerHTML = '<svg viewBox="0 0 24 24" class="icon"><path d="M9 6l6 6-6 6"/></svg>';
    head.appendChild(chev);
    head.addEventListener("click", () => card.classList.toggle("open"));
    card.appendChild(head);

    const body = el("div", "tool-body");
    const argline = el("div", "argline");
    Object.keys(t.args || {}).forEach((k) => {
      const row = el("div");
      row.appendChild(el("b", null, k + ": "));
      row.appendChild(document.createTextNode(String(t.args[k])));
      argline.appendChild(row);
    });
    body.appendChild(argline);

    if (t.results && t.results.length) {
      const list = el("div", "results");
      t.results.forEach((r) => {
        const item = el("div", "result");
        item.appendChild(el("div", "rtitle", r.title));
        if (r.meta) item.appendChild(el("div", "rmeta", r.meta));
        if (r.snippet) item.appendChild(el("div", "rsnip", r.snippet));
        if (r.url) {
          const a = el("a", null, r.url);
          a.href = r.url;
          a.target = "_blank";
          a.rel = "noopener noreferrer";
          item.appendChild(a);
        }
        list.appendChild(item);
      });
      body.appendChild(list);
    } else if (t.raw) {
      body.appendChild(el("pre", "raw", t.raw));
    }
    card.appendChild(body);
    return card;
  }

  function queryOf(args) {
    if (!args) return "";
    if (args.query) return args.query;
    return Object.keys(args)
      .map((k) => k + "=" + args[k])
      .join(", ");
  }

  function sourceChips(tools) {
    const seen = new Set();
    const items = [];
    tools.forEach((t) =>
      (t.results || []).forEach((r) => {
        if (!r.url || seen.has(r.url)) return;
        seen.add(r.url);
        items.push(r);
      })
    );
    if (!items.length) return null;
    const box = el("div", "sources");
    box.appendChild(el("div", "sources-head", "Retrieved sources"));
    const chips = el("div", "chips");
    items.slice(0, 12).forEach((r, i) => {
      const a = el("a", "chip");
      a.href = r.url;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      a.title = r.title;
      a.appendChild(el("span", "n", String(i + 1)));
      a.appendChild(el("span", "t", r.title));
      chips.appendChild(a);
    });
    box.appendChild(chips);
    return box;
  }

  function actions(text) {
    const bar = el("div", "msg-actions");
    const copy = el("button", null, "Copy");
    copy.addEventListener("click", () => {
      navigator.clipboard.writeText(text).then(() => {
        copy.textContent = "Copied";
        setTimeout(() => (copy.textContent = "Copy"), 1400);
      });
    });
    bar.appendChild(copy);
    return bar;
  }

  function scrollToEnd(force) {
    const s = dom.scroll;
    const near = s.scrollHeight - s.scrollTop - s.clientHeight < 160;
    if (force || near) s.scrollTop = s.scrollHeight;
  }

  /* ── Sending a turn ────────────────────────────────────────────────────── */
  async function send(text) {
    if (streaming || !text.trim()) return;
    let chat = active() || newChat();
    if (chat.title === "New chat") {
      chat.title = text.trim().slice(0, 60);
      renderChatList();
    }

    const history = chat.messages.map((m) => ({ role: m.role, content: m.content }));
    chat.messages.push({ role: "user", content: text });
    save();

    dom.welcome.hidden = true;
    dom.thread.appendChild(userNode(text));
    scrollToEnd(true);

    // Live assistant node, built up as events arrive.
    const live = { role: "assistant", content: "", tools: [], meta: "", error: "" };
    const wrap = el("div", "msg assistant asking");
    const head = el("div", "head");
    const mark = el("span", "mark", "⏺");
    const label = el("span", "label", "Working");
    const meta = el("span", "meta", "");
    head.append(mark, label, meta);
    const toolsBox = el("div", "tools");
    const status = el("div", "status-line");
    status.append(el("span", "spinner"), el("span", null, "Thinking"));
    const body = el("div", "body");
    wrap.append(head, toolsBox, status, body);
    dom.thread.appendChild(wrap);
    scrollToEnd(true);

    setStreaming(true);
    controller = new AbortController();
    const cards = new Map(); // tool call id -> {node, data}
    let frame = null;

    const paint = () => {
      frame = null;
      body.innerHTML = MD.render(live.content, { partial: true });
      if (streaming) body.appendChild(el("span", "cursor"));
      scrollToEnd(false);
    };
    const schedule = () => {
      if (frame == null) frame = requestAnimationFrame(paint);
    };

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text, thread_id: chat.id, history: history }),
        signal: controller.signal,
      });
      if (!res.ok || !res.body) throw new Error("HTTP " + res.status);

      for await (const ev of sseEvents(res.body, controller.signal)) {
        if (ev.type === "status") {
          status.lastChild.textContent = ev.text;
        } else if (ev.type === "tool_call") {
          status.lastChild.textContent = "Searching " + (ev.label || ev.name);
          const data = {
            id: ev.id, name: ev.name, label: ev.label, args: ev.args, done: false,
          };
          const node = toolNode(data);
          toolsBox.appendChild(node);
          cards.set(ev.id, { node: node, data: data });
          live.tools.push(data);
          label.textContent = "Answer";
          wrap.classList.remove("asking");
          scrollToEnd(false);
        } else if (ev.type === "tool_result") {
          const entry = cards.get(ev.id);
          const data = entry ? entry.data : { id: ev.id, name: ev.name, args: {} };
          Object.assign(data, {
            done: true, ok: ev.ok, summary: ev.summary, elapsed: ev.elapsed,
            results: ev.results, raw: ev.raw, label: ev.label,
          });
          if (!entry) live.tools.push(data);
          const fresh = toolNode(data);
          if (entry) {
            toolsBox.replaceChild(fresh, entry.node);
            entry.node = fresh;
          } else {
            toolsBox.appendChild(fresh);
          }
          status.lastChild.textContent = "Reading results";
        } else if (ev.type === "token") {
          if (status.parentNode) status.remove();
          live.content += ev.text;
          schedule();
        } else if (ev.type === "done") {
          live.meta =
            (ev.tool_calls ? ev.tool_calls + " tool call" + (ev.tool_calls === 1 ? "" : "s") + " · " : "") +
            ev.elapsed + "s";
        } else if (ev.type === "error") {
          live.error = ev.message;
        }
      }
    } catch (err) {
      if (err.name !== "AbortError") live.error = String(err.message || err);
    } finally {
      setStreaming(false);
      if (status.parentNode) status.remove();
      // A turn stopped mid-search leaves a card with no result — settle it
      // instead of leaving a spinner running forever.
      cards.forEach((entry) => {
        if (entry.data.done) return;
        Object.assign(entry.data, { done: true, ok: false, summary: "stopped" });
        const settled = toolNode(entry.data);
        if (entry.node.parentNode) toolsBox.replaceChild(settled, entry.node);
        entry.node = settled;
      });
      if (frame != null) cancelAnimationFrame(frame);
      body.innerHTML = MD.render(live.content);
      meta.textContent = live.meta;
      if (!live.tools.length) wrap.classList.add("asking");
      label.textContent = live.tools.length ? "Answer" : "Needs more detail";
      const chips = sourceChips(live.tools);
      if (chips) wrap.appendChild(chips);
      if (live.content) wrap.appendChild(actions(live.content));
      if (live.error) wrap.appendChild(el("div", "error-box", live.error));
      controller = null;

      if (live.content || live.error) {
        chat.messages.push(live);
        save();
      }
      scrollToEnd(false);
    }
  }

  /** Parse an SSE byte stream into event objects. */
  async function* sseEvents(stream, signal) {
    const reader = stream.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let split;
        while ((split = buffer.indexOf("\n\n")) >= 0) {
          const raw = buffer.slice(0, split);
          buffer = buffer.slice(split + 2);
          for (const line of raw.split("\n")) {
            if (!line.startsWith("data:")) continue;
            try {
              yield JSON.parse(line.slice(5).trim());
            } catch (e) {
              /* ignore a malformed frame rather than kill the stream */
            }
          }
        }
        if (signal && signal.aborted) break;
      }
    } finally {
      // cancel() rejects when the body was aborted mid-read; swallow it, or the
      // browser reports an unhandled rejection every time Stop is pressed.
      try {
        const cancelled = reader.cancel();
        if (cancelled && cancelled.catch) cancelled.catch(() => {});
      } catch (e) {
        /* already closed */
      }
    }
  }

  function stopTurn() {
    // Chrome logs "AbortError: BodyStreamBuffer was aborted" in devtools here.
    // That rejection belongs to the fetch body's internal stream: it never
    // reaches window.onunhandledrejection and cannot be caught from script.
    // The read loop's own AbortError is handled in send()'s catch.
    if (controller) controller.abort();
  }

  function setStreaming(on) {
    streaming = on;
    dom.send.hidden = on;
    dom.stop.hidden = !on;
    dom.input.disabled = false;
  }

  /* ── Composer ──────────────────────────────────────────────────────────── */
  function autosize() {
    dom.input.style.height = "auto";
    dom.input.style.height = Math.min(dom.input.scrollHeight, 200) + "px";
  }

  dom.input.addEventListener("input", autosize);
  dom.input.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && !ev.shiftKey) {
      ev.preventDefault();
      dom.composer.requestSubmit();
    }
  });
  dom.composer.addEventListener("submit", (ev) => {
    ev.preventDefault();
    const text = dom.input.value.trim();
    if (!text || streaming) return;
    dom.input.value = "";
    autosize();
    send(text);
  });
  dom.stop.addEventListener("click", stopTurn);
  $("newChat").addEventListener("click", () => {
    if (streaming) stopTurn();
    newChat();
  });
  $("menuToggle").addEventListener("click", () =>
    dom.sidebar.classList.toggle("collapsed")
  );

  /* ── Theme ─────────────────────────────────────────────────────────────── */
  function applyTheme(theme) {
    document.documentElement.dataset.theme = theme;
    $("themeLabel").textContent = theme === "dark" ? "Light mode" : "Dark mode";
    localStorage.setItem(THEME_KEY, theme);
  }
  $("themeToggle").addEventListener("click", () =>
    applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark")
  );
  applyTheme(localStorage.getItem(THEME_KEY) || "dark");

  /* ── Boot ──────────────────────────────────────────────────────────────── */
  SUGGESTIONS.forEach((s) => {
    const b = el("button", "suggestion");
    b.type = "button";
    b.appendChild(el("span", "kind", s.kind));
    b.appendChild(document.createTextNode(s.text));
    b.addEventListener("click", () => send(s.text));
    dom.suggestions.appendChild(b);
  });

  fetch("/api/health")
    .then((r) => r.json())
    .then((h) => {
      $("healthDot").className = "dot " + (h.ok ? "ok" : "bad");
      $("modelName").textContent = h.ok ? h.model : "no API key";
      if (!h.ok && h.error) $("modelLine").title = h.error;
    })
    .catch(() => {
      $("healthDot").className = "dot bad";
      $("modelName").textContent = "server offline";
    });

  if (!chats.length) newChat();
  renderChatList();
  renderThread();
  dom.input.focus();
})();
