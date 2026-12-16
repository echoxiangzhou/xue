import "./agentdrawer.css";

/**
 * Collapsible right-side AI Agent drawer for weather & ocean analysis
 * and interactive map copilot control.
 */

export interface AgentMapContext {
  model: string;
  variable: string;
  frameIndex: number;
  runTime?: string;
  center: [number, number];
  zoom: number;
  bounds: [number, number, number, number];
}

export interface AgentMapAction {
  model?: string;
  variable?: string;
  frame_index?: number;
  lat?: number;
  lon?: number;
  zoom?: number;
  drop_probe?: boolean;
  label?: string;
}

export interface AgentBridge {
  getContext(): AgentMapContext;
  applyAction(action: AgentMapAction): void;
  captureSnapshot(): Promise<string | null>;
}

interface ChatTurn {
  role: "user" | "assistant";
  content: string;
  imageDataUrl?: string;
}

const QUICK_PROMPTS: readonly string[] = [
  "对比问海与 CMEMS 东海海表温度差异",
  "评估东海 (30°N, 125°E) 未来 3 天海上作业窗口",
  "切到 CMEMS 表层海流并定位到日本以东黑潮",
  "当前有哪些最新可用数据源与实时台风/预警？",
];

const DEFAULT_VISION_PROMPT =
  "请结合当前地图画面与数据，分析图中呈现的主要气象/海洋形势、关键锋区/涡旋/极值特征及关注建议。";

function escapeHtml(text: string): string {
  return text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

/** Minimal safe markdown formatter (bold, inline code, headings, tables, bullet lists, line breaks). */
function renderMarkdown(raw: string): string {
  const escaped = escapeHtml(raw);
  const lines = escaped.split("\n");
  const out: string[] = [];
  let inList = false;
  let i = 0;

  while (i < lines.length) {
    const line = lines[i]!;
    const trimmed = line.trim();

    // Markdown pipe table
    if (
      trimmed.startsWith("|") &&
      trimmed.endsWith("|") &&
      i + 1 < lines.length &&
      /^\|[\s:|-]+\|$/.test(lines[i + 1]!.trim())
    ) {
      if (inList) {
        out.push("</ul>");
        inList = false;
      }
      const headers = trimmed
        .slice(1, -1)
        .split("|")
        .map((c) => c.trim());
      out.push('<div class="agent-table-wrap"><table class="agent-table"><thead><tr>');
      for (const h of headers) out.push(`<th>${inlineFormat(h)}</th>`);
      out.push("</tr></thead><tbody>");
      i += 2;
      while (i < lines.length && lines[i]!.trim().startsWith("|") && lines[i]!.trim().endsWith("|")) {
        const cells = lines[i]!.trim()
          .slice(1, -1)
          .split("|")
          .map((c) => c.trim());
        out.push("<tr>");
        for (const c of cells) out.push(`<td>${inlineFormat(c)}</td>`);
        out.push("</tr>");
        i += 1;
      }
      out.push("</tbody></table></div>");
      continue;
    }

    if (/^[-*]\s+/.test(trimmed)) {
      if (!inList) {
        out.push("<ul>");
        inList = true;
      }
      out.push(`<li>${inlineFormat(trimmed.replace(/^[-*]\s+/, ""))}</li>`);
      i += 1;
      continue;
    }
    if (inList) {
      out.push("</ul>");
      inList = false;
    }
    if (/^###\s+/.test(trimmed)) {
      out.push(`<h4>${inlineFormat(trimmed.slice(4))}</h4>`);
    } else if (/^##\s+/.test(trimmed)) {
      out.push(`<h3>${inlineFormat(trimmed.slice(3))}</h3>`);
    } else if (trimmed === "") {
      out.push('<div class="agent-gap"></div>');
    } else {
      out.push(`<p>${inlineFormat(line)}</p>`);
    }
    i += 1;
  }
  if (inList) out.push("</ul>");
  return out.join("");
}

function inlineFormat(s: string): string {
  return s.replace(/`([^`]+)`/g, "<code>$1</code>").replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
}

export function mountAgentDrawer(toggleButton: HTMLButtonElement | null, bridge: AgentBridge): void {
  if (!toggleButton) return;

  const drawer = document.createElement("aside");
  drawer.id = "agent-drawer";
  drawer.className = "agent-drawer";
  drawer.setAttribute("aria-label", "AI 气象海洋智能体");
  drawer.hidden = true;

  drawer.innerHTML = `
    <header class="agent-header">
      <div class="agent-title-wrap">
        <span class="agent-title">AI 气象海洋助手</span>
      </div>
      <div class="agent-header-actions">
        <button type="button" class="agent-icon-btn" id="agent-clear" title="清空对话" aria-label="清空对话">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M3 6h18M8 6V4h8v2M19 6l-1 14H6L5 6"/></svg>
        </button>
        <button type="button" class="agent-icon-btn" id="agent-close" title="收起侧边栏" aria-label="收起侧边栏">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M18 6L6 18M6 6l12 12"/></svg>
        </button>
      </div>
    </header>
    <div class="agent-messages" id="agent-messages"></div>
    <form class="agent-composer" id="agent-form">
      <button type="button" class="agent-vision-btn" id="agent-vision-btn" title="截取当前地图画面进行识图分析" aria-label="识图分析当前画面">
        <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z" />
          <circle cx="12" cy="13" r="4" />
        </svg>
        <span>识图</span>
      </button>
      <textarea id="agent-input" rows="2" placeholder="问天气海况、多模式对比，或点左侧「识图」解读当前画面…"></textarea>
      <button type="submit" class="agent-send" id="agent-send" aria-label="发送">发送</button>
    </form>
  `;

  document.body.appendChild(drawer);

  const messagesEl = drawer.querySelector<HTMLDivElement>("#agent-messages")!;
  const formEl = drawer.querySelector<HTMLFormElement>("#agent-form")!;
  const inputEl = drawer.querySelector<HTMLTextAreaElement>("#agent-input")!;
  const sendBtn = drawer.querySelector<HTMLButtonElement>("#agent-send")!;
  const visionBtn = drawer.querySelector<HTMLButtonElement>("#agent-vision-btn")!;
  const closeBtn = drawer.querySelector<HTMLButtonElement>("#agent-close")!;
  const clearBtn = drawer.querySelector<HTMLButtonElement>("#agent-clear")!;

  let open = false;
  let busy = false;
  let abortController: AbortController | null = null;
  const history: ChatTurn[] = [];

  function renderWelcome(): void {
    messagesEl.innerHTML = "";
    const wrap = document.createElement("div");
    wrap.className = "agent-welcome";
    wrap.innerHTML = `
      <p class="agent-welcome-desc">可直读本地 15 个大气/海洋模式与 6 类实况数据，并直接联动地图视角与图层。试试：</p>
      <div class="agent-chips"></div>
    `;
    const chips = wrap.querySelector<HTMLDivElement>(".agent-chips")!;
    for (const prompt of QUICK_PROMPTS) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "agent-chip";
      btn.textContent = prompt;
      btn.addEventListener("click", () => {
        inputEl.value = prompt;
        void submit();
      });
      chips.appendChild(btn);
    }
    messagesEl.appendChild(wrap);
  }

  function setOpen(next: boolean): void {
    open = next;
    drawer.hidden = !open;
    drawer.classList.toggle("is-open", open);
    toggleButton!.setAttribute("aria-expanded", String(open));
    if (open) {
      inputEl.focus();
    }
  }

  function appendBubble(role: "user" | "assistant"): {
    root: HTMLDivElement;
    meta: HTMLDivElement;
    body: HTMLDivElement;
  } {
    const welcome = messagesEl.querySelector(".agent-welcome");
    if (welcome) welcome.remove();

    const root = document.createElement("div");
    root.className = `agent-msg agent-msg-${role}`;
    const meta = document.createElement("div");
    meta.className = "agent-msg-meta";
    const body = document.createElement("div");
    body.className = "agent-msg-body";
    root.appendChild(meta);
    root.appendChild(body);
    messagesEl.appendChild(root);
    messagesEl.scrollTop = messagesEl.scrollHeight;
    return { root, meta, body };
  }

  function addPill(
    container: HTMLElement,
    text: string,
    kind: "tool" | "action" | "error",
    onClick?: () => void,
  ): void {
    const el = document.createElement(onClick ? "button" : "span");
    el.className = `agent-pill agent-pill-${kind}`;
    el.textContent = text;
    if (onClick && el instanceof HTMLButtonElement) {
      el.type = "button";
      el.addEventListener("click", onClick);
    }
    container.appendChild(el);
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }

  function formatActionLabel(action: AgentMapAction): string {
    if (action.label) return `地图联动：${action.label}`;
    const parts: string[] = [];
    if (action.model) parts.push(action.model.toUpperCase());
    if (action.variable) parts.push(action.variable);
    if (action.lat !== undefined && action.lon !== undefined) {
      parts.push(`${action.lat.toFixed(1)}°, ${action.lon.toFixed(1)}°`);
    }
    return `地图联动：${parts.join(" · ") || "更新视图"}`;
  }

  async function submit(withVision = false): Promise<void> {
    if (busy) return;
    let text = inputEl.value.trim();
    if (!text) {
      if (!withVision) return;
      text = DEFAULT_VISION_PROMPT;
    }

    let imageDataUrl: string | undefined;
    if (withVision) {
      visionBtn.disabled = true;
      try {
        const snap = await bridge.captureSnapshot();
        if (snap) imageDataUrl = snap;
      } finally {
        visionBtn.disabled = false;
      }
    }

    inputEl.value = "";
    history.push({ role: "user", content: text, ...(imageDataUrl ? { imageDataUrl } : {}) });
    const userBubble = appendBubble("user");
    if (imageDataUrl) {
      const img = document.createElement("img");
      img.src = imageDataUrl;
      img.alt = "当前地图画面";
      img.className = "agent-thumb";
      userBubble.body.appendChild(img);
    }
    const textDiv = document.createElement("div");
    textDiv.textContent = text;
    userBubble.body.appendChild(textDiv);

    const assistantBubble = appendBubble("assistant");
    assistantBubble.body.innerHTML = `<span class="agent-thinking">${imageDataUrl ? "正在识图并分析…" : "思考中…"}</span>`;

    busy = true;
    sendBtn.textContent = "停止";
    abortController = new AbortController();

    let accumulated = "";
    try {
      const resp = await fetch("/api/agent/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          messages: history,
          context: bridge.getContext(),
        }),
        signal: abortController.signal,
      });
      if (!resp.ok || !resp.body) {
        throw new Error(`HTTP ${resp.status}`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const frames = buffer.split("\n\n");
        buffer = frames.pop() ?? "";

        for (const frame of frames) {
          const line = frame.split("\n").find((l) => l.startsWith("data: "));
          if (!line) continue;
          let ev: Record<string, unknown>;
          try {
            ev = JSON.parse(line.slice(6)) as Record<string, unknown>;
          } catch {
            continue;
          }

          const evType = ev.type;
          if (evType === "tool_call") {
            addPill(assistantBubble.meta, `调用 ${String(ev.name ?? "tool")}`, "tool");
          } else if (evType === "ui_action" && ev.action && typeof ev.action === "object") {
            const act = ev.action as AgentMapAction;
            bridge.applyAction(act);
            addPill(assistantBubble.meta, formatActionLabel(act), "action", () => bridge.applyAction(act));
          } else if (evType === "delta") {
            accumulated += String(ev.content ?? "");
            assistantBubble.body.innerHTML = renderMarkdown(accumulated);
            messagesEl.scrollTop = messagesEl.scrollHeight;
          } else if (evType === "error") {
            addPill(assistantBubble.meta, "提示", "error");
            accumulated = String(ev.message ?? "请求失败");
            assistantBubble.body.innerHTML = renderMarkdown(accumulated);
          }
        }
      }

      if (accumulated) {
        history.push({ role: "assistant", content: accumulated });
      } else if (!assistantBubble.body.textContent || assistantBubble.body.textContent === "思考中…") {
        assistantBubble.body.textContent = "已完成操作。";
      }
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        assistantBubble.body.innerHTML = renderMarkdown(`请求异常：${(err as Error).message}`);
      }
    } finally {
      busy = false;
      abortController = null;
      sendBtn.textContent = "发送";
    }
  }

  toggleButton.addEventListener("click", () => setOpen(!open));
  closeBtn.addEventListener("click", () => setOpen(false));
  visionBtn.addEventListener("click", () => void submit(true));
  clearBtn.addEventListener("click", () => {
    if (abortController) abortController.abort();
    history.length = 0;
    renderWelcome();
  });

  formEl.addEventListener("submit", (e) => {
    e.preventDefault();
    if (busy && abortController) {
      abortController.abort();
      return;
    }
    void submit();
  });

  inputEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      void submit();
    }
  });

  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && open) setOpen(false);
  });

  renderWelcome();
}
