import {
  E2EEClientSession,
  b64uDecode,
  b64uEncode,
  computePairProof,
  deriveSessionKeys,
  generateEphemeralEcdh,
  getOrCreateIdentity,
  handshakeC2hTranscript,
  handshakeH2cTranscript,
  idbClearAll,
  idbGet,
  idbSet,
  pairAckTranscript,
  pairReqTranscript,
  randomBytes,
  randomHex,
  signP1363,
  verifyP1363,
} from "/crypto.js";

const $ = (id) => document.getElementById(id);

const els = {
  statusBadge: $("status-badge"),
  btnTargets: $("btn-targets"),
  btnDecisions: $("btn-decisions"),
  btnSettings: $("btn-settings"),
  pairView: $("pair-view"),
  pairForm: $("pair-form"),
  pairCodeInput: $("pair-code-input"),
  deviceNameInput: $("device-name-input"),
  btnPairSubmit: $("btn-pair-submit"),
  pairError: $("pair-error"),
  chatView: $("chat-view"),
  timeline: $("timeline"),
  pendingBar: $("pending-bar"),
  pendingText: $("pending-text"),
  btnConfirmPending: $("btn-confirm-pending"),
  btnCancelPending: $("btn-cancel-pending"),
  attachStrip: $("attach-strip"),
  composer: $("composer"),
  fileInput: $("file-input"),
  msgInput: $("msg-input"),
  btnSend: $("btn-send"),
  btnStop: $("btn-stop"),
  targetsDialog: $("targets-dialog"),
  targetsList: $("targets-list"),
  btnRefreshTargets: $("btn-refresh-targets"),
  settingsDialog: $("settings-dialog"),
  settingsInfo: $("settings-info"),
  btnUnpair: $("btn-unpair"),
  confirmUnpairDialog: $("confirm-unpair-dialog"),
};

const state = {
  identity: null,
  pairing: null,
  ws: null,
  session: null,
  hostOnline: false,
  reconnectTimer: null,
  reconnectMs: 1000,
  pendingAttachments: [],
  activeTarget: "main",
  activeModel: "",
  pendingAction: null,
  activeReqId: null,
  streamsByReq: new Map(),
  interruptedReqs: new Set(),
  pendingRpcs: new Map(),
  handshakeCtx: null,
  sendQueue: Promise.resolve(),
  rehandshakeRetries: 0,
  lastHistoryKey: "",
};

function setStatusBadge(text, level) {
  els.statusBadge.textContent = text;
  els.statusBadge.className = `badge badge-${level}`;
}

function scrollTimeline() {
  els.timeline.scrollTop = els.timeline.scrollHeight;
}

function appendMessageEl(el) {
  els.timeline.appendChild(el);
  scrollTimeline();
  return el;
}

function addUserBubble(text, attachments) {
  const div = document.createElement("div");
  div.className = "msg msg-user";
  let content = text || "";
  if (attachments && attachments.length > 0) {
    const names = attachments.map((a) => `[${a.kind}: ${a.filename || a.url || a.attachment_id}]`).join(" ");
    content = content ? `${content}\n${names}` : names;
  }
  div.textContent = content;
  return appendMessageEl(div);
}

function createStreamingAssistantBubble() {
  const wrap = document.createElement("div");
  wrap.className = "msg msg-assistant";

  const reasoningDetails = document.createElement("details");
  reasoningDetails.className = "msg-reasoning";
  reasoningDetails.hidden = true;
  const summary = document.createElement("summary");
  summary.textContent = "思考过程";
  const reasoningBody = document.createElement("div");
  reasoningDetails.append(summary, reasoningBody);

  const toolsEl = document.createElement("div");
  toolsEl.className = "msg-tools";
  toolsEl.hidden = true;

  const textEl = document.createElement("div");
  textEl.textContent = "思考中...";

  wrap.append(reasoningDetails, toolsEl, textEl);
  appendMessageEl(wrap);
  return {
    wrap,
    reasoningDetails,
    reasoningSummary: summary,
    reasoningBody,
    reasoningChars: 0,
    toolsEl,
    textEl,
    hasText: false,
  };
}

function renderOutboundEvent(ev) {
  if (!ev || typeof ev !== "object") return;
  if (ev.kind === "assistant_reply") {
    if (!ev.text) return;
    const div = document.createElement("div");
    div.className = "msg msg-assistant";
    div.textContent = ev.text;
    appendMessageEl(div);
    return;
  }

  const card = document.createElement("div");
  card.className = "msg msg-card";

  if (ev.kind === "digest_notice") {
    const title = document.createElement("div");
    title.className = "msg-card-title";
    title.textContent = ev.title || "通知";
    card.appendChild(title);
    for (const item of ev.items || []) {
      const row = document.createElement("div");
      row.textContent = `• ${item}`;
      card.appendChild(row);
    }
    appendMessageEl(card);
    return;
  }

  if (ev.kind === "worker_event") {
    const title = document.createElement("div");
    title.className = "msg-card-title";
    title.textContent = ev.label || `Worker ${ev.task_id}`;
    const meta = document.createElement("div");
    meta.className = "msg-card-meta";
    meta.textContent = `phase=${ev.phase}` + (ev.approval_id ? ` | approval=${ev.approval_id}` : "");
    const body = document.createElement("div");
    body.textContent = ev.summary || "";
    card.append(title, meta, body);
    appendMessageEl(card);
    return;
  }

  if (ev.kind === "decision_card" && ev.card) {
    const c = ev.card;
    const title = document.createElement("div");
    title.className = "msg-card-title";
    title.textContent = `${c.tainted ? "[TAINTED] " : ""}${c.title}`;
    const meta = document.createElement("div");
    meta.className = "msg-card-meta";
    meta.textContent = `${c.decision_id.slice(-6)} · ${c.necessity_trigger} · urgency=${c.urgency}`;
    const body = document.createElement("div");
    body.textContent = `原因: ${c.why_now}\n不作为代价: ${c.cost_of_inaction}`;
    const btns = document.createElement("div");
    btns.className = "card-buttons";
    for (const opt of c.options || []) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = opt.recommended ? "primary-btn small-btn" : "ghost-btn small-btn";
      b.textContent = `[${opt.key}] ${opt.label}`;
      b.addEventListener("click", () => sendDecisionChoice("decision", c.decision_id, opt.key));
      btns.appendChild(b);
    }
    for (const act of [
      ["defer", "稍后"],
      ["dismiss", "忽略"],
      ["mute", "静音此类"],
    ]) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "ghost-btn small-btn";
      b.textContent = act[1];
      b.addEventListener("click", () => sendDecisionChoice("decision", c.decision_id, act[0]));
      btns.appendChild(b);
    }
    card.append(title, meta, body, btns);
    appendMessageEl(card);
    return;
  }

  if (ev.kind === "approval_card") {
    const title = document.createElement("div");
    title.className = "msg-card-title";
    title.textContent = `审批 ${ev.approval_id.slice(-6)} (${ev.action_type})`;
    const body = document.createElement("div");
    body.textContent = ev.preview_summary || ev.reason || "";
    const btns = document.createElement("div");
    btns.className = "card-buttons";
    const okBtn = document.createElement("button");
    okBtn.type = "button";
    okBtn.className = "primary-btn small-btn";
    okBtn.textContent = "批准";
    okBtn.addEventListener("click", () => sendDecisionChoice("approval", ev.approval_id, "approve"));
    const rejBtn = document.createElement("button");
    rejBtn.type = "button";
    rejBtn.className = "danger-btn small-btn";
    rejBtn.textContent = "拒绝";
    rejBtn.addEventListener("click", () => sendDecisionChoice("approval", ev.approval_id, "reject"));
    btns.append(okBtn, rejBtn);
    card.append(title, body, btns);
    appendMessageEl(card);
  }
}

function updateClientState(cs) {
  if (!cs) return;
  state.activeTarget = cs.active_target || "main";
  state.activeModel = cs.active_model || state.activeModel;
  state.pendingAction = cs.pending_action || null;

  const shortTarget = state.activeTarget.startsWith("worker:")
    ? `worker:${state.activeTarget.slice(-6)}`
    : state.activeTarget;
  const bgSuffix = cs.running_workers && cs.running_workers.length ? ` [bg:${cs.running_workers.length}]` : "";
  els.btnTargets.textContent = `焦点: ${shortTarget}${bgSuffix}`;

  if (state.pendingAction) {
    els.pendingText.textContent = `${state.pendingAction.title}: ${(state.pendingAction.lines || []).join(" | ")}`;
    els.pendingBar.hidden = false;
  } else {
    els.pendingBar.hidden = true;
  }
}

function renderAttachStrip() {
  els.attachStrip.replaceChildren();
  if (!state.pendingAttachments.length) {
    els.attachStrip.hidden = true;
    return;
  }
  els.attachStrip.hidden = false;
  state.pendingAttachments.forEach((att, idx) => {
    const chip = document.createElement("span");
    chip.className = "attach-chip";
    chip.textContent = `${att.kind}: ${att.filename || att.attachment_id}`;
    const rm = document.createElement("button");
    rm.type = "button";
    rm.className = "ghost-btn small-btn";
    rm.textContent = "×";
    rm.addEventListener("click", () => {
      state.pendingAttachments.splice(idx, 1);
      renderAttachStrip();
    });
    chip.appendChild(rm);
    els.attachStrip.appendChild(chip);
  });
}

function sendRelayJson(obj) {
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    state.ws.send(JSON.stringify(obj));
  }
}

function sendEncrypted(msgObj) {
  // C3: Serialize WebCrypto encryption + ws.send onto a FIFO queue so seq stays strictly monotonic!
  const job = state.sendQueue.then(async () => {
    const sess = state.session;
    const ws = state.ws;
    if (!sess || !ws || ws.readyState !== WebSocket.OPEN) {
      throw new Error("E2EE 会话尚未就绪");
    }
    const enc = await sess.encryptJson(msgObj);
    if (state.ws !== ws || state.session !== sess || ws.readyState !== WebSocket.OPEN) {
      throw new Error("E2EE 连接已重建，请重试");
    }
    ws.send(JSON.stringify({ type: "relay", to: "host", payload: enc }));
  });
  state.sendQueue = job.catch(() => {});
  return job;
}

function parseOfferInput(raw) {
  let code = String(raw || "").trim();
  const fragIdx = code.indexOf("#pair=");
  if (fragIdx >= 0) {
    code = code.slice(fragIdx + 6).split("&")[0].trim();
  }
  const jsonText = new TextDecoder().decode(b64uDecode(code));
  const offer = JSON.parse(jsonText);
  if (!offer.relay_url || !offer.host_id || !offer.host_pub_b64 || !offer.pair_token) {
    throw new Error("配对码字段不完整");
  }
  return offer;
}

async function executePairing(offer, deviceName) {
  const identity = await getOrCreateIdentity();
  state.identity = identity;
  const devPubRaw = b64uDecode(identity.publicKeyRawB64);
  const pairProof = await computePairProof(
    offer.pair_token,
    offer.host_id,
    identity.deviceId,
    devPubRaw
  );

  return new Promise((resolve, reject) => {
    const ws = new WebSocket(offer.relay_url);
    const timeout = setTimeout(() => {
      ws.close();
      reject(new Error("配对超时，请确认电脑端 Praxis Gateway/Daemon 正在运行"));
    }, 15000);

    ws.onopen = async () => {
      try {
        ws.send(
          JSON.stringify({
            type: "register",
            role: "client",
            host_id: offer.host_id,
            device_id: identity.deviceId,
            pairing: true,
          })
        );
        const sig = await signP1363(
          identity.privateKey,
          pairReqTranscript(offer.host_id, identity.deviceId, devPubRaw, pairProof)
        );
        ws.send(
          JSON.stringify({
            type: "relay",
            to: "host",
            payload: {
              kind: "pair_req",
              device_id: identity.deviceId,
              device_name: deviceName || offer.device_name_hint || "android",
              device_pub_b64: identity.publicKeyRawB64,
              pair_proof_b64: b64uEncode(pairProof),
              sig_b64: b64uEncode(sig),
            },
          })
        );
      } catch (err) {
        clearTimeout(timeout);
        ws.close();
        reject(err);
      }
    };

    ws.onmessage = async (event) => {
      try {
        const outer = JSON.parse(String(event.data));
        if (outer.type === "error") {
          clearTimeout(timeout);
          ws.close();
          reject(new Error(outer.error || "主机当前离线，请确认电脑端 Praxis 已运行"));
          return;
        }
        if (outer.type !== "relay" || !outer.payload || outer.payload.kind !== "pair_ack") {
          return;
        }
        clearTimeout(timeout);
        const ack = outer.payload;
        if (!ack.ok) {
          ws.close();
          reject(new Error(ack.error || "主机拒绝了配对请求"));
          return;
        }
        await verifyP1363(
          b64uDecode(offer.host_pub_b64),
          b64uDecode(ack.sig_b64),
          pairAckTranscript(
            offer.host_id,
            identity.deviceId,
            ack.channel_id,
            devPubRaw,
            pairProof
          )
        );
        const saved = {
          relayUrl: offer.relay_url,
          hostId: offer.host_id,
          hostPubB64: offer.host_pub_b64,
          channelId: ack.channel_id,
          relayClientToken: ack.relay_client_token || "",
          deviceName: deviceName || offer.device_name_hint || "android",
        };
        await idbSet("host_pairing", saved);
        ws.close();
        resolve(saved);
      } catch (err) {
        clearTimeout(timeout);
        ws.close();
        reject(err);
      }
    };

    ws.onerror = () => {
      clearTimeout(timeout);
      reject(new Error("无法连接到中继服务器，请检查 relay_url 与网络"));
    };
  });
}

async function startHandshake() {
  if (!state.pairing || !state.identity) return;
  const eph = await generateEphemeralEcdh();
  const cNonce = randomBytes(16);
  const tsMs = Date.now();
  const transcript = handshakeC2hTranscript(
    state.pairing.hostId,
    state.identity.deviceId,
    eph.pubRaw,
    cNonce,
    tsMs
  );
  const sig = await signP1363(state.identity.privateKey, transcript);
  state.handshakeCtx = { ephPriv: eph.privateKey, cEphPubRaw: eph.pubRaw, cNonce, tsMs };
  sendRelayJson({
    type: "relay",
    to: "host",
    payload: {
      kind: "hello",
      device_id: state.identity.deviceId,
      c_eph_pub_b64: b64uEncode(eph.pubRaw),
      c_nonce_b64: b64uEncode(cNonce),
      ts_ms: tsMs,
      sig_b64: b64uEncode(sig),
    },
  });
}

function formatShortTs(isoStr) {
  try {
    const d = new Date(isoStr);
    if (Number.isNaN(d.getTime())) return "";
    const mm = String(d.getMonth() + 1).padStart(2, "0");
    const dd = String(d.getDate()).padStart(2, "0");
    const hh = String(d.getHours()).padStart(2, "0");
    const mi = String(d.getMinutes()).padStart(2, "0");
    return `${mm}-${dd} ${hh}:${mi}`;
  } catch {
    return "";
  }
}

function renderHistorySync(items, latestDigest) {
  if (state.activeReqId) return;
  const list = Array.isArray(items) ? items : [];
  const lastItem = list.length ? list[list.length - 1] : null;
  const key = `${latestDigest ? latestDigest.digest_id : ""}|${list.length}|${
    lastItem ? `${lastItem.role}:${lastItem.content.length}:${lastItem.content.slice(-32)}` : ""
  }`;
  if (els.timeline.childElementCount > 0 && key === state.lastHistoryKey) {
    return;
  }
  state.lastHistoryKey = key;
  els.timeline.replaceChildren();

  if (latestDigest && latestDigest.summary) {
    const details = document.createElement("details");
    details.className = "history-divider";
    const summary = document.createElement("summary");
    const tsLabel = formatShortTs(latestDigest.ts);
    summary.textContent = tsLabel
      ? `上次对话已自动归档 (${tsLabel}) · 点击查看摘要`
      : "上次对话已自动归档 · 点击查看摘要";
    const body = document.createElement("div");
    body.className = "history-divider-body";
    let text = latestDigest.summary;
    if (Array.isArray(latestDigest.decisions) && latestDigest.decisions.length > 0) {
      text += `\n决策要点:\n${latestDigest.decisions.map((d) => `• ${d}`).join("\n")}`;
    }
    body.textContent = text;
    details.append(summary, body);
    els.timeline.appendChild(details);
  }

  for (const item of list) {
    if (!item || !item.content) continue;
    const div = document.createElement("div");
    div.className = item.role === "user" ? "msg msg-user" : "msg msg-assistant";
    div.textContent = item.content;
    els.timeline.appendChild(div);
  }
  scrollTimeline();
}

async function handleDecryptedHostMsg(msg) {
  if (msg.client_state) {
    updateClientState(msg.client_state);
  }
  if (msg.status && msg.status.active_model) {
    state.activeModel = msg.status.active_model;
  }

  if (msg.op === "history_sync") {
    renderHistorySync(msg.history_items, msg.latest_digest);
    return;
  }

  if (msg.op === "text_delta" && msg.req_id) {
    const stream = state.streamsByReq.get(msg.req_id);
    if (stream) {
      if (!stream.hasText) {
        stream.textEl.textContent = "";
        stream.hasText = true;
        if (stream.reasoningChars > 0) {
          stream.reasoningSummary.textContent = `思考过程（共 ${stream.reasoningChars} 字）`;
        }
      }
      stream.textEl.textContent += msg.delta || "";
      scrollTimeline();
    }
    return;
  }

  if (msg.op === "reasoning_delta" && msg.req_id) {
    const stream = state.streamsByReq.get(msg.req_id);
    if (stream) {
      const delta = msg.delta || "";
      stream.reasoningDetails.hidden = false;
      stream.reasoningBody.textContent += delta;
      stream.reasoningChars += delta.length;
      stream.reasoningSummary.textContent = `思考中（已生成 ${stream.reasoningChars} 字 · 点击展开）`;
    }
    return;
  }

  if (msg.op === "tool_call" && msg.req_id) {
    const stream = state.streamsByReq.get(msg.req_id);
    if (stream) {
      stream.toolsEl.hidden = false;
      stream.toolsEl.textContent += `→ ${msg.tool_name}(${msg.tool_args_json || "{}"})\n`;
      if (!stream.hasText) {
        stream.textEl.textContent = `正在调用 ${msg.tool_name}...`;
      }
      scrollTimeline();
    }
    return;
  }

  if (msg.op === "push_events") {
    for (const ev of msg.events || []) {
      renderOutboundEvent(ev);
    }
    return;
  }

  if (msg.op === "outbound_events") {
    if (msg.req_id && state.interruptedReqs.has(msg.req_id)) {
      state.interruptedReqs.delete(msg.req_id);
      return;
    }
    const stream = msg.req_id ? state.streamsByReq.get(msg.req_id) : null;
    if (msg.req_id) {
      state.streamsByReq.delete(msg.req_id);
      if (state.activeReqId === msg.req_id) {
        state.activeReqId = null;
        els.btnSend.hidden = false;
        els.btnStop.hidden = true;
      }
    }
    const rpc = msg.req_id ? state.pendingRpcs.get(msg.req_id) : null;
    if (rpc) {
      state.pendingRpcs.delete(msg.req_id);
      rpc.resolve(msg);
      return;
    }
    for (const ev of msg.events || []) {
      if (stream && stream.hasText && ev.kind === "assistant_reply") {
        continue;
      }
      if (stream && !stream.hasText && ev.kind === "assistant_reply") {
        stream.textEl.textContent = ev.text || "";
        stream.hasText = true;
        continue;
      }
      renderOutboundEvent(ev);
    }
    if (stream && !stream.hasText) {
      stream.wrap.remove();
    }
    return;
  }

  if (msg.op === "upload_ack" && msg.req_id) {
    const rpc = state.pendingRpcs.get(msg.req_id);
    if (rpc) {
      state.pendingRpcs.delete(msg.req_id);
      rpc.resolve(msg);
    }
    return;
  }

  if (msg.op === "error") {
    if (msg.req_id && state.interruptedReqs.has(msg.req_id)) {
      state.interruptedReqs.delete(msg.req_id);
      return;
    }
    if (msg.req_id && state.streamsByReq.has(msg.req_id)) {
      const s = state.streamsByReq.get(msg.req_id);
      s.textEl.textContent = `错误: ${msg.error || "请求失败"}`;
      state.streamsByReq.delete(msg.req_id);
    } else {
      renderOutboundEvent({
        kind: "digest_notice",
        title: "错误",
        items: [msg.error || "未知错误"],
      });
    }
    if (msg.req_id && state.activeReqId === msg.req_id) {
      state.activeReqId = null;
      els.btnSend.hidden = false;
      els.btnStop.hidden = true;
    }
    const rpc = msg.req_id ? state.pendingRpcs.get(msg.req_id) : null;
    if (rpc) {
      state.pendingRpcs.delete(msg.req_id);
      rpc.reject(new Error(msg.error || "错误"));
    }
  }
}

function resetInFlightOnDisconnect(reason) {
  for (const [, rpc] of state.pendingRpcs.entries()) {
    rpc.reject(new Error(reason));
  }
  state.pendingRpcs.clear();
  state.streamsByReq.clear();
  state.interruptedReqs.clear();
  state.activeReqId = null;
  els.btnSend.hidden = false;
  els.btnStop.hidden = true;
}

function connectRelay() {
  if (!state.pairing || !state.identity) return;
  clearTimeout(state.reconnectTimer);
  if (state.ws) {
    const prev = state.ws;
    state.ws = null;
    prev.close();
  }
  state.session = null;
  state.handshakeCtx = null;
  state.sendQueue = Promise.resolve();
  setStatusBadge("连接中...", "warn");
  const ws = new WebSocket(state.pairing.relayUrl);
  state.ws = ws;
  // C3: Serialize all inbound WS messages onto a per-socket FIFO queue!
  let recvQueue = Promise.resolve();

  ws.onopen = () => {
    if (state.ws !== ws) return;
    state.reconnectMs = 1000;
    state.rehandshakeRetries = 0;
    ws.send(
      JSON.stringify({
        type: "register",
        role: "client",
        host_id: state.pairing.hostId,
        device_id: state.identity.deviceId,
        client_token: state.pairing.relayClientToken || "",
      })
    );
  };

  async function processInboundFrame(rawData) {
    if (state.ws !== ws) return;
    try {
      const outer = JSON.parse(String(rawData));
      if (outer.type === "error") {
        setStatusBadge(outer.error === "Host is offline." ? "主机离线 · 等待重连" : "中继拒绝", "warn");
        return;
      }
      if (outer.type === "registered" || outer.type === "presence") {
        state.hostOnline = Boolean(outer.host_online);
        if (state.hostOnline && !state.session) {
          setStatusBadge("E2EE 握手中...", "warn");
          await startHandshake();
        } else if (!state.hostOnline) {
          state.session = null;
          state.handshakeCtx = null;
          resetInFlightOnDisconnect("主机离线");
          setStatusBadge("主机离线", "warn");
        }
        return;
      }
      if (outer.type !== "relay" || !outer.payload) return;
      const p = outer.payload;

      if (p.kind === "hello_ack") {
        if (!p.ok) {
          const errStr = String(p.error || "");
          // H7: Auto-recover if host restarted / dropped ephemeral session
          if (
            (!state.handshakeCtx || errStr.includes("re-handshake")) &&
            state.rehandshakeRetries < 3
          ) {
            state.session = null;
            state.handshakeCtx = null;
            state.rehandshakeRetries += 1;
            setStatusBadge("重建 E2EE 会话...", "warn");
            await startHandshake();
            return;
          }
          state.session = null;
          state.handshakeCtx = null;
          setStatusBadge("握手被拒绝", "offline");
          renderOutboundEvent({
            kind: "digest_notice",
            title: "连接被拒",
            items: [errStr || "请检查设备是否已被吊销"],
          });
          return;
        }
        const ctx = state.handshakeCtx;
        if (!ctx) return;
        const hEphRaw = b64uDecode(p.h_eph_pub_b64);
        const hNonce = b64uDecode(p.h_nonce_b64);
        await verifyP1363(
          b64uDecode(state.pairing.hostPubB64),
          b64uDecode(p.sig_b64),
          handshakeH2cTranscript(
            state.pairing.hostId,
            state.identity.deviceId,
            ctx.cEphPubRaw,
            hEphRaw,
            ctx.cNonce,
            hNonce,
            ctx.tsMs
          )
        );
        const { kC2h, kH2c } = await deriveSessionKeys(ctx.ephPriv, hEphRaw, ctx.cNonce, hNonce);
        if (state.ws !== ws) return;
        state.session = new E2EEClientSession(
          state.pairing.hostId,
          state.identity.deviceId,
          kC2h,
          kH2c
        );
        state.sendQueue = Promise.resolve();
        state.handshakeCtx = null;
        state.rehandshakeRetries = 0;
        setStatusBadge("E2EE 已加密", "ok");
        return;
      }

      if (p.kind === "enc" && state.session) {
        const plain = await state.session.decryptJson(p.seq, p.ct);
        await handleDecryptedHostMsg(plain);
      }
    } catch (err) {
      console.error("Relay frame error:", err);
      setStatusBadge("加密校验失败", "offline");
    }
  }

  ws.onmessage = (event) => {
    if (state.ws !== ws) return;
    recvQueue = recvQueue.then(() => processInboundFrame(event.data));
  };

  ws.onclose = () => {
    if (state.ws !== ws) return;
    state.ws = null;
    state.session = null;
    state.handshakeCtx = null;
    resetInFlightOnDisconnect("连接已断开");
    if (!state.pairing) return;
    setStatusBadge("已断开 · 重连中", "warn");
    clearTimeout(state.reconnectTimer);
    state.reconnectTimer = setTimeout(() => {
      state.reconnectMs = Math.min(state.reconnectMs * 1.8, 15000);
      connectRelay();
    }, state.reconnectMs);
  };
}

function rpcCall(msgObj) {
  const reqId = `m_${randomHex(6)}`;
  return new Promise((resolve, reject) => {
    state.pendingRpcs.set(reqId, { resolve, reject });
    sendEncrypted({ ...msgObj, req_id: reqId }).catch((err) => {
      state.pendingRpcs.delete(reqId);
      reject(err);
    });
  });
}

async function sendDecisionChoice(targetKind, targetId, choice) {
  try {
    await sendEncrypted({
      req_id: `d_${randomHex(6)}`,
      op: "decision",
      target_kind: targetKind,
      target_id: targetId,
      choice,
    });
  } catch (err) {
    renderOutboundEvent({ kind: "digest_notice", title: "提交失败", items: [err.message] });
  }
}

async function uploadEncryptedFile(file) {
  const CHUNK_SIZE = 192 * 1024;
  const buf = new Uint8Array(await file.arrayBuffer());
  const totalChunks = Math.max(1, Math.ceil(buf.length / CHUNK_SIZE));
  const uploadId = `up_${randomHex(6)}`;
  for (let i = 0; i < totalChunks; i += 1) {
    const slice = buf.slice(i * CHUNK_SIZE, (i + 1) * CHUNK_SIZE);
    let bin = "";
    for (let j = 0; j < slice.length; j += 1) bin += String.fromCharCode(slice[j]);
    const resp = await rpcCall({
      op: "upload_chunk",
      upload_id: uploadId,
      filename: file.name,
      mime_type: file.type || "application/octet-stream",
      chunk_index: i,
      total_chunks: totalChunks,
      chunk_b64: btoa(bin),
    });
    if (resp.attachment) {
      state.pendingAttachments.push(resp.attachment);
      renderAttachStrip();
    }
  }
}

async function refreshTargetsModal() {
  els.targetsList.replaceChildren();
  const loading = document.createElement("div");
  loading.className = "muted";
  loading.textContent = "加载中...";
  els.targetsList.appendChild(loading);
  try {
    const resp = await rpcCall({ op: "control", action: "list_targets", args: {} });
    els.targetsList.replaceChildren();
    const ev = (resp.events || [])[0];
    const items = ev && ev.items ? ev.items : ["* main"];
    for (const line of items) {
      const active = line.startsWith("* ");
      const cleaned = line.replace(/^\*\s+|\s+$/, "").trim();
      const targetTok = cleaned.startsWith("main") ? "main" : cleaned.split(/\s+/)[0].replace(/^\[|\]$/g, "");
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `target-row ${active ? "target-row-active" : ""}`;
      btn.textContent = line;
      btn.addEventListener("click", async () => {
        await sendEncrypted({
          req_id: `f_${randomHex(6)}`,
          op: "control",
          action: "switch_target",
          args: { target: targetTok },
        });
        els.targetsDialog.close();
      });
      els.targetsList.appendChild(btn);
    }
  } catch (err) {
    els.targetsList.textContent = `加载失败: ${err.message}`;
  }
}

function showChatView() {
  els.pairView.hidden = true;
  els.chatView.hidden = false;
  els.btnTargets.hidden = false;
  els.btnDecisions.hidden = false;
}

function showPairView() {
  els.pairView.hidden = false;
  els.chatView.hidden = true;
  els.btnTargets.hidden = true;
  els.btnDecisions.hidden = true;
  setStatusBadge("未配对", "offline");
}

els.pairForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  els.pairError.hidden = true;
  els.btnPairSubmit.disabled = true;
  try {
    const offer = parseOfferInput(els.pairCodeInput.value);
    const saved = await executePairing(offer, els.deviceNameInput.value.trim());
    state.pairing = saved;
    showChatView();
    connectRelay();
  } catch (err) {
    els.pairError.textContent = err.message || String(err);
    els.pairError.hidden = false;
  } finally {
    els.btnPairSubmit.disabled = false;
  }
});

els.composer.addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = els.msgInput.value.trim();
  const isSlash = text.startsWith("/") && !text.slice(1).split(" ")[0].includes("/");
  const attachments = [...state.pendingAttachments];
  if (!text && !attachments.length) return;
  els.msgInput.value = "";

  try {
    if (isSlash) {
      const [cmd, ...rest] = text.split(/\s+/);
      const arg = rest.join(" ").trim();
      if (cmd === "/help") {
        renderOutboundEvent({
          kind: "digest_notice",
          title: "移动端斜杠命令",
          items: [
            "/status · 查看状态",
            "/sync [--no-recommend] · 拉取信息源",
            "/targets · 打开焦点与 Worker 列表",
            "/focus <main|worker_id> · 切换交互焦点",
            "/handoff <channel> [target] [--release] · 跨端接力",
            "/decisions [run] · 查看或触发决策推荐",
            "/approvals · 查看待审批工单",
            "/models · 查看已配置模型",
            "/cancel · 取消待确认动作",
          ],
        });
        return;
      }
      if (cmd === "/focus" && !arg) {
        renderOutboundEvent({ kind: "digest_notice", title: "用法提示", items: ["用法: /focus <main|worker_id>"] });
        return;
      }
      if (cmd === "/handoff" && !rest[0]) {
        renderOutboundEvent({ kind: "digest_notice", title: "用法提示", items: ["用法: /handoff <target_channel> [worker_id] [--release]"] });
        return;
      }
      addUserBubble(text, []);
      if (cmd === "/status") {
        await sendEncrypted({ req_id: `c_${randomHex(6)}`, op: "control", action: "status", args: {} });
        return;
      }
      if (cmd === "/sync") {
        await sendEncrypted({ req_id: `c_${randomHex(6)}`, op: "control", action: "sync", args: { no_recommend: rest.includes("--no-recommend") } });
        return;
      }
      if (cmd === "/targets") {
        els.targetsDialog.showModal();
        await refreshTargetsModal();
        return;
      }
      if (cmd === "/focus") {
        await sendEncrypted({ req_id: `c_${randomHex(6)}`, op: "control", action: "switch_target", args: { target: rest[0] } });
        return;
      }
      if (cmd === "/handoff") {
        await sendEncrypted({
          req_id: `c_${randomHex(6)}`,
          op: "control",
          action: "handoff",
          args: { to_channel: rest[0], target: rest[1] && !rest[1].startsWith("--") ? rest[1] : "", release: rest.includes("--release") },
        });
        return;
      }
      if (cmd === "/decisions") {
        await sendEncrypted({
          req_id: `c_${randomHex(6)}`,
          op: "control",
          action: arg === "run" || arg === "--run" ? "recommend" : "list_decisions",
          args: {},
        });
        return;
      }
      if (cmd === "/approvals") {
        await sendEncrypted({ req_id: `c_${randomHex(6)}`, op: "control", action: "list_approvals", args: {} });
        return;
      }
      if (cmd === "/models") {
        await sendEncrypted({ req_id: `c_${randomHex(6)}`, op: "control", action: "list_models", args: {} });
        return;
      }
      if (cmd === "/cancel") {
        await sendEncrypted({ req_id: `c_${randomHex(6)}`, op: "control", action: "cancel_pending", args: {} });
        return;
      }
      if (cmd === "/flush") {
        await sendEncrypted({ req_id: `c_${randomHex(6)}`, op: "control", action: "flush", args: {} });
        return;
      }
      renderOutboundEvent({
        kind: "digest_notice",
        title: "未知命令",
        items: [`不支持的斜杠命令: ${cmd}（输入 /help 查看可用命令）`],
      });
      return;
    }

    // Full-duplex Barge-in Steering: if a reply is still streaming, mark it interrupted & steer!
    if (state.activeReqId) {
      const prevId = state.activeReqId;
      state.interruptedReqs.add(prevId);
      const prevStream = state.streamsByReq.get(prevId);
      state.streamsByReq.delete(prevId);
      if (prevStream) {
        prevStream.textEl.textContent = prevStream.hasText
          ? `${prevStream.textEl.textContent}\n[已打断转向]`
          : "[已打断转向]";
      }
    }

    state.pendingAttachments = [];
    renderAttachStrip();
    addUserBubble(text, attachments);
    const reqId = `t_${randomHex(6)}`;
    state.activeReqId = reqId;
    state.streamsByReq.set(reqId, createStreamingAssistantBubble());
    els.btnSend.hidden = false;
    els.btnStop.hidden = false;
    await sendEncrypted({ req_id: reqId, op: "chat", text, attachments });
  } catch (err) {
    renderOutboundEvent({ kind: "digest_notice", title: "发送失败", items: [err.message] });
    els.btnSend.hidden = false;
    els.btnStop.hidden = true;
  }
});

els.btnStop.addEventListener("click", async () => {
  if (!state.activeReqId) return;
  const tid = state.activeReqId;
  state.activeReqId = null;
  state.interruptedReqs.add(tid);
  const prevStream = state.streamsByReq.get(tid);
  state.streamsByReq.delete(tid);
  if (prevStream) {
    prevStream.textEl.textContent = prevStream.hasText
      ? `${prevStream.textEl.textContent}\n[已停止]`
      : "[已停止]";
  }
  els.btnSend.hidden = false;
  els.btnStop.hidden = true;
  try {
    await sendEncrypted({ req_id: `x_${randomHex(6)}`, op: "cancel_req", target_req_id: tid });
  } catch (_err) {
    // ignore
  }
});

els.fileInput.addEventListener("change", async () => {
  const file = els.fileInput.files && els.fileInput.files[0];
  els.fileInput.value = "";
  if (!file) return;
  try {
    await uploadEncryptedFile(file);
  } catch (err) {
    renderOutboundEvent({ kind: "digest_notice", title: "附件上传失败", items: [err.message] });
  }
});

els.btnTargets.addEventListener("click", async () => {
  els.targetsDialog.showModal();
  await refreshTargetsModal();
});
els.btnRefreshTargets.addEventListener("click", () => refreshTargetsModal());

els.btnDecisions.addEventListener("click", async () => {
  try {
    await sendEncrypted({ req_id: `ld_${randomHex(6)}`, op: "control", action: "list_decisions", args: {} });
  } catch (err) {
    renderOutboundEvent({ kind: "digest_notice", title: "获取失败", items: [err.message] });
  }
});

els.btnConfirmPending.addEventListener("click", async () => {
  const aid = state.pendingAction ? state.pendingAction.action_id : "";
  await sendEncrypted({ req_id: `cf_${randomHex(6)}`, op: "control", action: "confirm_action", args: aid ? { action_id: aid } : {} });
});

els.btnCancelPending.addEventListener("click", async () => {
  await sendEncrypted({ req_id: `cc_${randomHex(6)}`, op: "control", action: "cancel_action", args: {} });
});

els.btnSettings.addEventListener("click", () => {
  const lines = [
    `设备 ID: ${state.identity ? state.identity.deviceId : "-"}`,
    `主机 ID: ${state.pairing ? state.pairing.hostId : "未配对"}`,
    `频道 ID: ${state.pairing ? state.pairing.channelId : "-"}`,
    `中继地址: ${state.pairing ? state.pairing.relayUrl : "-"}`,
    `当前模型: ${state.activeModel || "-"}`,
    `加密套件: P-256 ECDSA + Ephemeral ECDH + HKDF-SHA256 + AES-256-GCM`,
  ];
  els.settingsInfo.textContent = lines.join("\n");
  els.settingsDialog.showModal();
});

els.btnUnpair.addEventListener("click", () => {
  els.settingsDialog.close();
  els.confirmUnpairDialog.showModal();
});

els.confirmUnpairDialog.addEventListener("close", async () => {
  const choice = els.confirmUnpairDialog.returnValue;
  els.confirmUnpairDialog.returnValue = "";
  if (choice !== "confirm") return;
  clearTimeout(state.reconnectTimer);
  if (state.ws) state.ws.close();
  state.ws = null;
  state.session = null;
  state.pairing = null;
  await idbClearAll();
  els.timeline.replaceChildren();
  showPairView();
});

async function bootstrap() {
  if ("serviceWorker" in navigator) {
    let swUrl = "/sw.js";
    if (window.trustedTypes && typeof window.trustedTypes.createPolicy === "function") {
      try {
        const swPolicy = window.trustedTypes.createPolicy("praxis-sw", {
          createScriptURL: (input) => {
            if (input === "/sw.js") return input;
            throw new TypeError("Disallowed script URL");
          },
        });
        swUrl = swPolicy.createScriptURL("/sw.js");
      } catch {
        // Fallback if policy already exists or unsupported
      }
    }
    navigator.serviceWorker.register(swUrl).catch(() => {});
  }
  state.identity = await getOrCreateIdentity();

  // Auto-read #pair=... fragment and IMMEDIATELY scrub it from browser URL/history!
  let hasPairFragment = false;
  if (window.location.hash && window.location.hash.includes("pair=")) {
    hasPairFragment = true;
    els.pairCodeInput.value = window.location.hash;
    window.history.replaceState(null, "", window.location.pathname);
  }

  const saved = await idbGet("host_pairing");
  if (!hasPairFragment && saved && saved.relayUrl && saved.hostId && saved.hostPubB64) {
    state.pairing = saved;
    showChatView();
    connectRelay();
  } else {
    showPairView();
  }
}

document.addEventListener("visibilitychange", () => {
  if (document.visibilityState !== "visible" || !state.pairing) return;
  if (!state.ws || state.ws.readyState !== WebSocket.OPEN) {
    state.reconnectMs = 1000;
    connectRelay();
    return;
  }
  if (state.session && !state.activeReqId) {
    sendEncrypted({ req_id: `h_${randomHex(6)}`, op: "history" }).catch(() => {});
  }
});

bootstrap();
