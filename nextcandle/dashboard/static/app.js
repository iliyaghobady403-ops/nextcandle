"use strict";
const $ = (id) => document.getElementById(id);
const fmt = (x, d = 2) => (x === null || x === undefined || Number.isNaN(x)) ? "-" : Number(x).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const fmtPrice = (x) => x >= 1000 ? fmt(x, 2) : x >= 1 ? fmt(x, 4) : fmt(x, 6);
const hhmm = (ms) => new Date(ms).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
const signed = (x, d = 2) => (x > 0 ? "+" : "") + fmt(x, d);
let S = null, lastTarget = null, skew = 0;

async function poll() {
  try {
    const r = await fetch("/api/state", { cache: "no-store" });
    S = await r.json();
    skew = S.server_ms - Date.now();
    render();
  } catch (e) {
    $("m-status").textContent = "dashboard lost the bot";
  }
}

function render() {
  $("m-market").textContent = S.symbol + " " + S.interval;
  $("m-broker").textContent = S.broker;
  const ai = $("m-ai");
  ai.textContent = S.ai_enabled ? (S.ai_name + " " + (S.ai_model || "")) : "rules only (AI off)";
  ai.dataset.off = S.ai_enabled ? "0" : "1";
  ai.title = S.ai_note || "";
  $("m-status").textContent = S.status;
  if (S.price) $("price").textContent = fmtPrice(S.price);
  const c = S.candles;
  if (c && c.length > 1) {
    const prev = c[c.length - 1][1];
    const ch = (S.price / prev - 1) * 100;
    $("price-chg").textContent = signed(ch, 2) + "% this candle";
  }
  renderCall();
  renderScores();
  renderTrades();
  renderEvents();
  drawChart();
  const stop = $("stop");
  stop.disabled = !!S.risk.killed;
  stop.textContent = S.risk.killed ? "Trading stopped" : "Stop opening trades";
}

function renderCall() {
  const d = S.last_decision;
  const sig = $("signal");
  if (d) {
    const label = d.signal === "NO_TRADE" ? "No trade" : d.signal === "BUY" ? "Buy" : "Sell";
    if (d.target !== lastTarget) { sig.classList.remove("fresh"); void sig.offsetWidth; sig.classList.add("fresh"); lastTarget = d.target; }
    sig.textContent = label;
    sig.dataset.sig = d.signal;
    $("conf-fill").style.width = Math.round((d.confidence || 0) * 100) + "%";
    $("conf-txt").textContent = "confidence " + Math.round((d.confidence || 0) * 100) + "%";
    $("reason").textContent = d.reason || "";
    const when = "for the candle opening " + hhmm(d.target);
    $("src").textContent = (d.source === "ensemble" ? "Rule ensemble" : d.source) + (d.latency_ms ? ", " + Math.round(d.latency_ms) + " ms" : "") + ", " + when + (d.timed_out ? ", answer came too late" : "");
    const votes = Object.entries(d.votes || {});
    $("votes").innerHTML = votes.map(([k, v]) => '<li><span title="' + escapeHtml(k) + '">' + k.split("(")[0].replace(/_/g, " ") + '</span><span class="v ' + (v > 0 ? "up" : v < 0 ? "down" : "none") + '">' + (v > 0 ? "up" : v < 0 ? "down" : "quiet") + "</span></li>").join("");
  }
  $("conf-min").style.left = Math.round(S.risk.min_confidence * 100) + "%";
  $("conf-min").title = "trades need at least " + Math.round(S.risk.min_confidence * 100) + "%";
}

function tick() {
  if (!S || !S.next_boundary) return;
  const now = Date.now() + skew;
  const step = S.interval_ms;
  let left = S.next_boundary - now;
  if (S.status.startsWith("replay")) left = 0;
  left = Math.max(0, left);
  const m = Math.floor(left / 60000), s = Math.floor((left % 60000) / 1000);
  $("countdown").textContent = String(m).padStart(2, "0") + ":" + String(s).padStart(2, "0");
  const pos = Math.min(1, Math.max(0, 1 - left / step));
  $("tl-now").style.left = (pos * 100).toFixed(2) + "%";
  $("tl-window").style.width = (S.lead_s * 1000 / step * 100).toFixed(2) + "%";
  $("tl-capture").textContent = "capture at -" + S.lead_s + " s";
}

function renderScores() {
  const rows = Object.entries(S.scores || {});
  const names = { ensemble: "Rule ensemble", rules: "Rules (shadow)", gemini: "Gemini", groq: "Groq", mock: "Mock AI" };
  $("scores").innerHTML = rows.length ? rows.map(([k, v]) => {
    const hr = v.hit_rate;
    const off = hr === null ? 0 : (hr - 0.5);
    const w = Math.min(50, Math.abs(off) * 200);
    const bar = '<span class="vsbar" title="center line is 50%"><i style="' + (off >= 0 ? "left:50%;" : "right:50%;") + "width:" + w + "%;background:" + (off >= 0 ? "var(--up)" : "var(--down)") + '"></i></span>';
    return "<tr><td>" + (names[k] || k) + "</td><td>" + v.calls + "</td><td>" + (hr === null ? "-" : fmt(hr * 100, 1) + "%") + '</td><td class="vs">' + bar + "</td></tr>";
  }).join("") : '<tr><td colspan="4" class="empty">Each call is scored when its candle closes.</td></tr>';
  const L = S.ledger || {};
  const pnl = $("pnl");
  pnl.textContent = signed(L.pnl || 0, 2);
  pnl.className = (L.pnl || 0) > 0 ? "pos" : (L.pnl || 0) < 0 ? "neg" : "";
  $("ntrades").textContent = (L.trades || 0) + (L.win_rate != null ? " (" + fmt(L.win_rate * 100, 0) + "% won)" : "");
  const b = S.balance || {};
  $("balance").textContent = b.cash !== undefined ? fmt(b.cash, 2) : Object.entries(b).slice(0, 2).map(([k, v]) => fmt(v, 2) + " " + k).join(", ") || "-";
  const dp = $("daypnl");
  dp.textContent = signed(S.risk.day_pnl, 2) + " / cap " + fmt(S.risk.daily_loss_cap, 0);
  dp.className = S.risk.day_pnl > 0 ? "pos" : S.risk.day_pnl < 0 ? "neg" : "";
}

function renderTrades() {
  const closes = {};
  for (const t of S.trades) if (t.kind === "close") closes[t.id] = t;
  const opens = S.trades.filter((t) => t.kind === "open").reverse();
  if (!opens.length) return;
  $("trades").innerHTML = opens.map((t) => {
    const c = closes[t.id];
    const pnl = c ? c.pnl : null;
    return "<tr><td>" + hhmm(t.entry_time) + '</td><td class="side-' + t.side + '">' + t.side.toLowerCase() + "</td><td>" + fmtPrice(t.entry_price) + "</td><td>" + (c ? fmtPrice(c.exit_price) : "open") + '</td><td class="' + (pnl > 0 ? "pos" : pnl < 0 ? "neg" : "") + '">' + (pnl === null ? "-" : signed(pnl, 4)) + "</td></tr>";
  }).join("");
}

function renderEvents() {
  $("events").innerHTML = (S.events || []).map((e) => '<li data-kind="' + e.kind + '"><time>' + hhmm(e.ts).slice(0, 5) + "</time><span>" + escapeHtml(e.text) + "</span></li>").join("");
}
function escapeHtml(s) { return String(s).replace(/[&<>"]/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[ch])); }

function ema(vals, n) {
  const out = []; const k = 2 / (n + 1); let e = null;
  vals.forEach((v, i) => { if (i < n - 1) { out.push(null); return; } if (e === null) { e = vals.slice(0, n).reduce((a, b) => a + b, 0) / n; } else { e = v * k + e * (1 - k); } out.push(e); });
  return out;
}

function drawChart() {
  const cv = $("chart");
  const all = S.candles || [];
  const c = all.slice(-Math.max(30, Math.floor(cv.clientWidth / 6)));
  if (c.length < 2) return;
  const dpr = window.devicePixelRatio || 1;
  const W = cv.clientWidth, H = cv.clientHeight;
  cv.width = W * dpr; cv.height = H * dpr;
  const g = cv.getContext("2d"); g.scale(dpr, dpr);
  const css = getComputedStyle(document.documentElement);
  const col = (v) => css.getPropertyValue(v).trim();
  const padR = 64, volH = Math.round(H * 0.16), top = 8, bottom = H - volH - 18;
  const n = c.length, cw = (W - padR) / n;
  const hi = Math.max(...c.map((k) => k[2])), lo = Math.min(...c.map((k) => k[3]));
  const y = (p) => top + (hi - p) / (hi - lo || 1) * (bottom - top);
  const vmax = Math.max(...c.map((k) => k[5])) || 1;
  g.font = "11px " + col("--sans");
  g.fillStyle = col("--ink-2"); g.strokeStyle = "#ecece4"; g.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const p = lo + (hi - lo) * i / 4, yy = Math.round(y(p)) + 0.5;
    g.beginPath(); g.moveTo(0, yy); g.lineTo(W - padR, yy); g.stroke();
    g.fillText(fmtPrice(p), W - padR + 6, yy + 4);
  }
  c.forEach((k, i) => {
    const x = i * cw + cw / 2;
    const up = k[4] >= k[1];
    const color = up ? col("--up") : col("--down");
    if (!k[6]) { g.fillStyle = col("--amber-wash"); g.fillRect(i * cw, top, cw, H - top - 18); }
    g.strokeStyle = color; g.beginPath(); g.moveTo(Math.round(x) + 0.5, y(k[2])); g.lineTo(Math.round(x) + 0.5, y(k[3])); g.stroke();
    const bt = y(Math.max(k[1], k[4])), bb = y(Math.min(k[1], k[4]));
    g.fillStyle = color; g.fillRect(x - cw * 0.35, bt, Math.max(1, cw * 0.7), Math.max(1, bb - bt));
    const vh = k[5] / vmax * (volH - 6);
    g.globalAlpha = 0.35; g.fillRect(x - cw * 0.35, H - 18 - vh, Math.max(1, cw * 0.7), vh); g.globalAlpha = 1;
  });
  const closes = c.map((k) => k[4]);
  [[9, "#2f6db5"], [21, col("--amber")]].forEach(([n2, color]) => {
    const e = ema(closes, n2); g.strokeStyle = color; g.lineWidth = 1.4; g.beginPath(); let started = false;
    e.forEach((v, i) => { if (v === null) return; const x = i * cw + cw / 2; started ? g.lineTo(x, y(v)) : g.moveTo(x, y(v)); started = true; }); g.stroke();
  });
  g.lineWidth = 1;
  const last = closes[n - 1], ly = Math.round(y(last)) + 0.5;
  g.setLineDash([3, 3]); g.strokeStyle = col("--ink"); g.beginPath(); g.moveTo(0, ly); g.lineTo(W - padR, ly); g.stroke(); g.setLineDash([]);
  g.fillStyle = col("--ink"); g.fillRect(W - padR + 2, ly - 9, padR - 4, 18);
  g.fillStyle = col("--paper"); g.fillText(fmtPrice(last), W - padR + 6, ly + 4);
  g.fillStyle = col("--ink-2");
  [0, Math.floor(n / 2), n - 1].forEach((i) => g.fillText(hhmm(c[i][0]).slice(0, 5), Math.min(i * cw, W - padR - 40), H - 4));
}

$("stop").addEventListener("click", async () => {
  if (!confirm("Stop opening new trades? Open trades still close on schedule.")) return;
  await fetch("/api/stop", { method: "POST" });
  poll();
});
window.addEventListener("resize", () => S && drawChart());
poll();
setInterval(poll, 1000);
setInterval(tick, 250);
