// serve/web/profiler.js - the Expert Profiler page: the engine's accumulated MoE routing statistics.
// The engine (maya-ds4, with MAYA_DS4_PROFILER=1 or a PROFILE-SET line while serving) records every routing
// as it infers and persists them to <pack>/expert-stats.bin; serve/profiler.py reads that file for these
// endpoints. The page: the run's numbers, a heatmap of every routed expert in every MoE layer with filters,
// metrics and a low-usage threshold for pruning candidates, the JSON/CSV exports and the clear. Bookkeeping
// only: clearing resets the counts, never the model.
import {html, useEffect, useRef, useState} from "./preact.js";
import {headers, fmt, isPhone, store} from "./lib.js";
import {S, emit, toast, confirmDialog} from "./state.js";
import {setSide} from "./sidebar.js";
import {newChat} from "./chats.js";
import {Icon} from "./ui.js";

const METRICS = [["count", "Activation count"], ["freq", "Activation frequency"], ["wavg", "Average router weight"],
                 ["wsum", "Cumulative router weight"], ["wmax", "Max router weight"]];
const FILTERS = [["all", "All experts"], ["never", "Never used"], ["rare", "Rarely used"], ["frequent", "Frequently used"],
                 ["prefill", "Prefill only"], ["gen", "Generation only"], ["combined", "Combined usage"]];
// the graduated scale, soft grey (never) to red (extremely high); dark grey is "no data", never "zero"
const SCALE = ["#cdd2dc", "#1e5fa8", "#19b6c9", "#3fae4a", "#e8c832", "#e8862a", "#d93a2b"];
const SCALE_LBL = ["never", "rare", "low", "moderate", "above avg", "high", "very high"];
const NODATA = "#3a3f4a";
const BUCKETS = [0.02, 0.08, 0.2, 0.45, 0.75];   // ratio-to-layer-max stops between the scale colours
const GLOW_S = 3;                                 // a cell stays lit this long after its last routing

async function jget(path) {
  const r = await fetch(path, {headers: headers()});
  if (!r.ok) {
    let m = "HTTP " + r.status;
    try { m = (await r.json()).error.message || m; } catch { /* the body was not JSON */ }
    throw new Error(m);
  }
  return r.json();
}
async function jpost(path, body) {
  const r = await fetch(path, {method: "POST", headers: {...headers(), "Content-Type": "application/json"},
                               body: JSON.stringify(body || {})});
  if (!r.ok) {
    let m = "HTTP " + r.status;
    try { m = (await r.json()).error.message || m; } catch { /* the body was not JSON */ }
    throw new Error(m);
  }
  return r.json();
}

const dur = (secs) => {
  if (!secs || secs < 0) return "–";
  const d = Math.floor(secs / 86400), h = Math.floor((secs % 86400) / 3600), m = Math.floor((secs % 3600) / 60);
  return d ? `${d}d ${h}h` : h ? `${h}h ${m}m` : `${m}m`;
};
const when = (epoch) => epoch ? new Date(epoch * 1000).toLocaleString([], {month: "short", day: "numeric",
  hour: "2-digit", minute: "2-digit"}) : "never";

export function ProfilerPage() {
  const phone = isPhone();
  const [st, setSt] = useState(null);
  const [hm, setHm] = useState(null);
  const [err, setErr] = useState("");
  const [metric, setMetric] = useState(store.get("prof-metric", "count"));
  const [filter, setFilter] = useState(store.get("prof-filter", "all"));
  const [thresh, setThresh] = useState(store.get("prof-thresh", 1.0));
  const [zoom, setZoom] = useState(store.get("prof-zoom", 14));
  const [tip, setTip] = useState(null);
  const gridRef = useRef(null), axisRef = useRef(null), labRef = useRef(null), scrollRef = useRef(null);
  const lastUpd = useRef(0), glowRef = useRef(false), srvRef = useRef(0), threshRef = useRef(thresh);
  const [pulse, setPulse] = useState(0);
  threshRef.current = thresh;

  const srvNow = (s, t0) => (s.now ? s.now + (Date.now() - t0) / 1000 : Math.floor(Date.now() / 1000));
  const load = async (heat) => {
    try {
      const t0 = Date.now();
      const s = await jget("/api/profiler/status?rare=" + encodeURIComponent(threshRef.current));
      srvRef.current = srvNow(s, t0);
      setSt(s); setErr("");
      lastUpd.current = s.exists ? s.updated_at : 0;
      if (heat && s.exists) setHm(await jget("/api/profiler/heatmap"));
      else if (!s.exists) setHm(null);
    } catch (e) { setErr(e.message); }
  };
  useEffect(() => {
    load(true);
    const t = setInterval(() => {
      const t0 = Date.now();
      jget("/api/profiler/status?rare=" + encodeURIComponent(threshRef.current))
        .then((s) => {
          srvRef.current = srvNow(s, t0);
          setSt(s); setErr("");
          if (!s.exists) { setHm(null); lastUpd.current = 0; return; }
          if (s.updated_at !== lastUpd.current) {
            lastUpd.current = s.updated_at;
            jget("/api/profiler/heatmap").then(setHm).catch((e) => setErr(e.message));
          } else if (glowRef.current) setPulse((p) => p + 1);
        })
        .catch((e) => setErr(e.message));
    }, 1000);
    return () => clearInterval(t);
  }, []);
  useEffect(() => { const t = setTimeout(() => load(false), 350); return () => clearTimeout(t); }, [thresh]);

  const pick = (k, v, set) => { set(v); store.set(k, v); emit(); };

  // ---- the actions
  const toggle = async () => {
    try {
      const on = !(st && st.enabled);
      const r = await jpost("/api/profiler/enable", {enabled: on});
      toast("success", on ? "Profiling is on" : "Profiling is off",
            r.sent ? "The engine saves at once." : "Queued: the engine applies it between requests.", 5000);
      await load(true);
    } catch (e) { toast("error", "Not switched", e.message, 6000); }
  };
  const clear = async () => {
    if (!await confirmDialog("Clear expert profiling data?",
        "<p>All accumulated statistics for this model will be permanently reset. The model itself will not be modified.</p>",
        "Clear", true)) return;
    try {
      const r = await jpost("/api/profiler/clear", {});
      toast("success", "Profile cleared", r.sent ? "The counts start from zero; the model is untouched."
                                                 : "Queued: the engine applies it between requests.", 6000);
      await load(true);
    } catch (e) { toast("error", "Not cleared", e.message, 6000); }
  };

  // ---- the heatmap's drawing
  useEffect(() => {
    const g = gridRef.current, a = axisRef.current, lb = labRef.current;
    if (!g || !a || !lb || !hm) return;
    const cell = zoom, nl = hm.n_layers, ne = hm.n_experts, toks = hm.total_tokens || 0;
    const W = nl * cell, H = ne * cell;   // layers across the top (40 columns), experts down the side
    g.width = W; g.height = H; a.width = W; a.height = 18; lb.width = 46; lb.height = H;
    const gc = g.getContext("2d"), ac = a.getContext("2d"), lc = lb.getContext("2d");
    gc.clearRect(0, 0, W, H); ac.clearRect(0, 0, W, 18); lc.clearRect(0, 0, 46, H);
    // the value of a cell for the chosen metric and phase filter
    const val = (i) => {
      const act = filter === "prefill" ? hm.prefills[i] : filter === "gen" ? hm.gens[i] : hm.acts[i];
      switch (metric) {
        case "freq": return toks ? act / toks : 0;
        case "wavg": return hm.acts[i] ? hm.wsums[i] / hm.acts[i] : 0;
        case "wsum": return hm.wsums[i];
        case "wmax": return hm.wmaxs[i];
        default: return act;
      }
    };
    // per-layer maxima: each layer is graded against its own busiest expert (hover shows the exact numbers,
    // which are comparable between layers)
    const lmax = new Float64Array(nl);
    for (let l = 0; l < nl; ++l) {
      let mx = 0;
      for (let e = 0; e < ne; ++e) { const v = val(l * ne + e); if (v > mx) mx = v; }
      lmax[l] = mx;
    }
    // the filter's verdict per expert: never / rarely (under the threshold) / frequent (a layer's top quartile) /
    // prefill / generation / combined
    const cut = thresh / 100;
    const q = new Uint8Array(nl * ne);   // 1 = passes the filter
    if (filter === "frequent") {
      for (let l = 0; l < nl; ++l) {
        const row = [];
        for (let e = 0; e < ne; ++e) row.push([hm.acts[l * ne + e], e]);
        row.sort((x, y) => y[0] - x[0]);
        const top = new Set(row.slice(0, Math.max(1, Math.ceil(ne / 4))).map((r) => r[1]));
        for (let e = 0; e < ne; ++e) q[l * ne + e] = top.has(e) ? 1 : 0;
      }
    } else {
      for (let i = 0; i < nl * ne; ++i) {
        const act = hm.acts[i], f = toks ? act / toks : 0;
        q[i] = filter === "all" ? 1
             : filter === "never" ? (act === 0 ? 1 : 0)
             : filter === "rare" ? (act > 0 && f < cut ? 1 : 0)
             : filter === "prefill" ? (hm.prefills[i] > 0 ? 1 : 0)
             : filter === "gen" ? (hm.gens[i] > 0 ? 1 : 0)
             : filter === "combined" ? (act > 0 ? 1 : 0) : 1;
      }
    }
    const color = (i, l) => {
      const act = hm.acts[i];
      if (act === 0) return SCALE[0];                       // never used: collected, and it never fired
      const v = val(i);
      if (v <= 0) return NODATA;                            // activated, but this metric has no value for it
      const r = lmax[l] > 0 ? v / lmax[l] : 0;
      let k = 1;
      while (k < BUCKETS.length && r >= BUCKETS[k - 1]) ++k;
      return SCALE[Math.min(k, SCALE.length - 1)];
    };
    for (let l = 0; l < nl; ++l) {
      for (let e = 0; e < ne; ++e) {
        const i = l * ne + e;
        gc.globalAlpha = q[i] ? 1 : 0.12;
        gc.fillStyle = color(i, l);
        gc.fillRect(l * cell, e * cell, cell - (cell > 3 ? 1 : 0), cell - (cell > 3 ? 1 : 0));
      }
    }
    gc.globalAlpha = 1;
    // the cells the model routed in the last GLOW_S seconds of server time: lit white over their colour
    const nowS = srvRef.current || Math.floor(Date.now() / 1000);
    const s2 = cell - (cell > 3 ? 1 : 0);
    const lit = [];
    for (let i = 0; i < nl * ne; ++i) {
      if (!q[i]) continue;
      const last = hm.lasts[i];
      if (last && nowS - last <= GLOW_S) lit.push(i);
    }
    glowRef.current = lit.length > 0;
    if (lit.length) {
      gc.beginPath();
      for (const i of lit) {
        const l = Math.floor(i / ne), e = i - l * ne;
        gc.rect(l * cell + 0.5, e * cell + 0.5, s2 - 1, s2 - 1);
      }
      gc.globalAlpha = 0.4;
      gc.fillStyle = "#ffffff";
      gc.fill();
      gc.globalAlpha = 1;
      gc.strokeStyle = "rgba(255, 255, 255, 0.9)";
      gc.lineWidth = 1;
      gc.stroke();
    }
    // the layer numbers along the top, the expert numbers down the left
    ac.fillStyle = "#8b91a0"; ac.font = "9px system-ui, sans-serif"; ac.textAlign = "center";
    const step = Math.max(1, Math.ceil(12 / cell));
    for (let l = 0; l < nl; l += step) ac.fillText(String(l), l * cell + cell / 2, 12);
    lc.fillStyle = "#8b91a0"; lc.font = "9px system-ui, sans-serif"; lc.textAlign = "right";
    const estep = Math.max(1, Math.ceil(11 / cell));
    for (let e = 0; e < ne; e += estep) lc.fillText(String(e), 40, e * cell + cell / 2 + 3);
  }, [hm, metric, filter, thresh, zoom, pulse]);

  // ---- the hover tooltip
  const onMove = (ev) => {
    const g = gridRef.current;
    if (!g || !hm) return;
    const r = g.getBoundingClientRect();
    const l = Math.floor((ev.clientX - r.left) / zoom), e = Math.floor((ev.clientY - r.top) / zoom);
    if (l < 0 || e < 0 || l >= hm.n_layers || e >= hm.n_experts) { setTip(null); return; }
    setTip({x: ev.clientX, y: ev.clientY, l, e, i: l * hm.n_experts + e});
  };

  const stat = (label, value, sub) => html`<div class="prof-tile"><span class="prof-tile__l">${label}</span>
    <span class="prof-tile__v">${value}</span>${sub ? html`<span class="prof-tile__s">${sub}</span>` : null}</div>`;

  const tipBox = () => {
    if (!tip || !hm) return null;
    const i = tip.i, toks = hm.total_tokens || 0, act = hm.acts[i];
    const rows = [["Layer / expert", `${tip.l} / ${tip.e}`],
      ["Activations", fmt(act)], ["  prefill", fmt(hm.prefills[i])], ["  generation", fmt(hm.gens[i])],
      ["Frequency", toks ? (100 * act / toks).toFixed(3) + "%" : "–"],
      ["Router weight Σ", fmt(hm.wsums[i], 4)], ["  average", hm.acts[i] ? fmt(hm.wsums[i] / hm.acts[i], 4) : "–"],
      ["  max / min", `${fmt(hm.wmaxs[i], 4)} / ${fmt(hm.wmins[i], 4)}`],
      ["Last activated", when(hm.lasts[i])]];
    const x = Math.min(tip.x + 14, innerWidth - 240), y = Math.min(tip.y + 14, innerHeight - 260);
    return html`<div class="prof-tip" style=${`left:${x}px;top:${y}px`}>
      ${rows.map(([k, v]) => html`<div class="prof-tip__r" key=${k}><span>${k}</span><b>${v}</b></div>`)}</div>`;
  };

  return html`<main class="prof">
    ${phone ? html`<header class="chat-head chat-head--float">
        <button type="button" class="glass-btn" aria-label="Chats" onClick=${() => { S.drawer = true; emit(); }}><${Icon} name="menu"/></button>
        <span class="model-btn model-btn--phone">Expert Profiler</span>
        <button type="button" class="glass-btn" aria-label="New chat" onClick=${newChat}><${Icon} name="new-chat"/></button></header>`
      : !S.sideOpen ? html`<header class="chat-head"><div class="chat-head__left">
        <button type="button" class="icon-btn" aria-label="Open the sidebar" title="Open the sidebar" onClick=${() => setSide(true)}><${Icon} name="panel-left"/></button>
        <button type="button" class="icon-btn" aria-label="New chat" title="New chat" onClick=${newChat}><${Icon} name="new-chat"/></button></div></header>` : null}
    <div class="prof__scroll"><div class="prof__page">
      <div class="prof__head">
        <h2 class="prof__title">Expert Profiler</h2>
        <span class="prof__sub">The engine's routing, recorded as it infers: which experts fire, how often, with what
          router weights - for finding the ones a pruning tool could drop. The model itself is never touched.</span>
      </div>
      ${err ? html`<p class="card__note prof__err">${err}</p>` : null}
      ${st && !st.exists ? html`<div class="card"><div class="card__head"><span class="card__title">No profile data yet</span></div>
        <p class="card__note">The engine has not saved any routing statistics. Turn profiling on and run the model -
          the numbers arrive as it runs: the grid refreshes every second and the cells it routes light up.</p></div>` : null}
      ${st && st.exists ? html`<div class="prof-stats">
        ${stat("Model", st.model || "–", st.engine_running ? "engine running" : "engine not running")}
        ${stat("Profiling", st.enabled ? "on" : "off", st.enabled ? "recording routing" : "the engine is not recording")}
        ${stat("MoE layers", fmt(st.n_layers), fmt(st.n_experts) + " routed experts each" + (st.n_mtp_excluded ? ` (drafter's ${st.n_mtp_excluded} excluded)` : ""))}
        ${stat("Total tokens", fmt(st.total_tokens), `${fmt(st.prefill_tokens)} prefill · ${fmt(st.gen_tokens)} generation`)}
        ${stat("Requests", fmt(st.requests), st.k_exp ? `${st.k_exp} experts a token` : "")}
        ${stat("Duration", dur(st.updated_at - st.started_at), `since ${when(st.started_at)}`)}
        ${stat("Never activated", fmt(st.never_used), `${st.never_pct}% of ${fmt(st.total_experts)} experts`)}
        ${stat(`Rarely used (<${thresh}%)`, fmt(st.rarely_used), "potential pruning candidates")}
        ${stat("Last saved", when(st.updated_at), "")}
      </div>` : null}
      ${st && st.exists ? html`<div class="prof-controls">
        <label class="prof-ctl"><span>Metric</span>
          <select value=${metric} onChange=${(e) => pick("prof-metric", e.target.value, setMetric)}>
            ${METRICS.map(([k, v]) => html`<option value=${k} key=${k}>${v}</option>`)}</select></label>
        <label class="prof-ctl"><span>Filter</span>
          <select value=${filter} onChange=${(e) => pick("prof-filter", e.target.value, setFilter)}>
            ${FILTERS.map(([k, v]) => html`<option value=${k} key=${k}>${v}</option>`)}</select></label>
        <label class="prof-ctl prof-ctl--thresh"><span>Rare below</span>
          <input type="range" min="0.1" max="10" step="0.1" value=${thresh}
            onInput=${(e) => setThresh(+e.target.value)} onChange=${(e) => pick("prof-thresh", +e.target.value, setThresh)}/>
          <b>${thresh}%</b> of tokens</label>
        <label class="prof-ctl"><span>Cell</span>
          <button type="button" class="btn btn--secondary btn--sm" aria-label="Smaller cells"
            onClick=${() => pick("prof-zoom", Math.max(6, zoom - 2), setZoom)}>−</button>
          <b>${zoom}px</b>
          <button type="button" class="btn btn--secondary btn--sm" aria-label="Bigger cells"
            onClick=${() => pick("prof-zoom", Math.min(28, zoom + 2), setZoom)}>+</button></label>
        <span class="prof-controls__acts">
          <button type="button" class=${`btn btn--sm ${st.enabled ? "btn--secondary" : "btn--primary"}`} onClick=${toggle}>
            ${st.enabled ? "Turn profiling off" : "Turn profiling on"}</button>
          <button type="button" class="btn btn--secondary btn--sm" onClick=${() => load(true)}>Refresh</button>
          <a class="btn btn--secondary btn--sm" href="/api/profiler/export?format=json" download>Export JSON</a>
          <a class="btn btn--secondary btn--sm" href="/api/profiler/export?format=csv" download>Export CSV</a>
          <button type="button" class="btn btn--danger btn--sm" onClick=${clear}>Clear profile</button></span>
      </div>` : null}
      ${hm ? html`<div class="card prof-card">
        <div class="card__head"><span class="card__title">The routed experts</span>
          <span class="card__sub">columns: MoE layers · rows: experts · ${METRICS.find((m) => m[0] === metric)[1]} ·
            colours graded per layer against its busiest expert (hover a cell for the exact numbers)</span></div>
        <div class="prof-heat">
          <canvas class="prof-heat__labels" ref=${labRef} aria-hidden="true"></canvas>
          <div class="prof-heat__scroll" ref=${scrollRef}>
            <canvas class="prof-heat__axis" ref=${axisRef} aria-hidden="true"></canvas>
            <canvas class="prof-heat__grid" ref=${gridRef} onMouseMove=${onMove} onMouseLeave=${() => setTip(null)}></canvas>
          </div>
        </div>
        <div class="prof-legend">
          <span class="prof-legend__scale">
            <span class="prof-legend__bar">${SCALE.map((c) => html`<i style=${`background:${c}`} key=${c}></i>`)}</span>
            <span class="prof-legend__lbls">${SCALE_LBL.map((t) => html`<span key=${t}>${t}</span>`)}</span>
          </span>
          <span class="prof-legend__gap"><i style=${`background:${NODATA}`}></i> no data for this metric</span>
          <span class="prof-legend__gap">dimmed: outside the filter</span>
        </div>
        <p class="card__note">Low usage does not mean an expert can safely be removed - it is a candidate list for
          an external pruning tool, not a verdict. Weights cover the host-routed paths (the decode worker and the
          host-routed path); the flow path's prefill routing stays on the device, so prefill contributes counts
          but not weights.</p>
      </div>` : null}
    </div></div>
    ${tipBox()}
  </main>`;
}