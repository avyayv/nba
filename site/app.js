// AvPM terminal: a hash-routed single page over the nightly JSON in data/ and the /api.
const TEAM_NAMES = {
  ATL: "Atlanta", BOS: "Boston", BKN: "Brooklyn", CHA: "Charlotte", CHI: "Chicago", CLE: "Cleveland",
  DAL: "Dallas", DEN: "Denver", DET: "Detroit", GSW: "Golden State", HOU: "Houston", IND: "Indiana",
  LAC: "LA Clippers", LAL: "LA Lakers", MEM: "Memphis", MIA: "Miami", MIL: "Milwaukee", MIN: "Minnesota",
  NOP: "New Orleans", NYK: "New York", OKC: "Oklahoma City", ORL: "Orlando", PHI: "Philadelphia", PHX: "Phoenix",
  POR: "Portland", SAC: "Sacramento", SAS: "San Antonio", TOR: "Toronto", UTA: "Utah", WAS: "Washington",
};
const OLD_TEAM_NAMES = { NJN: "New Jersey", NOH: "New Orleans", NOK: "New Orleans/OKC", SEA: "Seattle" };
const teamName = (abbr) => TEAM_NAMES[abbr] || OLD_TEAM_NAMES[abbr] || abbr;
const STAT_ORDER = ["minutes", "pts", "fg2a", "fg2_pct", "fg3a", "fg3_pct", "fta", "ft_pct", "pfd", "ast", "tov", "oreb", "dreb", "stl", "blk", "pf"];
const SHORT = { minutes: "MIN/G", pts: "PTS", fg2a: "2PA", fg2_pct: "2P%", fg3a: "3PA", fg3_pct: "3P%", fta: "FTA", ft_pct: "FT%", pfd: "FOULS DRAWN", ast: "AST", tov: "TOV", oreb: "OREB", dreb: "DREB", stl: "STL", blk: "BLK", pf: "FOULS" };
const KINDS = ["Highlights", "Dunks", "Three-Pointers", "Blocks", "Assists", "Steals", "Layups"];

const app = document.getElementById("app");
const tip = document.getElementById("tip");
const cache = new Map();
const getJSON = (url) => fetch(url).then(async (r) => { const body = await r.json().catch(() => ({})); if (!r.ok) throw new Error(body.error || `${url}: ${r.status}`); return body; });
const load = (path) => {
  if (!cache.has(path)) cache.set(path, getJSON(`data/${path}`));
  return cache.get(path);
};
// The night the site shows: "" for the latest build, else a past date (YYYY-MM-DD), whose
// pages the server builds at data/on/<date>/. It sticks as you move around, and pages that
// follow it keep it in their address (?date=), so a link shows the same night.
let asOf = "";
const at = (path) => load(asOf ? `on/${asOf}/${path}` : path);
const api = (path, params = {}) => {
  const q = new URLSearchParams(Object.entries(params).filter(([, v]) => v !== "" && v != null)).toString();
  return getJSON(`/api${path}${q ? `?${q}` : ""}`);
};

// ---------------------------------------------------------------- formatting
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const sg = (v, d = 2) => (v == null ? "–" : (v > 0 ? "+" : v < 0 ? "−" : " ") + Math.abs(v).toFixed(d));
const tone = (v) => (v == null ? "" : v > 0.005 ? "pos" : v < -0.005 ? "neg" : "");
const fx = (v, d = 1) => (v == null ? "–" : v.toFixed(d));
const int = (v) => (v == null ? "–" : Math.round(v).toLocaleString("en-US"));
const day = (iso, opts = { month: "short", day: "numeric" }) => new Date(`${iso.slice(0, 10)}T12:00:00`).toLocaleDateString("en-US", opts).toUpperCase();
const secs = (n) => `${Math.floor(n / 60)}:${String(Math.round(n % 60)).padStart(2, "0")}`;
const fold = (s) => s.normalize("NFD").replace(/[̀-ͯ]/g, "").toLowerCase();
const surname = (n) => { const w = n.split(" "); return /^(Jr\.?|Sr\.?|II|III|IV)$/.test(w.at(-1)) ? w.at(-2) : w.at(-1); };
const BLOCKS = "▁▂▃▄▅▆▇█";
const spark = (a, n = 16) => {
  const v = (a || []).filter((x) => x != null).slice(-n);
  if (v.length < 2) return "";
  const lo = Math.min(...v), hi = Math.max(...v);
  return v.map((x) => BLOCKS[Math.round(((x - lo) / (hi - lo || 1)) * 7)]).join("");
};
const blocks = (frac, w) => { const n = Math.max(0, Math.min(w, Math.round(frac * w))); return "█".repeat(n) + "░".repeat(w - n); };
// A diverging bar of block characters: negative grows left of the axis, positive right.
const diverge = (v, max, w = 12) => {
  const n = Math.min(w, Math.round((Math.abs(v) / max) * w));
  const left = v < 0 ? " ".repeat(w - n) + "█".repeat(n) : " ".repeat(w);
  const right = v > 0 ? "█".repeat(n) + " ".repeat(w - n) : " ".repeat(w);
  return `<span class="neg">${left}</span><span class="dim">│</span><span class="pos">${right}</span>`;
};
// A "?" that explains on hover or tap, instead of a sentence on the page.
const info = (text) => `<span class="info" tabindex="0" role="note" aria-label="${esc(text)}" data-tip="${esc(text)}">?</span>`;
const headshot = (id) => `https://cdn.nba.com/headshots/nba/latest/260x190/${id}.png`;

function niceTicks(lo, hi, n = 4) {
  const step0 = (hi - lo || 1) / n, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= step0);
  const t = [];
  for (let v = Math.floor(lo / step) * step; v <= Math.ceil(hi / step) * step + 1e-9; v += step) t.push(+v.toFixed(6));
  return t;
}

function showTip(html, e) {
  tip.innerHTML = html;
  tip.hidden = false;
  const r = tip.getBoundingClientRect();
  let x = e.clientX + 14, y = e.clientY + 14;
  if (x + r.width > innerWidth - 8) x = e.clientX - r.width - 14;
  if (y + r.height > innerHeight - 8) y = e.clientY - r.height - 14;
  tip.style.transform = `translate(${x}px, ${y}px)`;
}
const hideTip = () => { tip.hidden = true; };
const infoAt = (e) => e.target.closest?.(".info");
document.addEventListener("pointerover", (e) => { const i = infoAt(e); if (i) showTip(esc(i.dataset.tip), e); });
document.addEventListener("pointerout", (e) => { if (infoAt(e)) hideTip(); });
document.addEventListener("focusin", (e) => { const i = infoAt(e); if (i) { const r = i.getBoundingClientRect(); showTip(esc(i.dataset.tip), { clientX: r.right, clientY: r.bottom }); } });
document.addEventListener("focusout", (e) => { if (infoAt(e)) hideTip(); });

const tabs = (id, options, current) => `<span class="tabs" id="${id}">${options.map(([v, l]) => `<button type="button" data-v="${v}" aria-pressed="${v === current}">${l}</button>`).join("")}</span>`;
function onTabs(id, fn) {
  const el = document.getElementById(id);
  el.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    el.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    fn(b.dataset.v);
  });
}
// Sortable table headers: th[data-k] > button. Calls render() after each change.
function sortable(table, state, render) {
  const mark = () => table.querySelectorAll("th[data-k]").forEach((th) => th.setAttribute("aria-sort", th.dataset.k === state.key ? (state.desc ? "descending" : "ascending") : "none"));
  table.querySelectorAll("th[data-k] button").forEach((b) => b.addEventListener("click", () => {
    const k = b.parentElement.dataset.k;
    state.desc = state.key === k ? !state.desc : !["name", "team"].includes(k);
    state.key = k;
    render();
    mark();
  }));
  mark();
}
const by = (k, desc) => (a, b) => (typeof a[k] === "string" ? a[k].localeCompare(b[k]) : (a[k] ?? -1e9) - (b[k] ?? -1e9)) * (desc ? -1 : 1);
const th = (k, label, cls = "") => `<th class="${cls}" data-k="${k}"><button type="button">${label}</button></th>`;
const goRow = (tbody) => tbody.addEventListener("click", (e) => {
  const tr = e.target.closest("tr[data-id]");
  if (tr && !e.target.closest("a, input, button")) location.hash = `#/player/${tr.dataset.id}`;
});

// --------------------------------------------------------------------- chart
let resizers = [];
addEventListener("resize", () => resizers.forEach((f) => f()));

function lineChart(el, { dates, seasons, teams, series }) {
  const draw = () => {
    const w = Math.max(320, el.clientWidth - 16), h = Math.round(Math.min(360, Math.max(220, w * 0.36)));
    const m = { t: 12, r: 64, b: 24, l: 40 }, n = dates.length;
    if (n < 2) { el.innerHTML = `<p class="msg">NOT ENOUGH GAMES YET</p>`; return; }
    const vals = series.flatMap((s) => s.values).filter((v) => v != null);
    const tk = niceTicks(Math.min(0, ...vals), Math.max(0, ...vals)), lo = tk[0], hi = tk.at(-1);
    const X = (i) => m.l + (i / (n - 1)) * (w - m.l - m.r), Y = (v) => m.t + ((hi - v) / (hi - lo)) * (h - m.t - m.b);
    let s = `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(series.map((x) => x.label).join(", "))} Over Time">`;
    for (const t of tk) s += `<line class="${t === 0 ? "zero" : "grid-l"}" x1="${m.l}" x2="${w - m.r}" y1="${Y(t)}" y2="${Y(t)}"/><text x="${m.l - 6}" y="${Y(t)}" dy="0.32em" text-anchor="end">${t > 0 ? "+" : t < 0 ? "−" : ""}${Math.abs(t)}</text>`;
    let st = 0;
    for (let i = 1; i <= n; i++) {
      if (i < n && seasons[i] === seasons[st]) continue;
      if (st > 0) s += `<line class="season" x1="${X(st)}" x2="${X(st)}" y1="${m.t}" y2="${h - m.b}"/>`;
      if (X(i - 1) - X(st) > 50) s += `<text x="${(X(st) + X(i - 1)) / 2}" y="${h - 6}" text-anchor="middle">${seasons[st] - 1}-${String(seasons[st]).slice(2)}</text>`;
      st = i;
    }
    for (const se of series) {
      const d = se.values.map((v, i) => (v == null ? null : `${X(i).toFixed(1)},${Y(v).toFixed(1)}`)).filter(Boolean);
      s += `<path d="M${d.join("L")}" fill="none" stroke="${se.color}" stroke-width="${se.width || 1.5}" stroke-linejoin="round"/>`;
      const v = se.values[n - 1];
      if (v != null) s += `<circle cx="${X(n - 1)}" cy="${Y(v)}" r="3" fill="${se.color}"/><text class="end" x="${X(n - 1) + 8}" y="${Y(v)}" dy="0.32em" style="fill:${se.color}">${sg(v, 1)}</text>`;
    }
    s += `<g class="hov" style="display:none"><line class="cross" y1="${m.t}" y2="${h - m.b}"/>${series.map((se) => `<circle r="4" fill="${se.color}"/>`).join("")}</g>`;
    s += `<rect x="${m.l}" y="0" width="${w - m.l - m.r}" height="${h}" fill="transparent" style="cursor:crosshair"/></svg>`;
    el.innerHTML = s;
    const svg = el.querySelector("svg"), g = svg.querySelector(".hov"), cross = g.querySelector("line"), dots = g.querySelectorAll("circle");
    svg.addEventListener("pointermove", (e) => {
      const r = svg.getBoundingClientRect(), px = ((e.clientX - r.left) / r.width) * w;
      const i = Math.max(0, Math.min(n - 1, Math.round(((px - m.l) / (w - m.l - m.r)) * (n - 1))));
      g.style.display = "";
      cross.setAttribute("x1", X(i)); cross.setAttribute("x2", X(i));
      series.forEach((se, k) => { const v = se.values[i]; dots[k].setAttribute("cx", X(i)); dots[k].setAttribute("cy", v == null ? -99 : Y(v)); });
      showTip(`<b>${day(dates[i], { month: "short", day: "numeric", year: "numeric" })}${teams ? ` ${teams[i]}` : ""}</b>${series.map((se) => `<span><i style="color:${se.color}">${se.label}</i>${sg(se.values[i])}</span>`).join("")}`, e);
    });
    svg.addEventListener("pointerleave", () => { g.style.display = "none"; hideTip(); });
  };
  draw();
  resizers = [draw];
}

// -------------------------------------------------------------------- film
// Clips render as tiles; clicking one opens the player. `reel` is the list being browsed,
// so N and P step through it.
let reel = [], current = null;
const clipStore = new Map();
const remember = (clips) => { clips.forEach((c) => clipStore.set(c.id, c)); return clips; };
const tile = (c) => `<button type="button" class="tile" data-clip="${esc(c.id)}">
  <span class="thumb"><img src="${esc(c.thumbnail)}" alt="" loading="lazy" referrerpolicy="no-referrer"><em>${secs(c.duration)}</em><i>${esc(c.kind)}</i></span>
  <b>${esc(c.title)}</b><span class="dim">${esc(c.matchup || c.teams.map((t) => t.abbr).join(" · "))} · ${day(c.gameDate)}</span></button>`;
const clipRow = (c) => `<tr data-clip="${esc(c.id)}"><td class="l mini"><img src="${esc(c.thumbnail)}" alt="" loading="lazy" referrerpolicy="no-referrer"></td><td class="l w wrap"><span class="clamp">${esc(c.title)}</span></td><td class="dim">${day(c.gameDate)}</td></tr>`;
function wireClips(el, list) {
  reel = list;
  el.addEventListener("click", (e) => {
    const t = e.target.closest("[data-clip]");
    if (t) openClip(clipStore.get(t.dataset.clip));
  });
}

const overlay = document.getElementById("player");
function openClip(c) {
  if (!c) return;
  current = c.id;
  const i = reel.findIndex((x) => x.id === c.id);
  overlay.innerHTML = `<div class="pv" role="dialog" aria-modal="true" aria-label="${esc(c.title)}">
    <h2>▶ Now Playing <span class="ctl"><span class="dim">${i >= 0 ? `${i + 1} / ${reel.length}` : ""}</span>
      <span class="tabs"><button type="button" data-go="-1" ${i > 0 ? "" : "disabled"}>Prev [P]</button><button type="button" data-go="1" ${i >= 0 && i < reel.length - 1 ? "" : "disabled"}>Next [N]</button><button type="button" data-close>Close [Esc]</button></span></span></h2>
    <video src="${esc(c.video)}" poster="${esc(c.thumbnail)}" controls autoplay playsinline></video>
    <div class="pv-meta"><p class="w">${esc(c.title)}</p>
      <p class="dim">${esc(c.matchup)} · ${day(c.gameDate, { month: "short", day: "numeric", year: "numeric" })} · ${esc(c.kind)} · ${secs(c.duration)}</p>
      <p>${c.players.map((p) => `<a href="#/film?player=${encodeURIComponent(p.name)}">${esc(p.name)}</a>`).join(" · ") || ""}</p>
      <p class="dim">Source: <a href="${esc(c.sourceUrl)}" target="_blank" rel="noopener">ESPN</a> · Clip ${esc(c.id)} · <a href="/api/clips/${esc(c.id)}">JSON</a></p></div></div>`;
  overlay.hidden = false;
  overlay.querySelector("[data-close]").focus();
}
function closeClip() {
  overlay.querySelector("video")?.pause();
  overlay.hidden = true;
  overlay.innerHTML = "";
}
function stepClip(d) {
  const i = reel.findIndex((x) => x.id === current);
  if (i >= 0 && reel[i + d]) openClip(reel[i + d]);
}
overlay.addEventListener("click", (e) => {
  if (e.target === overlay || e.target.closest("[data-close]")) closeClip();
  const go = e.target.closest("[data-go]");
  if (go) stepClip(+go.dataset.go);
  if (e.target.closest("a[href^='#']")) closeClip();
});

// --------------------------------------------------------------------- views
async function playersView() {
  // Team ratings fill their panel when they arrive: for a past night they take longer to build.
  // (Asked for second: the server builds a past night's pages one at a time.)
  const playersLoad = at("players.json"), teamsLoad = at("teams.json");
  const players = await playersLoad;
  const rot = players.filter((p) => p.gp >= 5 && p.min >= 15);
  const rank = new Map([...rot].sort((a, b) => b.avpm - a.avpm).map((p, i) => [p.id, i + 1]));
  const state = { scope: "rot", team: "", key: "avpm", desc: true };
  const movers = rot.filter((p) => p.d30 != null).sort((a, b) => b.d30 - a.d30);
  const bins = new Map();
  for (const p of rot) { const b = Math.max(-5, Math.min(9, Math.floor(p.avpm))); bins.set(b, (bins.get(b) || 0) + 1); }
  const maxBin = Math.max(...bins.values());

  app.innerHTML = `<div class="grid">
    <section class="p">
      <h2>1) Players <span class="ctl">${tabs("scope", [["rot", "Rotation"], ["all", "All"]], state.scope)}
        <span class="tabs"><select id="team" aria-label="Team"><option value="">All Teams</option>${Object.keys(TEAM_NAMES).map((t) => `<option value="${t}">${t}</option>`).join("")}</select></span>
        <span id="count" class="dim"></span></span></h2>
      <div class="scroll"><table class="t" id="board"><thead><tr>
        <th>#</th>${th("name", "Name", "l")}${th("team", "Tm", "l")}${th("avpm", "AvPM")}${th("o", "Off")}${th("d", "Def")}
        ${th("box", "Box", "hide-sm")}${th("onoff", "On/Off", "hide-sm")}${th("min", "Min", "hide-sm")}${th("d30", "30D")}<th class="l hide-sm">Trend</th>
      </tr></thead><tbody id="rows"></tbody></table></div>
    </section>
    <div class="stack">
      ${asOf ? "" : `<section class="p"><h2>2) Latest Film <span class="ctl"><a class="tabs" href="#/film"><button type="button" tabindex="-1">Film Room</button></a></span></h2>
        <table class="t clips" id="latest"><tbody><tr><td class="l dim">Loading Clips…</td></tr></tbody></table></section>`}
      <section class="p"><h2>3) 30-Day Movers</h2><table class="t"><tbody>
        ${movers.slice(0, 6).map((p) => `<tr data-id="${p.id}"><td class="pos">▲</td><td class="l w">${esc(p.name)}</td><td class="l dim">${p.team}</td><td class="pos">${sg(p.d30)}</td></tr>`).join("")}
        ${movers.slice(-6).reverse().map((p) => `<tr data-id="${p.id}"><td class="neg">▼</td><td class="l w">${esc(p.name)}</td><td class="l dim">${p.team}</td><td class="neg">${sg(p.d30)}</td></tr>`).join("")}
      </tbody></table></section>
      <section class="p"><h2>4) AvPM Distribution <span class="ctl dim">${rot.length}</span></h2><table class="t"><tbody>
        ${[...Array(15)].map((_, k) => 9 - k).map((b) => `<tr><td class="dim">${b === 9 ? "≥+9" : b === -5 ? "≤−5" : sg(b, 0)}</td><td class="l bars ${b >= 0 ? "pos" : "neg"}">${"█".repeat(Math.round(((bins.get(b) || 0) / maxBin) * 22))}</td><td class="dim">${bins.get(b) || ""}</td></tr>`).join("")}
      </tbody></table></section>
      <section class="p"><h2>5) Team Ratings <span class="ctl"><a class="tabs" href="#/teams"><button type="button" tabindex="-1">All 30</button></a></span></h2><table class="t" id="tops"><tbody>
        <tr><td class="l dim">Loading…</td></tr></tbody></table></section>
    </div>
  </div>`;
  resizers = [];

  const tbody = document.getElementById("rows");
  const render = () => {
    const rows = players.filter((p) => (state.scope === "all" || rank.has(p.id)) && (!state.team || p.team === state.team)).sort(by(state.key, state.desc));
    document.getElementById("count").textContent = `${rows.length}`;
    tbody.innerHTML = rows.map((p) => `<tr data-id="${p.id}">
      <td class="dim">${rank.get(p.id) ?? ""}</td><td class="l w"><a href="#/player/${p.id}">${esc(p.name)}</a></td><td class="l">${p.team}</td>
      <td class="big">${sg(p.avpm)}</td><td class="${tone(p.o)}">${sg(p.o)}</td><td class="${tone(p.d)}">${sg(p.d)}</td>
      <td class="hide-sm ${tone(p.box)}">${sg(p.box)}</td><td class="hide-sm ${tone(p.onoff)}">${sg(p.onoff)}</td><td class="hide-sm">${fx(p.min)}</td>
      <td class="${tone(p.d30)}">${sg(p.d30)}</td><td class="l sp hide-sm">${spark(p.spark)}</td></tr>`).join("") || `<tr><td colspan="11" class="l dim">NO PLAYERS MATCH</td></tr>`;
  };
  render();
  sortable(document.getElementById("board"), state, render);
  goRow(tbody);
  app.querySelectorAll(".stack tbody").forEach(goRow);
  const tops = document.getElementById("tops");
  tops.addEventListener("click", (e) => { const tr = e.target.closest("tr[data-team]"); if (tr) location.hash = `#/teams/${tr.dataset.team}`; });
  teamsLoad.then((teams) => {
    const maxNet = Math.max(...teams.map((t) => Math.abs(t.net)));
    tops.tBodies[0].innerHTML = teams.slice(0, 8).map((t) => `<tr data-team="${t.team}"><td class="l w">${t.team}</td><td class="${tone(t.net)}">${sg(t.net)}</td><td class="l bars pos">${"█".repeat(Math.round((Math.abs(t.net) / maxNet) * 12))}</td><td class="dim">${fx(t.wins, 0)}W</td></tr>`).join("");
  }).catch(() => { tops.tBodies[0].innerHTML = `<tr><td class="l dim">Unavailable</td></tr>`; });
  onTabs("scope", (v) => { state.scope = v; render(); });
  document.getElementById("team").addEventListener("change", (e) => { state.team = e.target.value; render(); });

  const latest = document.getElementById("latest");
  if (!latest) return;
  api("/clips", { limit: 5 }).then((d) => {
    latest.tBodies[0].innerHTML = remember(d.clips).map(clipRow).join("") || `<tr><td class="l dim">No Clips Yet</td></tr>`;
    wireClips(latest, d.clips);
  }).catch(() => { latest.tBodies[0].innerHTML = `<tr><td class="l dim">Film Room Offline</td></tr>`; });
}

// Page tabs for a player or team: links, so each tab has its own address.
const pageTabs = (base, list, cur, suffix = "") => `<nav class="ptabs" aria-label="Sections">${list.map(([k, label], i) => `<a href="${base}${i ? `/${k}` : ""}${suffix}"${k === cur ? ' aria-current="page"' : ""}>${label}</a>`).join("")}</nav>`;
// A clip grid with Load More, for a player's or team's film tab.
function filmGrid(el, path, empty) {
  let shown = [];
  const page = async () => {
    const d = await api(path, { limit: 24, offset: shown.length });
    shown = shown.concat(remember(d.clips));
    reel = shown;
    el.innerHTML = `<div class="reel">${shown.map(tile).join("") || `<p class="msg">${empty}</p>`}</div>${d.hasMore ? `<p class="more"><button type="button" class="tabs-btn">Load More</button></p>` : ""}`;
    el.querySelector(".more button")?.addEventListener("click", page);
  };
  el.addEventListener("click", (e) => { const t = e.target.closest("[data-clip]"); if (t) openClip(clipStore.get(t.dataset.clip)); });
  page().catch(() => { el.innerHTML = `<p class="msg">FILM ROOM OFFLINE</p>`; });
}
const szn = (y) => `${y - 1}-${String(y).slice(2)}`;
const pctf = (v) => (v == null ? "–" : (v * 100).toFixed(1));

const PLAYER_TABS = [["overview", "Overview"], ["projections", "Projections"], ["seasons", "Seasons"], ["shooting", "Shooting"], ["log", "Game Log"], ["profile", "Profile"], ["film", "Film"]];
// Profiles (bio, shots by zone, contract, awards, moves) come from the API; a player page
// still renders if one isn't there.
const profileOf = (id) => api(`/players/${id}/profile`).catch(() => null);
const feet = (inches) => (inches == null ? "–" : `${Math.floor(inches / 12)}-${inches % 12}`);
const ageOn = (born) => {
  if (!born) return null;
  const b = new Date(`${born}T12:00:00`), now = asOf ? new Date(`${asOf}T12:00:00`) : new Date();
  return now.getFullYear() - b.getFullYear() - (now < new Date(now.getFullYear(), b.getMonth(), b.getDate()) ? 1 : 0);
};
const money = (v) => (v == null ? "–" : `$${(v / 1e6).toFixed(1)}M`);
const ZONES = [["rim", "RIM", "Under 3 feet"], ["close", "3–10 FT", "3 to 10 feet"], ["mid", "10 FT–ARC", "10 feet out to the arc"], ["fg3", "3PT", "Threes"]];

// Injury reports arrive as free text ("Right Knee; Contusion", "Right Groin tendinitis").
const injuryText = (r) => (r || "Injury").split(/\s*[;/]\s*/).filter(Boolean)
  .map((part) => part.replace(/\b([a-z])/g, (c) => c.toUpperCase())).join(" · ");
const injuryTag = (ir) => {
  if (!ir) return "";
  const out = ir.status === "awaiting_return";
  return `<p class="inj"><span class="tag ${out ? "out" : "back"}">${out ? "OUT" : `BACK · G${ir.appearances_since}`}</span> ${esc(injuryText(ir.last_reported_reason))}</p>`;
};
const injuryPanel = (ir) => {
  if (!ir) return "";
  const out = ir.status === "awaiting_return";
  const tip = out
    ? "He missed the team's latest game with an injury. Team ratings give him no minutes until he plays; his own rating is unchanged."
    : "For his first 20 games back, the box prior gets a small adjustment fitted on past returns. On/off is untouched, and the adjustment ends after 20 games.";
  return `<section class="p"><h2>Injury ${info(tip)}<span class="ctl dim">${out ? "Out" : `Game ${ir.appearances_since} Of 20 Back`}</span></h2>
    <div class="help"><p class="w">${esc(injuryText(ir.last_reported_reason))}</p>${out ? `<p class="dim">No Adjustment Until He Plays.</p>` : ""}</div>
    ${out ? "" : `<dl class="kv"><div><dt>BOX O ADJ</dt><dd class="${tone(ir.box_offense_adjustment)}">${sg(ir.box_offense_adjustment)}</dd></div><div><dt>BOX D ADJ</dt><dd class="${tone(ir.box_defense_adjustment)}">${sg(ir.box_defense_adjustment)}</dd></div></dl>`}</section>`;
};

async function playerView(id, tab = "overview", query = "") {
  const [p, players, meta, prof] = await Promise.all([at(`players/${id}.json`), at("players.json"), load("meta.json"), profileOf(id)]);
  const bio = prof?.bio, age = ageOn(bio?.birth_date);
  const bioLine = bio ? [bio.position, bio.height_in && feet(bio.height_in), bio.weight_lb && `${bio.weight_lb} LB`, age != null && `AGE ${age}`].filter(Boolean).map(esc).join(" · ") : "";
  const pool = players.filter((x) => x.gp >= 5 && x.min >= 15).sort((a, b) => b.avpm - a.avpm);
  const rank = pool.findIndex((x) => x.id === p.id) + 1;
  const row = players.find((x) => x.id === p.id) || {};
  const s = p.series, n = p.now;
  if (!PLAYER_TABS.some(([k]) => k === tab)) tab = "overview";

  const hero = `<section class="p hero">
    <div class="ph"><div class="mug"><img src="${headshot(p.id)}" alt="" referrerpolicy="no-referrer" onerror="this.remove()"></div>
      <div><h1>${esc(p.name)}</h1><p><a href="#/teams/${p.team}">${esc(TEAM_NAMES[p.team] || p.team)}</a> · ${rank ? `#${rank} Of ${pool.length}` : "Outside Rotation"} · ${n.gp} GP</p>${bioLine ? `<p class="dim">${bioLine}</p>` : ""}${injuryTag(n.injury_return)}</div></div>
    <div class="quote"><span class="v ${tone(n.avpm)}">${sg(n.avpm)}</span><span class="r">AvPM</span></div>
    <dl class="kv strip">
      <div><dt>OFF</dt><dd class="${tone(n.o)}">${sg(n.o)}</dd></div><div><dt>DEF</dt><dd class="${tone(n.d)}">${sg(n.d)}</dd></div>
      <div><dt>MIN/G</dt><dd>${fx(p.proj.minutes?.now)}</dd></div><div><dt>30D</dt><dd class="${tone(row.d30)}">${sg(row.d30)}</dd></div>
    </dl></section>
    ${pageTabs(`#/player/${p.id}`, PLAYER_TABS, tab)}`;

  if (tab === "overview") {
    const weights = (label, total, box, onoff, w) => {
      const on = Math.round(w * 100);
      return `<div><h3><span>${label}</span><span class="${tone(total)}">${sg(total)}</span></h3>
        <div class="row"><span class="dim">ON/OFF</span><span class="bars" style="color:var(--onoff)">${blocks(w, 24)}</span><span>${on}%</span><span class="${tone(onoff)}">${sg(onoff)}</span></div>
        <div class="row"><span class="dim">BOX</span><span class="bars" style="color:var(--box)">${blocks(1 - w, 24)}</span><span>${100 - on}%</span><span class="${tone(box)}">${sg(box)}</span></div></div>`;
    };
    const state = { mode: "avpm", range: "all" };
    app.innerHTML = `${hero}<div class="grid pl">
      <div class="stack">
        <section class="p"><h2>Ratings</h2><dl class="kv">
          <div><dt>BOX O</dt><dd class="${tone(n.box_o)}">${sg(n.box_o)}</dd></div><div><dt>BOX D</dt><dd class="${tone(n.box_d)}">${sg(n.box_d)}</dd></div>
          <div><dt>ON/OFF O</dt><dd class="${tone(n.onoff_o)}">${sg(n.onoff_o)}</dd></div><div><dt>ON/OFF D</dt><dd class="${tone(n.onoff_d)}">${sg(n.onoff_d)}</dd></div>
          <div><dt>POSS</dt><dd>${int(n.poss)}</dd></div><div><dt>LAST</dt><dd>${row.last ? day(row.last) : "–"}</dd></div></dl></section>
        ${injuryPanel(n.injury_return)}
        <section class="p"><h2>Weights ${info("More career possessions → more weight on on/off.")}</h2><div class="wt">
          ${weights("OFFENSE", n.o, n.box_o, n.onoff_o, n.wo)}${weights("DEFENSE", n.d, n.box_d, n.onoff_d, n.wd)}</div></section>
      </div>
      <section class="p"><h2>History <span class="ctl">${tabs("mode", [["avpm", "AvPM"], ["od", "Off/Def"], ["parts", "Box/On-Off"]], state.mode)} ${tabs("range", [["season", "1S"], ["two", "2S"], ["all", "Max"]], state.range)}</span></h2>
        <div class="legend" id="legend"></div><div class="chart" id="chart"></div></section>
    </div>
    <section class="p"><h2>Last 5 <span class="ctl"><a class="tabs" href="#/player/${p.id}/log"><button type="button" tabindex="-1">Game Log</button></a></span></h2><div class="scroll">${gameLog(p.games.slice(0, 5))}</div></section>`;
    const draw = () => {
      const seasons = [...new Set(s.season)];
      const keep = state.range === "season" ? seasons.slice(-1) : state.range === "two" ? seasons.slice(-2) : seasons;
      const idx = s.season.map((x, i) => (keep.includes(x) ? i : -1)).filter((i) => i >= 0);
      const pick = (a) => idx.map((i) => a[i]);
      const series = state.mode === "avpm" ? [{ label: "AvPM", color: "#ffa028", values: pick(s.avpm), width: 2 }]
        : state.mode === "od" ? [{ label: "OFF", color: "#5ab0ff", values: pick(s.o) }, { label: "DEF", color: "#c78bff", values: pick(s.d) }]
          : [{ label: "BOX", color: "#ffd84d", values: pick(s.box) }, { label: "ON/OFF", color: "#35d06a", values: pick(s.onoff) }];
      document.getElementById("legend").innerHTML = series.map((x) => `<span><i style="background:${x.color}"></i>${x.label}</span>`).join("");
      lineChart(document.getElementById("chart"), { dates: pick(s.date), seasons: pick(s.season), teams: pick(s.team), series });
    };
    draw();
    onTabs("mode", (v) => { state.mode = v; draw(); });
    onTabs("range", (v) => { state.range = v; draw(); });
    return;
  }

  if (tab === "projections") {
    const statMeta = Object.fromEntries(meta.stats.map((x) => [x.name, x]));
    const keys = STAT_ORDER.filter((k) => p.proj[k]);
    const fmt = (k, v) => (v == null ? "–" : statMeta[k]?.pct ? `${(v * 100).toFixed(1)}%` : v.toFixed(1));
    const state = { stat: "pts", range: "two" };
    app.innerHTML = `${hero}<div class="grid pl">
      <section class="p"><h2>Next Game <span class="ctl dim">Per 100</span></h2><div class="scroll"><table class="t" id="proj">
        <thead><tr><th class="l">Stat</th><th>Proj</th><th>Lg</th><th class="l">Percentile</th><th></th></tr></thead>
        <tbody>${keys.map((k) => { const pr = p.proj[k]; return `<tr data-stat="${k}"><td class="l w">${SHORT[k] || k}</td><td class="big">${fmt(k, pr.now)}</td><td class="dim">${fmt(k, pr.league)}</td>
          <td class="l bars">${pr.pctile == null ? "" : blocks(pr.pctile / 100, 20)}</td><td>${pr.pctile == null ? "" : Math.round(pr.pctile)}</td></tr>`; }).join("")}</tbody></table></div></section>
      <section class="p"><h2 id="ptitle"></h2><div class="legend" id="legend"></div><div class="chart" id="chart"></div></section>
    </div>`;
    const draw = () => {
      const seasons = [...new Set(s.season)].slice(-2);
      const idx = s.season.map((x, i) => (seasons.includes(x) ? i : -1)).filter((i) => i >= 0);
      const st = statMeta[state.stat] || {}, scale = st.pct ? 100 : 1;
      document.getElementById("ptitle").innerHTML = `${SHORT[state.stat] || state.stat} <span class="ctl dim">Last 2 Seasons</span>`;
      document.getElementById("legend").innerHTML = `<span><i style="background:#ffa028"></i>PROJECTED</span>`;
      const vals = idx.map((i) => (p.proj[state.stat].hist[i] == null ? null : p.proj[state.stat].hist[i] * scale));
      lineChart(document.getElementById("chart"), { dates: idx.map((i) => s.date[i]), seasons: idx.map((i) => s.season[i]), teams: idx.map((i) => s.team[i]), series: [{ label: SHORT[state.stat], color: "#ffa028", values: vals, width: 2 }] });
      document.querySelectorAll("#proj tr[data-stat]").forEach((tr) => tr.classList.toggle("open", tr.dataset.stat === state.stat));
    };
    document.querySelector("#proj tbody").addEventListener("click", (e) => { const tr = e.target.closest("tr[data-stat]"); if (tr) { state.stat = tr.dataset.stat; draw(); } });
    draw();
    return;
  }

  if (tab === "seasons") {
    const rows = p.seasons || [];
    const best = Math.max(...rows.map((r) => r.avpm ?? -99));
    app.innerHTML = `${hero}<section class="p"><h2>Seasons <span class="ctl dim">Per Game</span></h2><div class="scroll"><table class="t" id="szn">
      <thead><tr><th class="l">Season</th><th class="l">Tm</th><th>GP</th><th>GS</th><th>Min</th><th>Pts</th><th>Reb</th><th>Ast</th><th class="hide-sm">Stl</th><th class="hide-sm">Blk</th><th class="hide-sm">TO</th>
        <th class="hide-sm">FG%</th><th class="hide-sm">3P%</th><th class="hide-sm">FT%</th><th>TS%</th><th class="hide-sm">+/−</th><th>AvPM</th><th class="hide-sm">Off</th><th class="hide-sm">Def</th><th>RAPM</th></tr></thead>
      <tbody>${rows.map((r) => `<tr data-season="${r.season}"${r.avpm === best ? ' class="open"' : ""}><td class="l w"><a href="#/player/${p.id}/log?season=${r.season}">${r.season}</a></td><td class="l">${r.team}</td><td>${r.gp}</td><td class="dim">${r.gs ?? "–"}</td><td>${fx(r.min)}</td>
        <td class="big">${fx(r.pts)}</td><td>${fx(r.reb)}</td><td>${fx(r.ast)}</td><td class="hide-sm">${fx(r.stl)}</td><td class="hide-sm">${fx(r.blk)}</td><td class="hide-sm">${fx(r.tov)}</td>
        <td class="hide-sm">${pctf(r.fg_pct)}</td><td class="hide-sm">${pctf(r.fg3_pct)}</td><td class="hide-sm">${pctf(r.ft_pct)}</td><td>${pctf(r.ts_pct)}</td><td class="hide-sm ${tone(r.pm)}">${sg(r.pm, 1)}</td>
        <td class="big ${tone(r.avpm)}">${sg(r.avpm)}</td><td class="hide-sm ${tone(r.o)}">${sg(r.o)}</td><td class="hide-sm ${tone(r.d)}">${sg(r.d)}</td><td class="${tone(r.rapm)}">${sg(r.rapm)}</td></tr>`).join("")}</tbody></table></div></section>`;
    return;
  }

  if (tab === "shooting") {
    const rows = prof?.shots || [];
    if (!rows.length) { app.innerHTML = `${hero}<section class="p"><h2>Shooting</h2><p class="msg">NO SHOT ZONES FOR ${esc(surname(p.name).toUpperCase())} YET</p></section>`; return; }
    const lg = Object.fromEntries((prof.league_shots || []).map((r) => [r.season, r]));
    const now = rows[0], league = lg[now.season] || {};
    const pc = (v) => (v == null ? "–" : `${(v * 100).toFixed(1)}%`);
    const vs = (a, b) => (a == null || b == null ? "" : `<span class="${tone(a - b)}">${sg((a - b) * 100, 1)}</span>`);
    app.innerHTML = `${hero}<div class="stack">
      <section class="p"><h2>Shot Zones <span class="ctl dim">${szn(now.season)} · ${now.games} GP · ${now.fga} FGA</span></h2><div class="scroll"><table class="t">
        <thead><tr><th class="l">Zone</th><th class="l">Share of Shots</th><th>Share</th><th>Lg</th><th>FG%</th><th>Lg</th><th>±</th><th>Made</th></tr></thead>
        <tbody>${ZONES.map(([k, label, what]) => { const z = now[k], l = league[k] || {}; return `<tr><td class="l w">${label} ${info(what)}</td><td class="l bars">${blocks(z.share ?? 0, 20)}</td>
          <td class="big">${pc(z.share)}</td><td class="dim">${pc(l.share)}</td><td class="big">${pc(z.pct)}</td><td class="dim">${pc(l.pct)}</td><td>${vs(z.pct, l.pct)}</td><td class="dim">${z.made}-${z.att}</td></tr>`; }).join("")}</tbody></table></div>
        <dl class="kv"><div><dt>ASSISTED 2S ${info("Share of his made twos someone assisted")}</dt><dd>${pc(now.ast2)}</dd></div><div><dt>LG</dt><dd class="dim">${pc(league.ast2)}</dd></div>
          <div><dt>ASSISTED 3S</dt><dd>${pc(now.ast3)}</dd></div><div><dt>LG</dt><dd class="dim">${pc(league.ast3)}</dd></div></dl></section>
      <section class="p"><h2>By Season <span class="ctl dim">Share / FG%</span></h2><div class="scroll"><table class="t">
        <thead><tr><th class="l">Season</th><th>GP</th><th>FGA</th>${ZONES.map(([, label]) => `<th>${label}</th>`).join("")}<th class="hide-sm">AST 2</th><th class="hide-sm">AST 3</th></tr></thead>
        <tbody>${rows.map((r) => `<tr><td class="l w">${szn(r.season)}</td><td>${r.games}</td><td>${r.fga}</td>${ZONES.map(([k]) => `<td>${pctf(r[k].share)} <span class="dim">/ ${pctf(r[k].pct)}</span></td>`).join("")}
          <td class="hide-sm">${pctf(r.ast2)}</td><td class="hide-sm">${pctf(r.ast3)}</td></tr>`).join("")}</tbody></table></div></section>
    </div>`;
    return;
  }

  if (tab === "profile") {
    const b = bio || {};
    const draft = b.draft_year == null ? "Undrafted" : `${b.draft_year} · R${b.draft_round} #${b.draft_pick}${b.draft_team ? ` · ${esc(b.draft_team)}` : ""}`;
    const born = b.birth_date ? day(b.birth_date, { month: "short", day: "numeric", year: "numeric" }) : "–";
    const deal = prof?.contract || [];
    const left = deal.length ? deal[0].guaranteed : null;
    const awards = prof?.awards || [];
    const counts = Object.entries(awards.reduce((m, a) => ({ ...m, [a.award]: (m[a.award] || 0) + 1 }), {})).sort((x, y) => y[1] - x[1]);
    const moves = prof?.transactions || [];
    app.innerHTML = `${hero}<div class="grid pl">
      <div class="stack">
        <section class="p"><h2>Bio</h2><dl class="kv">
          <div><dt>POS</dt><dd>${esc(b.position || "–")}</dd></div><div><dt>HEIGHT</dt><dd>${feet(b.height_in)}</dd></div>
          <div><dt>WEIGHT</dt><dd>${b.weight_lb ?? "–"}</dd></div><div><dt>AGE</dt><dd>${age ?? "–"}</dd></div>
          <div><dt>BORN</dt><dd>${born}</dd></div><div><dt>FROM</dt><dd>${esc(b.college || b.country || "–")}</dd></div>
          <div><dt>DRAFT</dt><dd>${draft}</dd></div><div><dt>SEASONS</dt><dd>${b.from_year != null ? `${b.from_year}–${b.to_year}` : "–"}</dd></div></dl></section>
        <section class="p"><h2>Contract ${deal.length ? `<span class="ctl dim">${money(left)} Guaranteed · As Of ${day(deal[0].as_of)}</span>` : ""}</h2>
          ${deal.length ? `<div class="scroll"><table class="t"><thead><tr><th class="l">Season</th><th class="l">Team</th><th>Salary</th><th class="l">Option</th></tr></thead>
            <tbody>${deal.map((c) => `<tr><td class="l w">${szn(c.season)}</td><td class="l">${esc(c.team || "")}</td><td class="big">${money(c.salary)}</td><td class="l dim">${c.option ? `${c.option.toUpperCase()} OPTION` : ""}</td></tr>`).join("")}</tbody></table></div>`
            : `<p class="msg">NOT UNDER CONTRACT</p>`}</section>
        <section class="p"><h2>Awards ${awards.length ? `<span class="ctl dim">${awards.length}</span>` : ""}</h2>
          ${awards.length ? `<div class="scroll"><table class="t"><tbody>${counts.map(([a, k]) => `<tr><td class="l wrap"><span class="w">${esc(a)}</span><br><span class="dim">${awards.filter((x) => x.award === a).map((x) => esc(`'${String(x.season).slice(-2)}`)).filter((v, i, all) => all.indexOf(v) === i).reverse().join(" ")}</span></td>
            <td class="big">${k}×</td></tr>`).join("")}</tbody></table></div>`
            : `<p class="msg">NO AWARDS</p>`}</section>
      </div>
      <section class="p"><h2>Transactions</h2>
        ${moves.length ? `<div class="scroll"><table class="t"><tbody>${moves.map((m) => `<tr><td class="l dim">${day(m.date, { month: "short", day: "numeric", year: "numeric" })}</td><td class="l">${esc(m.kind)}</td><td class="l wrap">${esc(m.description)}</td></tr>`).join("")}</tbody></table></div>`
          : `<p class="msg">NO TRANSACTIONS ON RECORD</p>`}</section>
    </div>`;
    return;
  }

  if (tab === "log") {
    const seasons = [...new Set(p.games.map((g) => g.season))];
    const want = new URLSearchParams(query).get("season");
    const pick = seasons.find((y) => szn(y) === want) ?? seasons[0];
    app.innerHTML = `${hero}<section class="p"><h2>Game Log <span class="ctl"><span class="tabs"><select id="lseason" aria-label="Season">${seasons.map((y) => `<option value="${szn(y)}"${y === pick ? " selected" : ""}>${szn(y)}</option>`).join("")}</select></span></span></h2>
      <div class="scroll">${gameLog(p.games.filter((g) => g.season === pick))}</div></section>`;
    document.getElementById("lseason").addEventListener("change", (e) => { location.hash = `#/player/${p.id}/log?season=${e.target.value}`; });
    return;
  }

  app.innerHTML = `${hero}<section class="p"><h2>Film <span class="ctl"><a class="tabs" href="#/film?player=${encodeURIComponent(p.name)}"><button type="button" tabindex="-1">Film Room</button></a></span></h2><div id="film"><p class="msg">LOADING CLIPS…</p></div></section>`;
  filmGrid(document.getElementById("film"), `/players/${p.id}/clips`, `NO RECENT CLIPS OF ${esc(surname(p.name).toUpperCase())}`);
}

const gameLog = (games) => `<table class="t">
  <thead><tr><th class="l">Date</th><th class="l">Opp</th><th>Min</th><th>Pts</th><th>2P</th><th>3P</th><th>FT</th><th>Reb</th><th>Ast</th><th class="hide-sm">Stl</th><th class="hide-sm">Blk</th><th class="hide-sm">TO</th><th>+/−</th><th>AvPM</th></tr></thead>
  <tbody>${games.map((g) => `<tr><td class="l dim">${day(g.date)}</td><td class="l"><a href="#/teams/${g.opp}">${g.home ? "vs" : "@ "} ${g.opp}</a></td><td>${fx(g.min)}</td><td class="big">${g.pts}</td>
    <td>${g.fg2m}-${g.fg2a}</td><td>${g.fg3m}-${g.fg3a}</td><td>${g.ftm}-${g.fta}</td><td>${g.oreb + g.dreb}</td><td>${g.ast}</td><td class="hide-sm">${g.stl}</td><td class="hide-sm">${g.blk}</td><td class="hide-sm">${g.tov}</td>
    <td class="${tone(g.plus_minus)}">${sg(g.plus_minus, 0)}</td><td class="${tone(g.avpm)}">${sg(g.avpm)}</td></tr>`).join("") || `<tr><td class="l dim" colspan="14">No Games</td></tr>`}</tbody></table>`;

// Team ratings as of the night shown: each player's AvPM then × his minutes over his last 5
// games available before then. Past nights' pages carry the season they fall in.
const TEAMS_NOTE = "Player AvPM × each player's minutes over his last 5 games available. 1 point ≈ 2.7 wins.";
const asOfNote = () => (asOf ? `<span class="dim">As Of ${day(asOf, { month: "short", day: "numeric", year: "numeric" })}</span>` : "");

async function teamsView() {
  const teams = await at("teams.json");
  const max = Math.max(...teams.map((t) => Math.abs(t.net)));
  const rec = (t) => (t.w == null ? "–" : `${t.w}-${t.l}`);
  const proj = (t) => (t.proj ? `${Math.round(t.proj.w)}-${Math.round(t.proj.l)}` : "–");
  app.innerHTML = `<section class="p"><h2>Team Ratings ${info(TEAMS_NOTE)}<span class="ctl">${asOfNote()}</span></h2>
    <div class="scroll"><table class="t" id="teams"><thead><tr><th>#</th><th class="l">Team</th><th class="l hide-sm"></th><th>Rating</th><th class="l pre hide-sm">${" ".repeat(10)}−│+</th><th>Off</th><th>Def</th>
      <th>W-L</th><th>Proj</th><th class="hide-sm">L10</th><th class="hide-sm">Strk</th><th class="hide-sm">Act Net</th><th class="l hide-sm">Top Three</th></tr></thead>
    <tbody>${teams.map((t, i) => {
      const top = [...t.roster].sort((a, b) => b.impact - a.impact).slice(0, 3).map((r) => surname(r.name)).join(", ");
      return `<tr data-team="${t.team}"><td class="dim">${i + 1}</td><td class="l w"><a href="#/teams/${t.team}">${t.team}</a></td><td class="l dim hide-sm">${esc(teamName(t.team))}</td>
        <td class="big">${sg(t.net)}</td><td class="l pre hide-sm">${diverge(t.net, max)}</td><td class="${tone(t.o)}">${sg(t.o)}</td><td class="${tone(t.d)}">${sg(t.d)}</td>
        <td class="w">${rec(t)}</td><td>${proj(t)}</td><td class="hide-sm">${t.last10 ?? "–"}</td><td class="hide-sm ${t.streak?.[0] === "W" ? "pos" : "neg"}">${t.streak || "–"}</td>
        <td class="hide-sm ${tone(t.actual_net)}">${sg(t.actual_net, 1)}</td><td class="l dim hide-sm">${esc(top)}</td></tr>`;
    }).join("")}</tbody></table></div></section>`;
  resizers = [];
  app.querySelectorAll("tr[data-team]").forEach((tr) => tr.addEventListener("click", (e) => { if (!e.target.closest("a")) location.hash = `#/teams/${tr.dataset.team}`; }));
}

const TEAM_TABS = [["overview", "Overview"], ["minutes", "Minutes"], ["rotation", "Rotation"], ["players", "Players"], ["lineups", "Lineups"], ["games", "Games"], ["film", "Film"]];

async function teamView(abbr, tab = "overview", query = "") {
  const [t, teams] = await Promise.all([at(`teams/${abbr}.json`).catch(() => null), at("teams.json")]);
  if (!t) {
    if (!asOf) throw new Error(`no team ${abbr}`);
    app.innerHTML = `<p class="msg">NO ${esc(abbr)} AS OF ${day(asOf, { month: "short", day: "numeric", year: "numeric" })} · <a class="amb" href="#/teams">All Teams Then</a></p>`;
    return;
  }
  const r = t.record, a = t.actual || {};
  // Rotation charts need shift data (2026-27 on); clips are only ever recent.
  const tabList = TEAM_TABS.filter(([k]) => !(k === "rotation" && t.rotations === false) && !(k === "film" && asOf));
  if (!tabList.some(([k]) => k === tab)) tab = "overview";
  const rk = (n) => (n == null ? "" : `<span class="dim">#${n}</span>`);
  const games = [...t.games].reverse();
  let w = 0, l = 0;
  const running = games.map((g) => (g.result === "W" ? ++w : ++l, `${w}-${l}`));
  const gameRows = (list) => list.map((g) => { const i = t.games.indexOf(g); return `<tr><td class="l dim">${g.id ? `<a href="#/game/${g.id}">${day(g.date)}</a>` : day(g.date)}</td><td class="l"><a href="#/teams/${g.opp}">${g.home ? "vs" : "@ "} ${g.opp}</a></td><td class="l ${g.result === "W" ? "pos" : "neg"}">${g.result}</td>
    <td class="w">${g.pts}-${g.opp_pts}</td><td class="${tone(g.pts - g.opp_pts)}">${sg(g.pts - g.opp_pts, 0)}</td><td class="dim">${running[games.length - 1 - i]}</td></tr>`; }).join("");
  const gameTable = (list) => `<table class="t"><thead><tr><th class="l">Date</th><th class="l">Opp</th><th class="l"></th><th>Score</th><th>Margin</th><th>Record</th></tr></thead><tbody>${gameRows(list)}</tbody></table>`;

  const hero = `<section class="p hero">
    <div class="ph one"><div><h1>${esc(teamName(t.team))}</h1><p>#${t.rank} Of ${teams.length} · ${r.w}-${r.l} · ${r.streak || "–"}${t.season && asOf ? ` · ${t.season}` : ""}</p></div></div>
    <div class="quote"><span class="v ${tone(t.net)}" id="tnet">${sg(t.net)}</span><span class="r" id="tnote">Team Rating</span></div>
    <dl class="kv strip">
      <div><dt>OFF</dt><dd id="to" class="${tone(t.o)}">${sg(t.o)}</dd></div><div><dt>DEF</dt><dd id="td" class="${tone(t.d)}">${sg(t.d)}</dd></div>
      <div><dt>PROJ</dt><dd id="tproj">${Math.round(t.proj.w)}-${Math.round(t.proj.l)}</dd></div><div><dt>LAST 10</dt><dd>${r.last10}</dd></div>
    </dl></section>
    ${pageTabs(`#/teams/${t.team}`, tabList, tab, asOf ? `?date=${asOf}` : "")}`;

  if (tab === "overview") {
    const pct = (v) => (v == null ? "–" : `${(v * 100).toFixed(1)}%`);
    // A rank as a bar: 1st fills it, 30th empties it.
    const rankBar = (n) => (n == null ? "" : `<span class="bars ${n <= 10 ? "pos" : n > 20 ? "neg" : ""}">${blocks((teams.length - n) / (teams.length - 1), 12)}</span>`);
    const factor = (label, k) => `<tr><td class="l w">${label}</td><td class="big">${pct(a[k])}</td><td>${rk(a[`${k}_rank`])}</td><td class="l">${rankBar(a[`${k}_rank`])}</td>
      <td>${pct(a[`opp_${k}`])}</td><td>${rk(a[`opp_${k}_rank`])}</td><td class="l">${rankBar(a[`opp_${k}_rank`])}</td></tr>`;
    const top = [...t.rotation].sort((x, y) => y.impact - x.impact).slice(0, 5);
    app.innerHTML = `${hero}<div class="grid pl">
      <div class="stack">
        <section class="p"><h2>Season</h2><dl class="kv">
          <div><dt>HOME</dt><dd>${r.home}</dd></div><div><dt>AWAY</dt><dd>${r.away}</dd></div>
          <div><dt>MARGIN</dt><dd class="${tone(r.margin)}">${sg(r.margin, 1)}</dd></div><div><dt>PACE</dt><dd>${fx(a.pace)}</dd></div>
          <div><dt>ORTG</dt><dd>${fx(a.ortg)} ${rk(a.ortg_rank)}</dd></div><div><dt>DRTG</dt><dd>${fx(a.drtg)} ${rk(a.drtg_rank)}</dd></div>
          <div><dt>NET</dt><dd class="${tone(a.net)}">${sg(a.net, 1)} ${rk(a.net_rank)}</dd></div><div><dt>PACE OF</dt><dd>${fx(t.wins, 0)} W</dd></div></dl></section>
        <section class="p"><h2>Four Factors ${info("eFG%: (FG + 0.5 × 3P) / FGA. TOV%: turnovers per possession, team turnovers included, as NBA.com counts them. ORB%: offensive rebounds / (yours + their defensive rebounds) and FT/FGA: free throws made per shot, as Basketball-Reference counts them.")}</h2><div class="scroll"><table class="t">
          <thead><tr><th class="l"></th><th>Team</th><th></th><th></th><th>Opp</th><th></th><th></th></tr></thead>
          <tbody>${factor("eFG%", "efg")}${factor("TOV%", "tov")}${factor("ORB%", "orb")}${factor("FT/FGA", "ftr")}</tbody></table></div></section>
        <section class="p"><h2>Top Contributors <span class="ctl"><a class="tabs" href="#/teams/${t.team}/minutes"><button type="button" tabindex="-1">Minutes</button></a></span></h2><table class="t"><tbody>
          ${top.map((p) => `<tr data-id="${p.id}"><td class="l w">${esc(p.name)}</td><td class="dim">${fx(p.min)} min</td><td class="${tone(p.avpm)}">${sg(p.avpm)}</td><td class="big ${tone(p.impact)}">${sg(p.impact)}</td></tr>`).join("")}</tbody></table></section>
      </div>
      <div class="stack">
        <section class="p"><h2>Point Margin</h2><div class="legend" id="legend"></div><div class="chart" id="chart"></div></section>
        <section class="p"><h2>Last 5 <span class="ctl"><a class="tabs" href="#/teams/${t.team}/games"><button type="button" tabindex="-1">All Games</button></a></span></h2><div class="scroll">${gameTable(t.games.slice(0, 5))}</div></section>
      </div>
    </div>`;
    app.querySelectorAll(".stack tbody").forEach(goRow);
    const margin = games.map((g) => g.pts - g.opp_pts);
    const avg = margin.map((_, i) => { const xs = margin.slice(Math.max(0, i - 4), i + 1); return xs.reduce((sum, x) => sum + x, 0) / xs.length; });
    const series = [{ label: "MARGIN", color: "#7d7d7d", values: margin, width: 1 }, { label: "5-GAME AVG", color: "#ffa028", values: avg, width: 2 }];
    document.getElementById("legend").innerHTML = series.map((x) => `<span><i style="background:${x.color}"></i>${x.label}</span>`).join("");
    lineChart(document.getElementById("chart"), { dates: games.map((g) => g.date), seasons: games.map((g) => +g.date.slice(0, 4) + (+g.date.slice(5, 7) >= 8 ? 1 : 0)), teams: games.map((g) => `${g.home ? "vs" : "@"} ${g.opp} ${g.result}`), series });
    return;
  }

  if (tab === "rotation") return rotationTab(t, hero);

  if (tab === "minutes") {
    const playing = t.rotation.filter((p) => p.min > 0), out = t.rotation.filter((p) => !(p.min > 0));
    const lastCells = (p) => p.last.map((m) => (m == null ? `<span class="dim">··</span>` : String(Math.round(m)).padStart(2, " "))).join(" ");
    const rotRow = (p) => {
      const diff = p.on != null && p.off != null ? p.on - p.off : null;
      const few = p.on_poss < 150 ? " dim" : ""; // on/off over a handful of possessions is noise
      return `<tr data-id="${p.id}"><td class="l w"><a href="#/player/${p.id}">${esc(p.name)}</a>${p.starts >= 3 ? ` <span class="dim">S</span>` : ""}</td>
        <td><input class="mi" type="number" inputmode="decimal" min="0" max="48" step="1" data-mi="${p.id}" aria-label="${esc(p.name)} minutes"></td>
        <td class="l bars amb hide-sm" data-bar="${p.id}"></td>
        <td class="l pre hide-sm">${lastCells(p)}</td><td class="hide-sm dim">${fx(p.mpg)}</td>
        <td class="${tone(p.avpm)}">${sg(p.avpm)}</td><td class="hide-sm ${tone(p.o)}">${sg(p.o)}</td><td class="hide-sm ${tone(p.d)}">${sg(p.d)}</td>
        <td class="big" data-imp="${p.id}"></td><td class="hide-sm ${few || tone(p.on)}">${sg(p.on, 1)}</td><td class="hide-sm ${few || tone(p.off)}">${sg(p.off, 1)}</td><td class="${few || tone(diff)}">${sg(diff, 1)}</td></tr>`;
    };
    app.innerHTML = `${hero}<section class="p"><h2>Minutes ${info(`Each player's average over his last 5 games available (injuries skipped), fitted to 240. Edit them to try a lineup; everyone else adjusts to fill 240.`)}<span class="ctl"><span class="tabs"><button type="button" id="reset" disabled>Reset</button></span></span></h2>
      <p class="whatif" id="whatif"></p><div class="scroll"><table class="t" id="rotation">
      <thead><tr><th class="l">Player</th><th>Min</th><th class="hide-sm"></th><th class="l hide-sm">Last 5 →</th><th class="hide-sm">Szn</th><th>AvPM</th><th class="hide-sm">Off</th><th class="hide-sm">Def</th>
        <th title="AvPM × Min / 48: what he adds to the team rating">Team Pts</th><th class="hide-sm" title="Team net per 100 possessions with him on the floor">Net On</th><th class="hide-sm" title="Team net per 100 possessions with him off the floor">Net Off</th><th title="Net on minus net off; grey under 150 possessions">On−Off</th></tr></thead>
      <tbody>${playing.map(rotRow).join("")}${out.length ? `<tr><td class="l dim" colspan="12">Out</td></tr>${out.map(rotRow).join("")}` : ""}</tbody></table></div></section>`;
    goRow(document.querySelector("#rotation tbody"));
    whatIf(t, teams, query);
    return;
  }

  if (tab === "players") {
    const players = (await at("players.json")).filter((p) => p.team === t.team);
    const state = { key: "avpm", desc: true };
    app.innerHTML = `${hero}<section class="p"><h2>Players <span class="ctl dim">${players.length}</span></h2><div class="scroll"><table class="t" id="board"><thead><tr>
      ${th("name", "Name", "l")}${th("avpm", "AvPM")}${th("o", "Off")}${th("d", "Def")}${th("box", "Box", "hide-sm")}${th("onoff", "On/Off", "hide-sm")}${th("min", "Min")}${th("gp", "GP")}${th("d30", "30D")}<th class="l hide-sm">Trend</th>
      </tr></thead><tbody id="rows"></tbody></table></div></section>`;
    const tbody = document.getElementById("rows");
    const render = () => {
      tbody.innerHTML = [...players].sort(by(state.key, state.desc)).map((p) => `<tr data-id="${p.id}"><td class="l w"><a href="#/player/${p.id}">${esc(p.name)}</a></td>
        <td class="big">${sg(p.avpm)}</td><td class="${tone(p.o)}">${sg(p.o)}</td><td class="${tone(p.d)}">${sg(p.d)}</td><td class="hide-sm ${tone(p.box)}">${sg(p.box)}</td><td class="hide-sm ${tone(p.onoff)}">${sg(p.onoff)}</td>
        <td>${fx(p.min)}</td><td class="dim">${p.gp}</td><td class="${tone(p.d30)}">${sg(p.d30)}</td><td class="l sp hide-sm">${spark(p.spark)}</td></tr>`).join("");
    };
    render();
    sortable(document.getElementById("board"), state, render);
    goRow(tbody);
    return;
  }

  if (tab === "lineups") {
    app.innerHTML = `${hero}<section class="p"><h2>Lineups ${info("Most-used five-man units, per 100 possessions, garbage time excluded.")}</h2><div class="scroll"><table class="t">
      <thead><tr><th class="l">Lineup</th><th>Poss</th><th>ORtg</th><th>DRtg</th><th>Net</th><th class="l hide-sm"></th></tr></thead>
      <tbody>${t.lineups.map((u) => `<tr><td class="l w">${u.ids.map((id, i) => `<a href="#/player/${id}">${esc(surname(u.names[i]))}</a>`).join(" · ")}</td><td>${int(u.poss)}</td><td>${fx(u.ortg)}</td><td>${fx(u.drtg)}</td><td class="big ${tone(u.net)}">${sg(u.net, 1)}</td><td class="l pre hide-sm">${diverge(u.net ?? 0, 40, 10)}</td></tr>`).join("") || `<tr><td class="l dim">None Yet</td></tr>`}</tbody></table></div></section>`;
    return;
  }

  if (tab === "games") {
    app.innerHTML = `${hero}<section class="p"><h2>Games <span class="ctl dim">${r.w}-${r.l} · Home ${r.home} · Away ${r.away}</span></h2><div class="scroll">${gameTable(t.games)}</div></section>`;
    return;
  }

  app.innerHTML = `${hero}<section class="p"><h2>Film <span class="ctl"><a class="tabs" href="#/film?team=${t.team}"><button type="button" tabindex="-1">Film Room</button></a></span></h2><div id="film"><p class="msg">LOADING CLIPS…</p></div></section>`;
  filmGrid(document.getElementById("film"), `/teams/${t.team}/clips`, "NO RECENT CLIPS");
}

// Clock time for seconds since tip-off: "Q2 6:12", "OT1 2:40".
const gameClock = (t) => {
  const ot = t >= 2880, n = ot ? Math.floor((t - 2880) / 300) : Math.min(3, Math.floor(t / 720));
  const left = ot ? 300 - (t - 2880 - n * 300) : 720 - (t - n * 720);
  return `${ot ? `OT${n + 1}` : `Q${n + 1}`} ${Math.floor(left / 60)}:${String(Math.round(left % 60)).padStart(2, "0")}`;
};

// The rotation chart: who was on the floor when, for one game, or how often each player is
// on the floor in each minute across the season.
async function rotationTab(t, hero) {
  const data = await at(`rotations/${t.team}.json`).catch(() => null);
  if (!data || !data.games.length) { app.innerHTML = `${hero}<p class="msg">NO ROTATION DATA YET</p>`; return; }
  const state = { view: "game", game: data.games[0].game_id };
  const label = (g) => `${day(g.date)} ${g.home ? "vs" : "@"} ${g.opp} ${g.result} ${g.pts}-${g.opp_pts}`;
  app.innerHTML = `${hero}<section class="p"><h2>Rotation <span class="ctl">${tabs("rview", [["game", "Game"], ["season", "Season"]], state.view)}
    <span class="tabs" id="gpick"><select id="rgame" aria-label="Game">${data.games.map((g) => `<option value="${g.game_id}">${label(g)}</option>`).join("")}</select></span></span></h2>
    <div class="chart rot" id="rchart"></div></section>`;
  const el = document.getElementById("rchart");
  const NAME_W = 190, ROW = 22;
  const axis = (w, len, top, h) => {
    const X = (sec) => NAME_W + (sec / len) * (w - NAME_W - 8);
    let s = "";
    for (let q = 0; q * 720 < Math.min(len, 2880); q++) s += `<line class="season" x1="${X(q * 720)}" x2="${X(q * 720)}" y1="${top}" y2="${h}"/><text x="${(X(q * 720) + X(Math.min((q + 1) * 720, len))) / 2}" y="${top - 6}" text-anchor="middle">Q${q + 1}</text>`;
    for (let o = 0; 2880 + o * 300 < len - 1; o++) s += `<line class="season" x1="${X(2880 + o * 300)}" x2="${X(2880 + o * 300)}" y1="${top}" y2="${h}"/><text x="${X(2880 + o * 300 + 150)}" y="${top - 6}" text-anchor="middle">OT${o + 1}</text>`;
    return { X, s };
  };
  const drawGame = () => {
    const g = data.games.find((x) => x.game_id === state.game);
    const w = Math.max(560, el.clientWidth - 16), top = 22, h = top + g.players.length * ROW + 6;
    const len = Math.max(2880, g.length);
    const { X, s: grid } = axis(w, len, top, h - 6);
    const maxPm = Math.max(4, ...g.players.flatMap((p) => p.stints.map((x) => Math.abs(x[2]))));
    let s = `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Rotation chart">${grid}`;
    g.players.forEach((p, i) => {
      const y = top + i * ROW;
      const pm = p.stints.reduce((a, x) => a + x[2], 0);
      s += `<text class="nm${p.starter ? " st" : ""}" x="4" y="${y + ROW / 2}" dy="0.32em">${esc(surname(p.name))}</text><text x="${NAME_W - 46}" y="${y + ROW / 2}" dy="0.32em" text-anchor="end">${fx(p.min)}</text><text class="${tone(pm)}" x="${NAME_W - 8}" y="${y + ROW / 2}" dy="0.32em" text-anchor="end">${sg(pm, 0)}</text>`;
      p.stints.forEach(([a, b, m], k) => {
        const x0 = X(a), x1 = X(b), op = 0.35 + 0.65 * Math.min(1, Math.abs(m) / maxPm);
        const fill = m > 0 ? "var(--pos)" : m < 0 ? "var(--neg)" : "#7d7d7d";
        s += `<rect class="stint" data-p="${i}" data-k="${k}" x="${x0}" y="${y + 3}" width="${Math.max(1, x1 - x0 - 1)}" height="${ROW - 6}" fill="${fill}" fill-opacity="${op}"/>`;
        if (x1 - x0 > 26) s += `<text class="pm" x="${(x0 + x1) / 2}" y="${y + ROW / 2}" dy="0.32em" text-anchor="middle">${sg(m, 0)}</text>`;
      });
    });
    el.innerHTML = s + "</svg>";
    el.querySelector("svg").addEventListener("pointermove", (e) => {
      const r = e.target.closest?.("rect.stint");
      if (!r) return hideTip();
      const p = g.players[+r.dataset.p], [a, b, m] = p.stints[+r.dataset.k];
      showTip(`<b>${esc(p.name)}</b><span><i>In</i>${gameClock(a)}</span><span><i>Out</i>${gameClock(b)}</span><span><i>Min</i>${fx((b - a) / 60)}</span><span><i>+/−</i>${sg(m, 0)}</span>`, e);
    });
    el.querySelector("svg").addEventListener("pointerleave", hideTip);
  };
  const drawSeason = () => {
    const w = Math.max(560, el.clientWidth - 16), top = 22, h = top + data.usage.length * ROW + 6;
    const { X, s: grid } = axis(w, 2880, top, h - 6);
    let s = `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Minutes on the floor by game minute">`;
    data.usage.forEach((u, i) => {
      const y = top + i * ROW;
      s += `<text class="nm" x="4" y="${y + ROW / 2}" dy="0.32em">${esc(surname(u.name))}</text><text x="${NAME_W - 8}" y="${y + ROW / 2}" dy="0.32em" text-anchor="end">${fx(u.mpg)}</text>`;
      u.share.forEach((v, m) => { if (v > 0) s += `<rect class="cell" data-u="${i}" data-m="${m}" x="${X(m * 60)}" y="${y + 3}" width="${Math.max(1, X(60) - X(0) - 1)}" height="${ROW - 6}" fill="var(--amb)" fill-opacity="${(0.1 + 0.9 * v).toFixed(2)}"/>`; });
    });
    el.innerHTML = s + grid + "</svg>";
    el.querySelector("svg").addEventListener("pointermove", (e) => {
      const r = e.target.closest?.("rect.cell");
      if (!r) return hideTip();
      const u = data.usage[+r.dataset.u], m = +r.dataset.m;
      showTip(`<b>${esc(u.name)}</b><span><i>${gameClock(m * 60)}</i>${Math.round(u.share[m] * 100)}% Of Games</span>`, e);
    });
    el.querySelector("svg").addEventListener("pointerleave", hideTip);
  };
  const draw = () => { document.getElementById("gpick").hidden = state.view !== "game"; (state.view === "game" ? drawGame : drawSeason)(); };
  draw();
  resizers = [draw];
  onTabs("rview", (v) => { state.view = v; draw(); });
  document.getElementById("rgame").addEventListener("change", (e) => { state.game = e.target.value; draw(); });
}

// Stretch or shrink minutes (Map id -> min) to add up to room, each player taking a
// share of the gap in proportion to m × (48 − m). Mirrors fill_minutes() in teams.py.
function fillMinutes(mins, room) {
  const m = new Map([...mins].map(([id, v]) => [id, Math.min(48, Math.max(0, v))]));
  for (let i = 0; i < 20; i++) {
    const gap = room - [...m.values()].reduce((s, v) => s + v, 0);
    const total = [...m.values()].reduce((s, v) => s + v * (48 - v), 0);
    if (Math.abs(gap) < 1e-6 || total <= 0) break;
    const step = new Map([...m].map(([id, v]) => [id, Math.min(48, Math.max(0, v + (gap * v * (48 - v)) / total))]));
    step.forEach((v, id) => m.set(id, v));
  }
  return m;
}

// What-if minutes on a team page. Players given minutes keep them; everyone else who is
// playing fills the rest of the 240 with fillMinutes (if the set minutes alone pass 240,
// all scale down together). Mirrors what_if() in src/nba/web/teams.py.
function whatIf(t, teams, query) {
  const base = new Map(t.rotation.map((p) => [p.id, p.min || 0]));
  const byId = new Map(t.rotation.map((p) => [p.id, p]));
  const set = new Map();
  for (const pair of (new URLSearchParams(query || "").get("minutes") || "").split(",")) {
    const [id, m] = pair.split(":").map(Number);
    if (byId.has(id) && Number.isFinite(m)) set.set(id, m);
  }
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const minutes = () => {
    const locked = [...set.values()].reduce((s, m) => s + clamp(m, 0, 48), 0);
    const free = fillMinutes(new Map([...base].filter(([id, m]) => !set.has(id) && m > 0)), Math.max(240 - locked, 0));
    const out = new Map([...base].map(([id]) => [id, set.has(id) ? clamp(set.get(id), 0, 48) : free.get(id) || 0]));
    const total = [...out.values()].reduce((s, m) => s + m, 0);
    if (total > 0) out.forEach((m, id) => out.set(id, (m * 240) / total));
    return out;
  };
  const record = (net) => {
    const p = clamp(0.5 + (2.7 * net) / 82, 0, 1), left = Math.max(82 - t.record.w - t.record.l, 0);
    return { wins: p * 82, w: t.record.w + left * p, l: t.record.l + left * (1 - p) };
  };
  const $ = (id) => document.getElementById(id);
  const show = (el, v) => { el.textContent = sg(v); el.className = tone(v); };
  const draw = (focused) => {
    const mins = minutes();
    let o = t.o, d = t.d;
    for (const [id, m] of mins) { const p = byId.get(id); o += (p.o * (m - base.get(id))) / 48; d += (p.d * (m - base.get(id))) / 48; }
    const net = set.size ? o + d : t.net;
    const rank = set.size ? 1 + teams.filter((x) => x.team !== t.team && x.net > net).length : t.rank;
    const rec = set.size ? record(net) : { wins: t.wins, ...t.proj };
    const maxMin = Math.max(...mins.values(), 1);
    for (const [id, m] of mins) {
      const input = document.querySelector(`[data-mi="${id}"]`);
      if (input !== focused) input.value = m > 0 ? (Math.round(m * 10) / 10).toString() : "";
      input.placeholder = "OUT";
      input.classList.toggle("set", set.has(id));
      const p = byId.get(id), imp = (p.avpm * m) / 48;
      const bar = document.querySelector(`[data-bar="${id}"]`);
      bar.innerHTML = m > 0 ? blocks(m / maxMin, 6) : `<span class="tabs"><button type="button" data-back="${id}" title="${Math.round(p.base || p.mpg || 0)} min, his usual minutes when available">Bring Back</button></span>`;
      const cell = document.querySelector(`[data-imp="${id}"]`);
      cell.textContent = sg(imp); cell.className = `big ${tone(imp)}`;
    }
    $("tnet").textContent = sg(net); $("tnet").className = `v ${tone(net)}`;
    $("tnote").innerHTML = set.size ? `<b class="amb">What If</b><br>Was ${sg(t.net)} · #${t.rank} → #${rank}` : "Team Rating";
    show($("to"), set.size ? o : t.o); show($("td"), set.size ? d : t.d);
    $("tproj").textContent = `${Math.round(rec.w)}-${Math.round(rec.l)}`;
    $("whatif").innerHTML = set.size ? `<b class="amb">What If</b> <b class="w">${sg(net)}</b> <span class="${tone(net - t.net)}">(${sg(net - t.net)})</span> · #${rank} · ${Math.round(rec.w)}-${Math.round(rec.l)}` : "";
    $("whatif").hidden = !set.size;
    $("reset").disabled = !set.size;
    const q = [...set].map(([id, m]) => `${id}:${Math.round(m * 10) / 10}`).join(",");
    const params = new URLSearchParams();
    if (asOf) params.set("date", asOf);
    if (q) params.set("minutes", q);
    history.replaceState(null, "", `#/teams/${t.team}/minutes${params.size ? `?${params.toString().replaceAll("%3A", ":").replaceAll("%2C", ",")}` : ""}`);
  };
  const table = $("rotation");
  table.addEventListener("input", (e) => {
    const id = +e.target.dataset.mi, v = parseFloat(e.target.value);
    if (!id || !Number.isFinite(v)) return;
    set.set(id, clamp(v, 0, 48));
    draw(e.target);
  });
  table.addEventListener("change", (e) => {
    const id = +e.target.dataset.mi;
    if (id && e.target.value.trim() === "") { set.set(id, 0); draw(); }
  });
  table.addEventListener("click", (e) => {
    const b = e.target.closest("[data-back]");
    if (!b) return;
    const p = byId.get(+b.dataset.back);
    set.set(p.id, Math.round(p.base || p.mpg || 0));
    draw();
  });
  $("reset").addEventListener("click", () => { set.clear(); draw(); });
  draw();
}

async function rapmView() {
  const rapm = await load("rapm.json");
  const seasons = Object.keys(rapm);
  const state = { season: seasons[0], key: "rapm", desc: true, q: "" };
  app.innerHTML = `<section class="p"><h2>Season RAPM <span class="ctl"><span class="tabs"><select id="season" aria-label="Season">${seasons.map((x) => `<option value="${x}">${x}</option>`).join("")}</select></span>
      <span class="tabs"><input id="q" type="search" placeholder="Filter" aria-label="Filter Players" autocomplete="off"></span><span id="count" class="dim"></span></span></h2>
    <div class="scroll"><table class="t" id="board"><thead><tr><th>#</th>${th("name", "Name", "l")}${th("team", "Tm", "l")}${th("rapm", "RAPM")}${th("o", "Off")}${th("d", "Def")}${th("poss", "Poss")}<th class="l hide-sm"></th></tr></thead>
    <tbody id="rows"></tbody></table></div></section>`;
  resizers = [];
  const tbody = document.getElementById("rows");
  const render = () => {
    const all = rapm[state.season].rows;
    const rank = new Map([...all].sort((a, b) => b.rapm - a.rapm).map((r, i) => [r.id, i + 1]));
    const max = Math.max(...all.map((r) => Math.abs(r.rapm)));
    const q = fold(state.q.trim());
    const rows = all.filter((r) => !q || fold(r.name).includes(q)).sort(by(state.key, state.desc));
    document.getElementById("count").textContent = `${rows.length}`;
    tbody.innerHTML = rows.map((r) => `<tr data-id="${r.id}"><td class="dim">${rank.get(r.id)}</td><td class="l w"><a href="#/player/${r.id}">${esc(r.name)}</a></td><td class="l">${r.team}</td>
      <td class="big">${sg(r.rapm)}</td><td class="${tone(r.o)}">${sg(r.o)}</td><td class="${tone(r.d)}">${sg(r.d)}</td><td class="dim">${int(r.poss)}</td><td class="l pre hide-sm">${diverge(r.rapm, max, 10)}</td></tr>`).join("");
  };
  render();
  sortable(document.getElementById("board"), state, render);
  goRow(tbody);
  document.getElementById("season").addEventListener("change", (e) => { state.season = e.target.value; render(); });
  document.getElementById("q").addEventListener("input", (e) => { state.q = e.target.value; render(); });
}

async function filmView(query = "") {
  const params = new URLSearchParams(query);
  const state = { q: params.get("q") || "", team: params.get("team") || "", kind: params.get("kind") || "", date: params.get("date") || "", player: params.get("player") || "", sort: params.get("sort") || "newest", offset: 0 };
  const summary = await api("/clips/summary").catch(() => null);
  if (!summary) { app.innerHTML = `<p class="msg">FILM ROOM OFFLINE</p>`; return; }
  const opt = (v, label, cur) => `<option value="${esc(v)}"${v === cur ? " selected" : ""}>${esc(label)}</option>`;
  app.innerHTML = `<div class="grid">
    <section class="p"><h2>Film Room <span class="ctl">
        <span class="tabs"><input id="fq" type="search" placeholder="Search Clips" aria-label="Search Clips" value="${esc(state.q)}" autocomplete="off"></span>
        <span class="tabs"><select id="fteam" aria-label="Team">${opt("", "All Teams", state.team)}${Object.keys(TEAM_NAMES).map((t) => opt(t, t, state.team)).join("")}</select></span>
        <span class="tabs"><select id="fkind" aria-label="Kind">${opt("", "All Kinds", state.kind)}${KINDS.map((k) => opt(k, k, state.kind)).join("")}</select></span>
        <span class="tabs"><select id="fdate" aria-label="Date">${opt("", "All Dates", state.date)}${summary.dates.map((d) => opt(d, day(d), state.date)).join("")}</select></span>
        ${tabs("fsort", [["newest", "Newest"], ["oldest", "Oldest"], ["shortest", "Shortest"]], state.sort)}
        <span id="fcount" class="dim"></span></span></h2>
      ${state.player ? `<p class="chip">Player: <b>${esc(state.player)}</b> <a href="#/film">Clear</a></p>` : ""}
      <div class="reel" id="reel"></div>
      <p class="more"><button type="button" class="tabs-btn" id="fmore" hidden>Load More</button></p>
    </section>
    <div class="stack">
      <section class="p"><h2>By Kind</h2><table class="t"><tbody>${Object.entries(summary.kinds).map(([k, c]) => `<tr data-kind="${esc(k)}"><td class="l w">${esc(k)}</td><td class="l bars">${"█".repeat(Math.round((c / Math.max(1, ...Object.values(summary.kinds))) * 16))}</td><td class="dim">${c}</td></tr>`).join("")}</tbody></table></section>
      <section class="p"><h2>By Team</h2><table class="t"><tbody>${Object.entries(summary.teams).filter(([t]) => TEAM_NAMES[t]).sort((a, b) => b[1] - a[1]).slice(0, 12).map(([t, c]) => `<tr data-fteam="${t}"><td class="l w">${t}</td><td class="l dim">${esc(TEAM_NAMES[t])}</td><td class="dim">${c}</td></tr>`).join("")}</tbody></table></section>
    </div></div>`;
  resizers = [];
  const reelEl = document.getElementById("reel"), more = document.getElementById("fmore");
  let shown = [];
  const fetchPage = async (append) => {
    if (!append) { state.offset = 0; shown = []; reelEl.innerHTML = `<p class="msg">SEARCHING…</p>`; }
    const d = await api("/clips", { q: state.q, team: state.team, kind: state.kind, date: state.date, player: state.player, sort: state.sort, limit: 24, offset: state.offset });
    shown = shown.concat(remember(d.clips));
    reel = shown;
    reelEl.innerHTML = shown.map(tile).join("") || `<p class="msg">NO CLIPS MATCH</p>`;
    document.getElementById("fcount").textContent = `${d.total}`;
    more.hidden = !d.hasMore;
    state.offset = shown.length;
  };
  const sync = () => {
    const q = new URLSearchParams(Object.entries({ q: state.q, team: state.team, kind: state.kind, date: state.date, player: state.player, sort: state.sort === "newest" ? "" : state.sort }).filter(([, v]) => v)).toString();
    history.replaceState(null, "", `#/film${q ? `?${q}` : ""}`);
    fetchPage(false);
  };
  reelEl.addEventListener("click", (e) => { const t = e.target.closest("[data-clip]"); if (t) openClip(clipStore.get(t.dataset.clip)); });
  let timer;
  document.getElementById("fq").addEventListener("input", (e) => { clearTimeout(timer); timer = setTimeout(() => { state.q = e.target.value; sync(); }, 250); });
  document.getElementById("fteam").addEventListener("change", (e) => { state.team = e.target.value; sync(); });
  document.getElementById("fkind").addEventListener("change", (e) => { state.kind = e.target.value; sync(); });
  document.getElementById("fdate").addEventListener("change", (e) => { state.date = e.target.value; sync(); });
  onTabs("fsort", (v) => { state.sort = v; sync(); });
  more.addEventListener("click", () => fetchPage(true));
  app.querySelectorAll("tr[data-kind]").forEach((tr) => tr.addEventListener("click", () => { state.kind = tr.dataset.kind; document.getElementById("fkind").value = state.kind; sync(); }));
  app.querySelectorAll("tr[data-fteam]").forEach((tr) => tr.addEventListener("click", () => { state.team = tr.dataset.fteam; document.getElementById("fteam").value = state.team; sync(); }));
  await fetchPage(false);
  const clipId = params.get("clip");
  if (clipId) api(`/clips/${encodeURIComponent(clipId)}`).then((c) => openClip(remember([c])[0])).catch(() => {});
}

async function methodView() {
  const meta = await load("meta.json");
  const rep = meta.report;
  const rows = Object.entries(rep.projection_rmse);
  const kept = { decay: "FADE", kalman: "KALMAN", linear: "MIX", gbdt: "BOOST" };
  const lineage = [
    ["Each box stat projected on its own: per 100, per attempt, minutes per game", "16 rates: points, 2PA, 3PA, FTA, AST, TOV, OREB, DREB, STL, BLK, PF, PFD, 2P%, 3P%, FT%, minutes"],
    ["Exponential decay by days since each game, a rate per stat", "Decay filter; half-life and prior weight tuned per stat"],
    ["Modified Kalman filter that learns faster when uncertain and after a team change", "Kalman filter; uncertainty grows per idle day (the offseason) and jumps on a trade"],
    ["Rates tuned with differential evolution on future games", "Same, on next-game error"],
    ["Gradient-boosted trees combine the two filters", "Decay, Kalman, a linear mix or GBDT, whichever wins a held-out season"],
    ["Box DPM from the projected box score", "Box AvPM: ridge of three-season RAPM on box rates"],
    ["On/off from play-by-play", "RAPM with a rating per season, tied to the player's other seasons"],
    ["Blend by career possessions: P/(P+10,000) offense, P/(P+6,000) defense", "0.8·P/(P+2,500) offense, 0.8·P/(P+250) defense: the box score always keeps a fifth"],
  ];
  const block = (title, body) => `<section class="p"><h2>${title}</h2><div class="help">${body}</div></section>`;
  app.innerHTML = `${block("Method", `
      <p><b>AvPM</b> (Avyay Plus-Minus) is the points per 100 possessions a player is expected to add over an average player in his <i>next</i> game, offense plus defense. It's a forecast, not a season summary: it moves every night as games come in.</p>
      <p>It started as a rebuild of <a class="amb" href="https://www.darko.app/about" target="_blank" rel="noopener">DARKO</a>, Kostya Medvedovsky's Daily Adjusted and Regressed Kalman Optimized projections, following his published method, and has since moved away from it where tests on future games said to. The original design is his; any errors here are this site's.</p>`)}
  <div class="grid two">
    ${block("1 · Box Projections", `
      <p>Every player's next-game box score, one stat at a time. Each stat runs through two filters over his games in date order.</p>
      <p><b>FADE</b> An average where a game <i>t</i> days ago counts 0.5^(t / half-life), pulled toward the league mean by a prior worth κ games.</p>
      <p><b>KALMAN</b> His true rate drifts like a random walk; each game is a noisy reading. Uncertainty grows with idle days and jumps on a trade, so the filter learns fastest when his role is most likely to have changed.</p>
      <p><b>BLEND</b> Both are tuned by differential evolution on next-game error, then combined by whichever of fade, Kalman, a linear mix or a boosted tree predicts a held-out season best. Fitted half-lives land near DARKO's: minutes about a week, points about 3½ months, 3P% about two seasons.</p>`)}
    ${block("2 · Ratings", `
      <p><b>BOX</b> The projected box score turned into points with weights from a ridge regression of three-season RAPM on box rates, split into offense and defense.</p>
      <p><b>ON/OFF</b> RAPM: regression of points per 100 on the ten players on the floor, with a rating for each player in each of the last seven seasons. The prior keeps a season close to the one before it and anchors it to the player's career level, so the rating follows real change without chasing a noisy month. A player who hasn't played yet this season is projected from his last few.</p>
      <p><b>AVPM</b> A blend of the two. On/off gets 0.8·P/(P+2,500) of the weight on offense and 0.8·P/(P+250) on defense, <i>P</i> being career possessions: none at a debut, and never more than 80%, so the box score always keeps a fifth. DARKO moves a veteran all the way to on/off; stopping at 80% predicted future games better here.</p>`)}
  </div>
  <section class="p"><h2>From DARKO ${info("Each piece of DARKO's published method, and what AvPM does instead.")}</h2><div class="scroll"><table class="t">
    <thead><tr><th class="l">DARKO</th><th class="l">AvPM</th></tr></thead>
    <tbody>${lineage.map(([a, b]) => `<tr><td class="l wrap">${a}</td><td class="l wrap w">${b}</td></tr>`).join("")}</tbody></table></div>
    <div class="help"><p class="dim">Not reproduced: rookie priors from age, draft slot and height; aging curves; rest, travel, opponent and seasonality adjustments. Newcomers start from the average debut line.</p></div></section>
  ${block("3 · Injuries &amp; Availability", `
      <p>Injury data is the NBA's own box-score code for every listed player who didn't play: injury, rest, G League, personal, or coach's decision. Nothing is scraped from news, and a gap in games alone is never read as an injury.</p>
      <p><b>RATINGS</b> Missed games don't move a player's AvPM; there's no game to learn from. The filters only see games he played, and the Kalman filter's uncertainty grows while he sits, so his first games back count for more.</p>
      <p><b>RETURNS</b> For the first 20 games after an injury-coded absence with the same team, the box half of his rating gets a small adjustment, fitted on returns before 2025-26 from his prior, recent minutes and box rates, form, experience and time off. It's usually a few tenths of a point, it is not diagnosis-specific, on/off is never touched, and a player still out gets no adjustment. The player page shows the report and the adjustment.</p>
      <p><b>TEAM MINUTES</b> A player's minutes are his average over his last 5 games <i>available</i>: injury, rest and G League games are skipped, so a starter back from injury returns at his usual minutes, while a coach's-decision DNP counts as zero. Anyone who missed the team's latest game counts as out until he plays again.</p>
      <p><b>GAME NIGHT</b> Game pages use the official inactive list instead: tonight's inactive players get no minutes, and the rest are refitted to 240. The live rotation model also scores the gap between the team at full strength and the team that's dressed.</p>
      <p class="dim">Report text is grouped by body region and condition (adapted from the IOC 2020 injury surveillance framework) for research on return timing; those return forecasts are not yet used in any rating.</p>`)}
  <div class="grid two">
    ${block("4 · Teams &amp; Games", `
      <p><b>TEAMS</b> Player AvPM × minutes, fitted to 240 a game (each player gives or takes in proportion to m × (48 − m), so stars move less than the bench), centred on the average team. 1 point ≈ 2.7 wins over a season. Pick any past night at the top and every team is rated as it stood then, from the games through that night.</p>
      <p><b>WIN %</b> Φ((margin + drift·r) / (20.3·√r)), r the share of 48 minutes left, drift = 3.73 + 2.14 × rating edge with tonight's actives. Fitted 2015-16 to 2024-25; Brier 0.144 on 2025-26.</p>
      <p><b>LIVE</b> Before the last five minutes of regulation, eligible games switch to a rotation model: projected minutes, availability, fouls, possession, score and clock.</p>
      <p><b>MARKETS</b> Kalshi and Polymarket prices are shown alongside for comparison, never as inputs.</p>`)}
    ${block("5 · Data &amp; Schedule", `
      <p><b>DATA</b> NBA play-by-play and box scores, regular season since 2003-04: the live feed from 2020-21, stats.nba.com before. Garbage time (Cleaning the Glass's definition) is dropped from RAPM.</p>
      <p><b>NIGHTLY</b> New games are pulled and everyone is re-scored at 00:00 PT.</p>
      <p><b>REFIT</b> Yearly, on October 1. Past ratings don't change within a season; a refit can shift the whole history once.</p>`)}
  </div>
  <div class="grid two">
    <section class="p"><h2>Box AvPM Fit</h2><table class="t"><tbody>
      <tr><td class="l">Offense R²</td><td class="big">${fx(rep.box_avpm["box_o weighted R^2"], 2)}</td></tr>
      <tr><td class="l">Defense R²</td><td class="big">${fx(rep.box_avpm["box_d weighted R^2"], 2)}</td></tr>
      <tr><td class="l">Player-Seasons</td><td>${int(rep.box_avpm["player-seasons"])}</td></tr>
      <tr><td class="l">On/Off Prior α</td><td>${int(rep.onoff_alpha)}</td></tr>
      <tr><td class="l">Model Fitted</td><td>${meta.model_fitted ? day(meta.model_fitted, { month: "short", day: "numeric", year: "numeric" }) : "–"}</td></tr>
      <tr><td class="l">Next Refit</td><td>OCT 1</td></tr>
    </tbody></table></section>
    <section class="p"><h2>Next-Game Error ${info("RMSE on a held-out season. Lower is better.")}</h2><div class="scroll"><table class="t">
      <thead><tr><th class="l">Stat</th><th>Career Avg</th><th>Fade</th><th>Kalman</th><th>Final</th><th>Gain</th><th class="l">Kept</th></tr></thead>
      <tbody>${rows.map(([k, r]) => { const best = r[r.chosen], gain = (1 - best / r["career average"]) * 100; return `<tr><td class="l w">${SHORT[k] || k}</td><td class="dim">${r["career average"].toFixed(4)}</td><td>${r.decay.toFixed(4)}</td><td>${r.kalman.toFixed(4)}</td><td class="big">${best.toFixed(4)}</td><td class="${tone(gain)}">${sg(gain, 1)}%</td><td class="l">${kept[r.chosen] || r.chosen}</td></tr>`; }).join("")}</tbody>
    </table></div></section>
  </div>`;
  resizers = [];
}

async function apiView() {
  const idx = await api("").catch(() => null);
  const base = location.origin;
  const ex = (path) => `<code>curl -s ${esc(base)}${esc(path)}</code>`;
  app.innerHTML = `<div class="grid">
    <section class="p"><h2>API <span class="ctl dim">JSON · No Key</span></h2><div class="help">
      <p><a class="amb" href="/api">/api</a> · <a class="amb" href="/llms.txt">/llms.txt</a></p>
      <p>${ex("/api/players?team=SAS&limit=5")}</p>
      <p>${ex("/api/players/wembanyama?history=false")}</p>
      <p>${ex("/api/clips?q=dunk&team=GSW")}</p>
      <p><b>CLI</b> <code>uv run nba players --team SAS</code> · <code>nba player jokic</code> · <code>nba clips curry --kind Three-Pointers</code> · <code>nba --json …</code></p>
    </div></section>
    <section class="p"><h2>Raw Data</h2><table class="t"><tbody>
      ${["meta.json", "players.json", "teams.json", "rapm.json"].map((f) => `<tr><td class="l"><a class="w" href="data/${f}">/data/${f}</a></td></tr>`).join("")}
      <tr><td class="l"><span class="w">/data/players/{id}.json</span></td></tr></tbody></table></section>
  </div>
  <section class="p"><h2>Endpoints</h2><div class="scroll"><table class="t api">
    <thead><tr><th class="l">Path</th><th class="l">Returns</th><th class="l">Parameters</th></tr></thead>
    <tbody>${idx ? idx.endpoints.map((e) => `<tr><td class="l"><a class="w" href="${e.path.includes("{") ? "#/api" : esc(e.path)}">GET ${esc(e.path)}</a></td><td class="l wrap">${esc(e.summary)}</td><td class="l wrap dim">${Object.entries(e.params).map(([k, v]) => `<b class="amb">${esc(k)}</b> ${esc(v)}`).join("<br>")}</td></tr>`).join("") : `<tr><td class="l dim">API Offline</td></tr>`}</tbody>
  </table></div></section>`;
  resizers = [];
}

// --------------------------------------------------------------------- games
// Live pages refresh themselves while a game is on; route() stops the timer.
let poll = null;
const every = (ms, fn) => { clearInterval(poll); poll = setInterval(() => { if (!document.hidden) fn(); }, ms); };
const SOURCES = [["model", "AvPM", "#ffa028", 2, "AvPM"], ["kalshi", "Kalshi", "#2f9bff", 1.5, "Kalshi"], ["polymarket", "Polymarket", "#ff6fa8", 1.5, "Poly"]];
const pct = (p) => (p == null ? "–" : `${Math.round(p * 100)}%`);
// A home-team probability as "<the side it favours> NN%".
const fav = (p, g) => (p == null ? "–" : p >= 0.5 ? `${g.home.team} ${pct(p)}` : `${g.away.team} ${pct(1 - p)}`);
// An expected home margin as a betting line: the favourite, minus the points.
const spread = (m, g) => (m == null ? "–" : `${m >= 0 ? g.home.team : g.away.team} −${Math.abs(m).toFixed(1)}`);
const tipTime = (iso) => (iso ? new Date(iso).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" }) : "");
const clockText = (period, clock) => `${period > 4 ? `OT${period - 4 > 1 ? period - 4 : ""}` : `Q${period}`} ${Math.floor(clock / 60)}:${String(Math.floor(clock % 60)).padStart(2, "0")}`;
const statusText = (g) => {
  if (g.status === 1) return tipTime(g.start);
  if (g.status === 3) return g.status_text.toUpperCase();
  if (/half|end/i.test(g.status_text) || !g.clock) return g.status_text.toUpperCase();
  return clockText(g.period, g.clock);
};
// Seconds since tip-off as a game clock.
const clockAt = (t) => (t >= 2880 ? clockText(5 + Math.floor((t - 2880) / 300), 300 - ((t - 2880) % 300)) : clockText(Math.min(4, 1 + Math.floor(t / 720)), t >= 2880 ? 0 : 720 - (t % 720)));

async function gamesView(query = "") {
  const params = new URLSearchParams(query);
  const data = await api("/games", { date: params.get("date") || asOf });
  const render = (d) => {
    const nav = (date, label) => (date ? `<a class="tabs" href="#/games?date=${date}"><button type="button" tabindex="-1">${label}</button></a>` : "");
    const rows = d.games.map((g) => {
      const live = g.status === 2, done = g.status === 3, o = g.odds || {};
      const score = (s) => (g.status === 1 ? "" : s.score);
      const won = (s, other) => (done && s.score > other.score ? " w" : done ? " dim" : "");
      const rec = (s) => `<span class="dim">${s.wins}-${s.losses}</span>`;
      const model = done ? (g.pregame == null ? "–" : `<span class="dim">Pre</span> ${fav(g.pregame, g)}`) : fav(g.wp, g);
      // Markets as the same side the model favours, so the three line up.
      const side = (p) => (p == null || g.wp == null ? "–" : pct(g.wp >= 0.5 ? p : 1 - p));
      return `<tr data-game="${g.id}" class="${live ? "live" : ""}">
        <td class="l ${live ? "amb" : "dim"}">${statusText(g)}</td>
        <td class="l${won(g.away, g.home)}"><a href="#/teams/${g.away.team}">${g.away.team}</a> ${rec(g.away)}</td><td class="big${won(g.away, g.home)}">${score(g.away)}</td>
        <td class="dim">@</td>
        <td class="l${won(g.home, g.away)}"><a href="#/teams/${g.home.team}">${g.home.team}</a> ${rec(g.home)}</td><td class="big${won(g.home, g.away)}">${score(g.home)}</td>
        <td class="l w">${model}</td>
        <td class="l pre hide-sm">${g.wp == null || done ? "" : `<span class="amb">${blocks(Math.max(g.wp, 1 - g.wp), 10)}</span>`}</td>
        <td class="w">${side(o.kalshi)}</td><td class="w">${side(o.polymarket)}</td>
        <td class="hide-sm">${done ? "" : spread(g.expected_margin, g)}</td>
        <td class="l dim hide-sm">${esc(g.tv.join(", "))}</td></tr>`;
    }).join("");
    const title = day(d.date, { weekday: "short", month: "short", day: "numeric" });
    app.innerHTML = `<section class="p"><h2>Games · ${title} ${info("Win % uses the rotation model when live inputs are available before the final five minutes of regulation; otherwise it uses AvPM, score and clock. Kalshi and Polymarket are each market's price for the same team.")}
      <span class="ctl">${nav(d.prev, "‹ Prev")}${d.date !== d.today ? nav(d.today, "Today") : ""}${nav(d.next, "Next ›")}</span></h2>
      <div class="scroll"><table class="t games"><thead><tr><th class="l"></th><th class="l">Away</th><th></th><th></th><th class="l">Home</th><th></th>
        <th class="l">Win %</th><th class="l hide-sm"></th><th>Kalshi</th><th>Poly</th><th class="hide-sm" title="Expected final margin, home team">Spread</th><th class="l hide-sm">TV</th></tr></thead>
      <tbody>${rows || `<tr><td class="l dim" colspan="12">No Games</td></tr>`}</tbody></table></div></section>`;
    app.querySelectorAll("tr[data-game]").forEach((tr) => tr.addEventListener("click", (e) => { if (!e.target.closest("a")) location.hash = `#/game/${tr.dataset.game}`; }));
  };
  render(data);
  resizers = [];
  if (data.games.some((g) => g.status === 2 || (g.status === 1 && new Date(g.start) - Date.now() < 3600e3))) {
    every(20000, () => api("/games", { date: data.date }).then(render).catch(() => {}));
  }
}

const GAME_TABS = [["overview", "Overview"], ["players", "Players"], ["plays", "Play-By-Play"], ["stats", "Team Stats"], ["odds", "Odds"]];

async function gameView(id, tab = "overview") {
  let g = await api(`/games/${id}`);
  const box = (s) => {
    const played = s.players.filter((p) => p.played), rest = s.players.filter((p) => !p.played);
    const line = (p) => `<tr data-id="${p.id}"><td class="l w"><a href="#/player/${p.id}">${esc(p.name)}</a>${p.starter ? ` <span class="dim">${esc(p.pos)}</span>` : ""}${p.on && g.status === 2 ? ` <span class="amb" title="On the floor">●</span>` : ""}</td>
      <td>${fx(p.min)}</td><td class="big">${p.pts}</td><td>${p.reb}</td><td>${p.ast}</td><td class="hide-sm">${p.stl}</td><td class="hide-sm">${p.blk}</td><td class="hide-sm">${p.tov}</td>
      <td class="hide-sm">${p.fgm}-${p.fga}</td><td class="hide-sm">${p.fg3m}-${p.fg3a}</td><td class="hide-sm">${p.ftm}-${p.fta}</td><td class="${tone(p.pm)}">${sg(p.pm, 0)}</td><td class="${tone(p.avpm)}">${sg(p.avpm)}</td></tr>`;
    const dnp = rest.map((p) => `<tr><td class="l dim">${esc(p.name)}</td><td class="l dim wrap" colspan="12">${esc(p.reason || "DNP")}</td></tr>`).join("");
    return `<section class="p"><h2>${esc(s.city)} ${esc(s.name)} <span class="ctl dim">${s.score ?? ""}</span></h2><div class="scroll"><table class="t cols">
      <colgroup><col>${[52, 44, 44, 44, 44, 44, 44, 64, 56, 56, 52, 64].map((w) => `<col style="width:${w}px">`).join("")}</colgroup>
      <thead><tr><th class="l">Player</th><th>Min</th><th>Pts</th><th>Reb</th><th>Ast</th><th class="hide-sm">Stl</th><th class="hide-sm">Blk</th><th class="hide-sm">TO</th><th class="hide-sm">FG</th><th class="hide-sm">3P</th><th class="hide-sm">FT</th><th>+/−</th><th>AvPM</th></tr></thead>
      <tbody>${played.map(line).join("")}${dnp}</tbody></table></div></section>`;
  };
  const expected = (s) => `<section class="p"><h2>${esc(s.city)} ${esc(s.name)} ${info("Each player's average over his last 5 games available, with anyone out tonight removed and the rest fitted to 240.")}</h2><table class="t cols">
    <colgroup><col><col style="width:80px"><col style="width:80px"><col style="width:96px"></colgroup>
    <thead><tr><th class="l">Player</th><th>Min</th><th>AvPM</th><th title="AvPM × Min / 48: what he adds to the team rating">Team Pts</th></tr></thead><tbody>
    ${s.strength.rotation.map((p) => `<tr data-id="${p.id}"><td class="l w"><a href="#/player/${p.id}">${esc(p.name)}</a></td><td>${fx(p.min)}</td><td class="${tone(p.avpm)}">${sg(p.avpm)}</td><td class="big ${tone(p.avpm)}">${sg((p.avpm * p.min) / 48)}</td></tr>`).join("") || `<tr><td class="l dim" colspan="4">No Rotation Yet</td></tr>`}</tbody></table></section>`;
  const out = () => {
    const rows = [g.away, g.home].flatMap((s) => s.strength.out.map((p) => `<tr><td class="l">${s.team}</td><td class="l w"><a href="#/player/${p.id}">${esc(p.name)}</a></td><td class="dim">${fx(p.min)} min</td><td class="${tone(p.avpm)}">${sg(p.avpm)}</td></tr>`));
    const rating = (s) => (s.strength.going_in != null ? "" : `<div><dt>${s.team}</dt><dd><span class="${tone(s.strength.rating)}">${sg(s.strength.rating)}</span>${s.strength.full != null && Math.abs(s.strength.full - s.strength.rating) > 0.005 ? ` <span class="dim">(Full ${sg(s.strength.full)})</span>` : ""}</dd></div>`);
    const outs = (side) => side.strength.out.map((p) => p.id).join(",");
    const play = `#/matchup?home=${g.home.team}&away=${g.away.team}${outs(g.home) ? `&home_out=${outs(g.home)}` : ""}${outs(g.away) ? `&away_out=${outs(g.away)}` : ""}`;
    return `<section class="p"><h2>Out ${info(g.actives ? "Rotation players not active tonight. Their minutes go to the rest of the rotation." : "Rosters post shortly before tip-off; until then, the whole rotation counts.")}<span class="ctl"><a class="tabs" href="${play}"><button type="button" tabindex="-1">Playground</button></a></span></h2>
      <dl class="kv one">${rating(g.away)}${rating(g.home)}</dl>
      <table class="t"><tbody>${rows.join("") || `<tr><td class="l dim">${g.actives ? "Nobody From The Rotation" : "Rosters Not Posted Yet"}</td></tr>`}</tbody></table></section>`;
  };
  const teamStats = () => {
    const a = g.away.stats, h = g.home.stats;
    if (!a || !h) return "";
    const pc = (m, x) => (x ? `${((m / x) * 100).toFixed(1)}` : "–");
    const row = (label, av, hv, better = 1) => `<tr><td class="${(av - hv) * better > 0 ? "w" : "dim"}">${av}</td><td class="l dim">${label}</td><td class="${(hv - av) * better > 0 ? "w" : "dim"}">${hv}</td></tr>`;
    return `<section class="p"><h2>Team Stats</h2><table class="t cmp"><thead><tr><th>${g.away.team}</th><th class="l"></th><th>${g.home.team}</th></tr></thead><tbody>
      ${row("FG%", pc(a.fgm, a.fga), pc(h.fgm, h.fga))}${row("3P", `${a.fg3m}-${a.fg3a}`, `${h.fg3m}-${h.fg3a}`, 0)}${row("FT", `${a.ftm}-${a.fta}`, `${h.ftm}-${h.fta}`, 0)}
      ${row("Rebounds", a.reb, h.reb)}${row("Off Reb", a.oreb, h.oreb)}${row("Assists", a.ast, h.ast)}${row("Turnovers", a.tov, h.tov, -1)}${row("Steals", a.stl, h.stl)}${row("Blocks", a.blk, h.blk)}
      ${row("Paint", a.paint, h.paint)}${row("Fast Break", a.fast, h.fast)}${row("2nd Chance", a.second, h.second)}${row("Off TO", a.off_tov, h.off_tov)}${row("Bench", a.bench, h.bench)}
      ${row("Biggest Lead", a.lead, h.lead)}${row("Best Run", a.run, h.run)}</tbody></table></section>`;
  };
  const swings = () => {
    const top = [...g.plays].filter((p) => p.swing).sort((x, y) => Math.abs(y.swing) - Math.abs(x.swing)).slice(0, 6);
    if (!top.length) return "";
    return `<section class="p"><h2>Biggest Swings ${info("Plays that moved the win probability most.")}</h2><table class="t"><tbody>
      ${top.map((p) => `<tr><td class="l dim">${clockText(p.period, p.clock)}</td><td class="l wrap">${esc(p.desc)}</td><td class="big">${sg(Math.abs(p.swing) * 100, 0)} ${p.swing > 0 ? g.home.team : g.away.team}</td></tr>`).join("")}</tbody></table></section>`;
  };
  const playRows = (filter) => {
    let list = [...g.plays].reverse();
    if (filter === "scoring") list = list.filter((p) => p.score);
    if (filter === "swings") list = list.filter((p) => Math.abs(p.swing || 0) >= 0.03);
    return list.slice(0, 400).map((p) => `<tr${p.score ? "" : ' class="quiet"'}><td class="l dim">${clockText(p.period, p.clock)}</td><td class="l">${p.team || ""}</td><td class="l wrap">${esc(p.desc)}</td>
      <td class="w">${p.sa}-${p.sh}</td><td>${fav(p.wp, g)}</td></tr>`).join("") || `<tr><td class="l dim">Nothing Yet</td></tr>`;
  };
  const hero = () => {
    const live = g.status === 2, o = g.odds || {};
    const side = (s, right) => `<div class="side${right ? " r" : ""}"><a href="#/teams/${s.team}"><b>${s.team}</b></a><span>${esc(s.name)}</span><span class="dim">${s.wins}-${s.losses}</span></div>`;
    const score = g.status === 1 ? `<span class="vs">${tipTime(g.start)}</span>` : `<span class="${g.away.score > g.home.score ? "w" : ""}">${g.away.score}</span><span class="dim">–</span><span class="${g.home.score > g.away.score ? "w" : ""}">${g.home.score}</span>`;
    const mkt = (k) => (o[k]?.price == null ? "–" : `<a href="${esc(o[k].url)}" target="_blank" rel="noopener">${fav(o[k].price, g)}</a>`);
    return `<section class="p scoreboard">${side(g.away)}<div class="mid"><div class="score">${score}</div><div class="${live ? "amb" : "dim"}">${g.status === 1 ? day(g.date, { weekday: "short", month: "short", day: "numeric" }) : statusText(g)}${g.arena ? ` · ${esc(g.arena)}` : ""}</div></div>${side(g.home, true)}
      <dl class="kv strip five">
        <div><dt>WIN % ${info(g.wp.model === "rotation-turnover" ? "Live rotation forecast: projected minutes, availability, fouls, possession, score and clock." : "AvPM of the active players, the score and the clock.")}</dt><dd>${fav(g.wp.now, g)}</dd></div>
        <div><dt>KALSHI</dt><dd>${mkt("kalshi")}</dd></div><div><dt>POLYMARKET</dt><dd>${mkt("polymarket")}</dd></div>
        <div><dt>PREGAME</dt><dd>${fav(g.wp.pregame, g)}</dd></div><div><dt>SPREAD ${info("Expected final margin before tip-off, from the two ratings.")}</dt><dd>${spread(g.wp.expected_margin, g)}</dd></div>
      </dl></section>`;
  };

  const lineScore = () => {
    const n = Math.max(4, g.away.periods.length, g.home.periods.length);
    const head = Array.from({ length: n }, (_, i) => `<th>${i < 4 ? `Q${i + 1}` : `OT${i > 4 ? i - 3 : ""}`}</th>`).join("");
    const row = (s) => `<tr><td class="l w"><a href="#/teams/${s.team}">${s.team}</a></td>${Array.from({ length: n }, (_, i) => `<td>${g.status === 2 && i + 1 > g.period ? "" : s.periods[i] ?? ""}</td>`).join("")}<td class="big">${s.score ?? ""}</td></tr>`;
    return `<section class="p"><h2>Score</h2><div class="scroll"><table class="t"><thead><tr><th class="l"></th>${head}<th>T</th></tr></thead><tbody>${row(g.away)}${row(g.home)}</tbody></table></div></section>`;
  };
  const leaders = () => {
    const top = (s) => [...s.players].filter((p) => p.played).sort((x, y) => y.pts - x.pts || y.reb + y.ast - x.reb - x.ast).slice(0, 3);
    const rows = [g.away, g.home].flatMap((s) => top(s).map((p, i) => `<tr data-id="${p.id}"><td class="l">${i ? "" : s.team}</td><td class="l w"><a href="#/player/${p.id}">${esc(p.name)}</a></td><td class="big">${p.pts}</td><td>${p.reb}</td><td>${p.ast}</td><td class="hide-sm dim">${p.fgm}-${p.fga}</td><td class="${tone(p.pm)}">${sg(p.pm, 0)}</td></tr>`));
    return rows.length ? `<section class="p"><h2>Leaders <span class="ctl"><a class="tabs" href="#/game/${id}/players"><button type="button" tabindex="-1">Box Score</button></a></span></h2><table class="t"><thead><tr><th class="l"></th><th class="l"></th><th>Pts</th><th>Reb</th><th>Ast</th><th class="hide-sm">FG</th><th>+/−</th></tr></thead><tbody>${rows.join("")}</tbody></table></section>` : "";
  };
  const odds = () => {
    const o = g.odds || {};
    const first = (pts) => (pts?.length ? pts[0][1] : null);
    const rows = [["AvPM", g.wp.now, g.wp.pregame, null, null], ...[["Kalshi", "kalshi"], ["Polymarket", "polymarket"]].filter(([, k]) => o[k]).map(([l, k]) => [l, o[k].price, first(o[k].history), o[k].volume, o[k].url])];
    const gap = (p) => { if (p == null || g.wp.now == null) return "–"; const d = Math.round((p - g.wp.now) * 100); return d ? sg(d, 0) : "0"; };
    return `<section class="p"><h2>Odds ${info("Each source's chance for the same team. Gap: market minus the model, in points.")}</h2><div class="scroll"><table class="t"><thead><tr><th class="l">Source</th><th>Now</th><th>Pregame</th><th>Gap</th><th class="hide-sm">Volume</th><th class="l"></th></tr></thead><tbody>
      ${rows.map(([l, now, pre, vol, url]) => `<tr><td class="l w">${l}</td><td class="big">${fav(now, g)}</td><td>${fav(pre, g)}</td><td>${l === "AvPM" ? "" : gap(now)}</td><td class="hide-sm dim">${vol == null ? "" : `$${int(vol)}`}</td><td class="l">${url ? `<a class="amb" href="${esc(url)}" target="_blank" rel="noopener">Market</a>` : ""}</td></tr>`).join("")}
      </tbody></table></div><dl class="kv"><div><dt>SPREAD</dt><dd>${spread(g.wp.expected_margin, g)}</dd></div><div><dt>RATING EDGE</dt><dd>${g.home.team} ${sg(g.wp.diff)}</dd></div></dl></section>`;
  };
  const chartPanel = () => `<section class="p"><h2>Win Probability ${info("Score-clock model history (not the current rotation forecast), with each market's price at that moment. Hover for the play.")}</h2><div class="legend picks" id="wplegend">${SOURCES.filter(([k]) => k === "model" || g.odds?.[k]).map(([k, l, c]) => `<button type="button" data-k="${k}" aria-pressed="${wpShown.has(k)}"><i style="background:${c}"></i>${l}</button>`).join("")}</div><div class="chart" id="wpchart"></div></section>`;
  const playsPanel = () => `<section class="p"><h2>Play-By-Play <span class="ctl">${tabs("pfilter", [["all", "All"], ["scoring", "Scoring"], ["swings", "Swings"]], filter)}</span></h2><div class="scroll"><table class="t plays"><thead><tr><th class="l">Clock</th><th class="l"></th><th class="l">Play</th><th>${g.away.team}-${g.home.team}</th><th>Win %</th></tr></thead><tbody id="plays">${playRows(filter)}</tbody></table></div></section>`;

  const tabList = () => (g.status === 1 ? GAME_TABS.filter(([k]) => ["overview", "players", "odds"].includes(k)) : GAME_TABS);
  if (!tabList().some(([k]) => k === tab)) tab = "overview";
  let filter = "all";
  const body = () => {
    const pre = g.status === 1;
    const rosters = () => (g.away.players.length ? box(g.away) + box(g.home) : expected(g.away) + expected(g.home));
    if (tab === "players") return `<div class="stack">${pre ? rosters() : box(g.away) + box(g.home)}</div>`;
    if (tab === "plays") return playsPanel();
    if (tab === "stats") return `<div class="grid"><div class="stack">${teamStats()}</div><div class="stack">${lineScore()}</div></div>`;
    if (tab === "odds") return odds();
    if (pre) return `<div class="grid"><div class="stack">${rosters()}</div><div class="stack">${out()}</div></div>`;
    return `${chartPanel()}<div class="grid"><div class="stack">${lineScore()}${leaders()}</div><div class="stack">${out()}${swings()}</div></div>`;
  };
  const paint = () => {
    app.innerHTML = `${hero()}${pageTabs(`#/game/${id}`, tabList(), tab)}<div id="gbody">${body()}</div>`;
    app.querySelectorAll("#gbody tbody").forEach(goRow);
    const chart = document.getElementById("wpchart");
    if (chart) {
      wpChart(chart, g);
      document.getElementById("wplegend").addEventListener("click", (e) => {
        const b = e.target.closest("button[data-k]");
        if (!b) return;
        const k = b.dataset.k;
        if (wpShown.has(k) && wpShown.size === 1) return; // keep at least one line
        wpShown.has(k) ? wpShown.delete(k) : wpShown.add(k);
        b.setAttribute("aria-pressed", String(wpShown.has(k)));
        try { localStorage.setItem("wpShown", JSON.stringify([...wpShown])); } catch {}
        wpChart(chart, g);
      });
    } else resizers = [];
    if (document.getElementById("pfilter")) onTabs("pfilter", (v) => { filter = v; document.getElementById("plays").innerHTML = playRows(filter); });
  };
  paint();
  if (g.status !== 3) {
    every(g.status === 2 ? 15000 : 60000, async () => {
      const next = await api(`/games/${id}`).catch(() => null);
      if (!next) return;
      if (next.status !== g.status) return route(); // tip-off or the final buzzer: rebuild the page
      g = next;
      const y = scrollY;
      paint();
      scrollTo(0, y);
    });
  }
}

// Home win probability over the game, with each market alongside.
// Which lines the chart shows: picked in its legend, remembered in this browser.
const wpShown = new Set((() => { try { return JSON.parse(localStorage.getItem("wpShown")) || 0; } catch { return 0; } })() || ["model", "kalshi", "polymarket"]);

function wpChart(el, g) {
  const series = [];
  if (wpShown.has("model")) series.push({ key: "model", pts: g.wp.series.map(([t, p]) => [t, p]) });
  for (const k of ["kalshi", "polymarket"]) if (wpShown.has(k) && g.odds?.[k]?.history?.length) series.push({ key: k, pts: g.odds[k].history });
  if (!series.length) { el.innerHTML = `<p class="msg">PICK A LINE ABOVE</p>`; resizers = []; return; }
  const meta = Object.fromEntries(SOURCES.map(([k, l, c, w, short]) => [k, { l, c, w, short }]));
  const lastT = Math.max(...series.flatMap((s) => s.pts.map((p) => p[0])), 0);
  const len = Math.max(2880, g.period > 4 ? 2880 + (g.period - 4) * 300 : 0, lastT);
  const now = g.status === 2 ? Math.min(len, Math.max(lastT, ...g.plays.slice(-1).map((p) => p.t))) : lastT;
  const at = (pts, t) => { let v = null; for (const [x, p] of pts) { if (x > t) break; v = p; } return v; };
  const draw = () => {
    const w = Math.max(320, el.clientWidth - 16), h = Math.round(Math.min(340, Math.max(220, w * 0.34)));
    const m = { t: 14, r: w < 600 ? 104 : 128, b: 22, l: 40 };
    const X = (t) => m.l + (t / len) * (w - m.l - m.r), Y = (p) => m.t + (1 - p) * (h - m.t - m.b);
    let s = `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${g.home.team} win probability through the game">`;
    for (const p of [0, 0.25, 0.5, 0.75, 1]) {
      const label = p === 0.5 ? "50" : p > 0.5 ? `${Math.round(p * 100)}` : `${Math.round((1 - p) * 100)}`;
      s += `<line class="${p === 0.5 ? "zero" : "grid-l"}" x1="${m.l}" x2="${w - m.r}" y1="${Y(p)}" y2="${Y(p)}"/><text x="${m.l - 6}" y="${Y(p)}" dy="0.32em" text-anchor="end">${label}</text>`;
    }
    s += `<text class="side" x="${m.l + 4}" y="${m.t + 10}">${g.home.team}</text><text class="side" x="${m.l + 4}" y="${h - m.b - 4}">${g.away.team}</text>`;
    for (let q = 1; q < 4; q++) s += `<line class="season" x1="${X(q * 720)}" x2="${X(q * 720)}" y1="${m.t}" y2="${h - m.b}"/>`;
    for (let q = 0; q < 4; q++) s += `<text x="${X(q * 720 + 360)}" y="${h - 6}" text-anchor="middle">Q${q + 1}</text>`;
    for (let o = 0; 2880 + o * 300 < len; o++) s += `<line class="season" x1="${X(2880 + o * 300)}" x2="${X(2880 + o * 300)}" y1="${m.t}" y2="${h - m.b}"/><text x="${X(2880 + o * 300 + 150)}" y="${h - 6}" text-anchor="middle">OT${o ? o + 1 : ""}</text>`;
    const ends = [];
    for (const se of [...series].reverse()) {
      const { c, w: sw } = meta[se.key];
      const pts = [...se.pts];
      if (g.status === 2 && pts.length) pts.push([now, pts.at(-1)[1]]); // carry the latest value to now
      const d = pts.map(([t, p], i) => `${i ? "L" : "M"}${X(t).toFixed(1)},${Y(p).toFixed(1)}`).join("");
      s += `<path d="${d}" fill="none" stroke="${c}" stroke-width="${sw}" stroke-linejoin="round"/>`;
      const [t, p] = pts.at(-1);
      ends.push({ key: se.key, x: X(t), y: Y(p), p, c });
    }
    // Direct labels at the line ends, nudged apart so they don't overlap.
    ends.sort((a, b) => a.y - b.y);
    ends.forEach((e, i) => { e.ly = i ? Math.max(e.y, ends[i - 1].ly + 13) : e.y; });
    const over = (ends.at(-1)?.ly ?? 0) - (h - m.b);
    if (over > 0) ends.forEach((e) => { e.ly = Math.max(m.t, e.ly - over); }); // keep them inside the plot
    for (const e of ends) {
      const ly = e.ly;
      s += `<circle cx="${e.x}" cy="${e.y}" r="3" fill="${e.c}"/><text class="end" x="${w - m.r + 8}" y="${ly}" dy="0.32em" style="fill:${e.c}">${meta[e.key].short} ${fav(e.p, g)}</text>`;
    }
    s += `<g class="hov" style="display:none"><line class="cross" y1="${m.t}" y2="${h - m.b}"/>${series.map((se) => `<circle r="4" fill="${meta[se.key].c}"/>`).join("")}</g>`;
    s += `<rect x="${m.l}" y="0" width="${w - m.l - m.r}" height="${h}" fill="transparent" style="cursor:crosshair"/></svg>`;
    el.innerHTML = s;
    const svg = el.querySelector("svg"), hov = svg.querySelector(".hov"), cross = hov.querySelector("line"), dots = hov.querySelectorAll("circle");
    svg.addEventListener("pointermove", (e) => {
      const r = svg.getBoundingClientRect(), px = ((e.clientX - r.left) / r.width) * w;
      const t = Math.max(0, Math.min(now || len, ((px - m.l) / (w - m.l - m.r)) * len));
      hov.style.display = "";
      cross.setAttribute("x1", X(t)); cross.setAttribute("x2", X(t));
      const vals = series.map((se, k) => { const v = at(se.pts, t); dots[k].setAttribute("cx", X(t)); dots[k].setAttribute("cy", v == null ? -99 : Y(v)); return [se.key, v]; });
      const play = [...g.plays].reverse().find((p) => p.t <= t);
      showTip(`<b>${clockAt(t)}${play ? ` · ${g.away.team} ${play.sa}–${play.sh} ${g.home.team}` : ""}</b>
        ${vals.map(([k, v]) => `<span><i style="color:${meta[k].c}">${meta[k].l}</i>${fav(v, g)}</span>`).join("")}${play ? `<span class="wrap">${esc(play.desc)}</span>` : ""}`, e);
    });
    svg.addEventListener("pointerleave", () => { hov.style.display = "none"; hideTip(); });
  };
  draw();
  resizers = [draw];
}

// ----------------------------------------------------------- command line
const cmd = document.getElementById("cmd"), sug = document.getElementById("sug");
const COMMANDS = [["PLAYERS", "#/"], ["TEAMS", "#/teams"], ["GAMES", "#/games"], ["SCORES", "#/games"], ["RAPM", "#/rapm"], ["METHOD", "#/method"], ["HELP", "#/method"], ["FILM", "#/film"], ["MATCHUP", "#/matchup"], ["PLAYGROUND", "#/matchup"], ["WIN PROBABILITY", "#/matchup"], ["API", "#/api"]];
let index = null, indexOf = null, picks = [], sel = 0;
async function buildIndex() {
  if (index && indexOf === asOf) return index;
  indexOf = asOf;
  const players = await at("players.json");
  index = [
    ...COMMANDS.map(([c, href]) => ({ k: "CMD", n: c, href, key: fold(c) })),
    ...Object.entries(TEAM_NAMES).map(([t, name]) => ({ k: "TEAM", n: `${t}  ${name}`, href: `#/teams/${t}`, key: fold(`${t} ${name}`) })),
    ...[...players].sort((a, b) => b.avpm - a.avpm).map((p) => ({ k: p.team, n: p.name, r: sg(p.avpm), href: `#/player/${p.id}`, key: fold(p.name) })),
  ];
  return index;
}
function paint() {
  sug.hidden = !picks.length;
  sug.innerHTML = picks.map((x, i) => `<li role="option" data-i="${i}" aria-selected="${i === sel}"><span class="k">${x.k}</span><span class="n">${esc(x.n)}</span><span>${x.r || ""}</span></li>`).join("");
}
cmd.addEventListener("input", async () => {
  const raw = cmd.value.trim(), q = fold(raw);
  const idx = await buildIndex();
  const film = q.startsWith("film ") ? raw.slice(5).trim() : "";
  picks = film ? [] : q ? idx.filter((x) => x.key.startsWith(q) || x.key.includes(` ${q}`) || (q.length > 2 && x.key.includes(q))).slice(0, 8) : [];
  if (film || q.length > 2) picks.push({ k: "FILM", n: `Search Clips For "${film || raw}"`, href: `#/film?q=${encodeURIComponent(film || raw)}` });
  sel = 0;
  paint();
});
const go = (x) => { if (!x) return; location.hash = x.href; cmd.value = ""; picks = []; paint(); cmd.blur(); };
cmd.addEventListener("keydown", (e) => {
  if (e.key === "ArrowDown") { sel = Math.min(picks.length - 1, sel + 1); paint(); e.preventDefault(); }
  else if (e.key === "ArrowUp") { sel = Math.max(0, sel - 1); paint(); e.preventDefault(); }
  else if (e.key === "Enter") go(picks[sel]);
  else if (e.key === "Escape") { cmd.value = ""; picks = []; paint(); cmd.blur(); }
});
sug.addEventListener("mousedown", (e) => { const li = e.target.closest("li"); if (li) { e.preventDefault(); go(picks[+li.dataset.i]); } });
cmd.addEventListener("blur", () => setTimeout(() => { picks = []; paint(); }, 100));
addEventListener("keydown", (e) => {
  if (!overlay.hidden) {
    if (e.key === "Escape") closeClip();
    if (e.target.closest("input, select, textarea")) return;
    if (e.key === "n" || e.key === "N") stepClip(1);
    if (e.key === "p" || e.key === "P") stepClip(-1);
    return;
  }
  if (e.target.closest("input, select, textarea") || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key === "/") { e.preventDefault(); cmd.focus(); }
  const nav = { 1: "#/", 2: "#/teams", 3: "#/games", 4: "#/film", 5: "#/matchup" }[e.key];
  if (nav) location.hash = nav;
});

// ------------------------------------------------------------------ playground
// Win Probability Playground: two teams, each team's rotation to edit (rule players out,
// drag minutes), and what the site's model makes of the game. Every number comes from
// /api/matchup (nba/web/matchup.py), so the page and the API never disagree.
const MATCHUP_NOTE = "Each team starts from its Teams-page rotation: every player's minutes over his last 5 games available, fitted to 240. Rule a player out or drag his minutes; the rating is AvPM × minutes / 48, and the rating difference gives the Games page's pregame win probability and spread.";
const idMinutes = (s) => new Map((s || "").split(",").map((x) => x.split(":").map(Number)).filter(([id, m]) => id > 0 && Number.isFinite(m)));
const idList = (s) => (s || "").split(",").map((x) => x.trim()).filter(Boolean);

async function matchupView(query = "") {
  const q = new URLSearchParams(query || "");
  const teams = await at("teams.json");
  const abbrs = teams.map((t) => t.team).sort();
  const known = (t) => abbrs.includes((t || "").toUpperCase());
  const state = {
    home: (q.get("home") || "").toUpperCase(), away: (q.get("away") || "").toUpperCase(),
    venue: q.get("venue") === "neutral" ? "neutral" : "home", fill: q.get("fill") === "manual" ? "manual" : "auto",
    set: { home: idMinutes(q.get("home_minutes")), away: idMinutes(q.get("away_minutes")) },
    // Players out by name (links from elsewhere); turned into ids by the first answer.
    names: { home: idList(q.get("home_out")), away: idList(q.get("away_out")) },
  };
  if (!known(state.home) || !known(state.away) || state.home === state.away) {
    [state.home, state.away] = [teams[0].team, teams[1].team];
    state.set = { home: new Map(), away: new Map() };
  }
  const opts = (cur) => abbrs.map((t) => `<option value="${t}"${t === cur ? " selected" : ""}>${t} · ${esc(teamName(t))}</option>`).join("");
  const sidePanel = (k) => `<section class="p mu-side" id="mus-${k}"><h2><span data-f="title"></span><span class="ctl"><span class="dim" data-f="assigned"></span><span class="tabs"><button type="button" data-reset="${k}">Reset</button></span></span></h2>
    <dl class="kv strip"><div><dt>OFF</dt><dd data-f="o"></dd></div><div><dt>DEF</dt><dd data-f="d"></dd></div><div><dt>NET</dt><dd data-f="net"></dd></div><div><dt>RANK</dt><dd data-f="rank"></dd></div></dl>
    <div class="scroll"><table class="t mu"><thead><tr><th class="l">Player</th><th></th><th class="l">Minutes</th><th>Min</th><th class="hide-sm">Base</th><th class="hide-sm">AvPM</th><th title="AvPM × Min / 48: what he adds to the team rating">Team Pts</th><th class="hide-sm" title="Change in team points from the baseline rotation">Δ</th></tr></thead><tbody data-f="rows"></tbody></table></div>
    <h3 class="sub-h">Expected Rotation ${info("Each player's chance of being on the floor in each minute: his minute-by-minute usage this season, rescaled so his row adds to his minutes and every minute has five players.")}</h3>
    <div class="chart rot mu-chart" data-f="chart"></div></section>`;
  app.innerHTML = `<section class="p mu-board"><h2>Win Probability Playground ${info(MATCHUP_NOTE)}<span class="ctl">${asOfNote()}
      ${tabs("mu-venue", [["home", "Home Court"], ["neutral", "Neutral"]], state.venue)}
      <span class="tabs"><button type="button" id="mu-swap" title="Swap home and away">⇄ Swap</button></span>
      ${tabs("mu-fill", [["auto", "Auto Fill"], ["manual", "Manual"]], state.fill)}
      <span class="tabs"><button type="button" id="mu-reset">Reset All</button></span></span></h2>
    <div class="mu-top">
      <div class="side"><span class="tabs"><select id="mu-away" aria-label="Away team">${opts(state.away)}</select></span><b data-g="away-team"></b><span class="dim" data-g="away-net"></span></div>
      <div class="mid"><div class="score" data-g="fav"></div><div data-g="where"></div></div>
      <div class="side r"><span class="tabs"><select id="mu-home" aria-label="Home team">${opts(state.home)}</select></span><b data-g="home-team"></b><span class="dim" data-g="home-net"></span></div>
    </div>
    <div class="wpbar" aria-hidden="true"><span class="a" data-g="bar-a"></span><span class="h" data-g="bar-h"></span><i data-g="bar-base" title="Baseline"></i></div>
    <dl class="kv strip five">
      <div><dt data-g="wp-label">WIN %</dt><dd data-g="wp"></dd></div>
      <div><dt>SPREAD ${info("Expected final margin, as a betting line: the favourite, minus the points.")}</dt><dd data-g="spread"></dd></div>
      <div><dt>80% RANGE ${info("Final margins land in this range 8 times in 10 (one standard deviation is 13.2 points).")}</dt><dd data-g="range"></dd></div>
      <div><dt>VS BASELINE</dt><dd data-g="dwp"></dd></div>
      <div><dt>SPREAD MOVE</dt><dd data-g="dspread"></dd></div>
    </dl>
    <p class="chip mu-tonight" id="mu-tonight" hidden></p></section>
    <div class="grid two">${sidePanel("away")}${sidePanel("home")}</div>
    <section class="p"><h2>Model ${info("What the numbers above assume. Constants are fitted on 2015-16 to 2024-25.")}</h2><div class="notes" id="mu-model"></div></section>`;

  const $ = (id) => document.getElementById(id);
  const g = (k) => app.querySelector(`[data-g="${k}"]`);
  const panel = (k) => $(`mus-${k}`);
  const f = (k, name) => panel(k).querySelector(`[data-f="${name}"]`);
  let data = null, ctrl = null, timer = 0;
  const signed = (v, d = 2) => `<span class="${tone(v)}">${sg(v, d)}</span>`;
  const delta = (v, d = 2) => (Math.abs(v) < 0.005 ? "" : ` <span class="${tone(v)} dsm">${sg(v, d)}</span>`);

  const params = () => {
    const p = new URLSearchParams();
    p.set("home", state.home); p.set("away", state.away);
    if (state.venue !== "home") p.set("venue", state.venue);
    if (state.fill !== "auto") p.set("fill", state.fill);
    for (const k of ["home", "away"]) {
      if (state.set[k].size) p.set(`${k}_minutes`, [...state.set[k]].map(([id, m]) => `${id}:${Math.round(m * 10) / 10}`).join(","));
      if (state.names[k].length) p.set(`${k}_out`, state.names[k].join(","));
    }
    if (asOf) p.set("date", asOf);
    return p;
  };
  const writeHash = () => history.replaceState(null, "", `#/matchup?${params().toString().replaceAll("%3A", ":").replaceAll("%2C", ",")}`);

  async function refresh() {
    ctrl?.abort();
    ctrl = new AbortController();
    const mine = ctrl;
    writeHash();
    try {
      const r = await fetch(`/api/matchup?${params()}`, { signal: mine.signal });
      const body = await r.json();
      if (!r.ok) throw new Error(body.error || r.status);
      if (mine !== ctrl) return;
      data = body;
      for (const k of ["home", "away"]) {
        if (!state.names[k].length) continue;
        // Names from the link are now ids: keep the outs, drop the names.
        for (const p of data[k].players) if (p.set && !state.set[k].has(p.id)) state.set[k].set(p.id, p.min);
        state.names[k] = [];
      }
      paint();
      writeHash();
    } catch (err) {
      if (err.name === "AbortError") return;
      $("mu-model").innerHTML = `<p class="neg">${esc(err.message)}</p>`;
    }
  }
  const soon = () => { clearTimeout(timer); timer = setTimeout(refresh, 70); };

  const favText = (p, home, away) => (p >= 0.5 ? `${home} ${(p * 100).toFixed(1)}%` : `${away} ${((1 - p) * 100).toFixed(1)}%`);
  const line = (m, home, away) => (Math.abs(m) < 0.05 ? "PICK" : `${m > 0 ? home : away} −${Math.abs(m).toFixed(1)}`);

  function paint() {
    const d = data, h = d.home.team, a = d.away.team, s = d.scenario, b = d.baseline;
    g("away-team").textContent = d.away.name; g("home-team").textContent = d.home.name;
    for (const k of ["home", "away"]) g(`${k}-net`).innerHTML = `Net ${sg(d[k].net)}${d[k].change ? ` (${sg(d[k].change)})` : ""} · #${d[k].rank}`;
    g("fav").innerHTML = `<span class="w">${favText(s.wp, h, a)}</span>`;
    g("where").innerHTML = d.venue === "neutral" ? `<span class="dim">Neutral Floor</span>` : `<span class="dim">${a} @ ${h}</span>`;
    g("bar-a").style.width = `${(1 - s.wp) * 100}%`; g("bar-a").textContent = `${a} ${Math.round((1 - s.wp) * 100)}%`;
    g("bar-h").style.width = `${s.wp * 100}%`; g("bar-h").textContent = `${h} ${Math.round(s.wp * 100)}%`;
    g("bar-base").style.left = `${(1 - b.wp) * 100}%`;
    g("bar-base").hidden = Math.abs(d.delta.wp) < 0.0005;
    g("wp-label").textContent = `${h} WIN %`;
    g("wp").textContent = `${(s.wp * 100).toFixed(1)}%`;
    g("spread").textContent = line(s.margin, h, a);
    g("range").textContent = `${h} ${sg(s.range[0], 0)} to ${sg(s.range[1], 0)}`;
    g("dwp").innerHTML = Math.abs(d.delta.wp) < 0.0005 ? `<span class="dim">Baseline</span>` : `${h} <span class="${tone(d.delta.wp)}">${sg(d.delta.wp * 100, 1)}</span> <span class="dim">pts</span>`;
    g("dspread").innerHTML = Math.abs(d.delta.margin) < 0.05 ? `<span class="dim">Was ${line(b.margin, h, a)}</span>` : `<span class="${tone(d.delta.margin)}">${h} ${sg(d.delta.margin, 1)}</span> <span class="dim">· Was ${line(b.margin, h, a)}</span>`;
    paintSide("away"); paintSide("home");
    const m = d.model;
    $("mu-model").innerHTML = `<p><b>Win %</b> = Φ((${fx(m.hca, 2)} + ${fx(m.slope, 2)} × diff) / ${fx(m.sigma, 2)}) · <b>Spread</b> = ${fx(m.margin_hca, 2)} + ${fx(m.margin_slope, 2)} × diff · diff = ${h} net − ${a} net = <b class="w">${sg(s.diff)}</b> <span class="dim">(baseline ${sg(b.diff)})</span></p>
      <ul>${m.assumptions.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>`;
  }

  function paintSide(k) {
    const d = data[k], el = panel(k), set = state.set[k];
    f(k, "title").innerHTML = `<a href="#/teams/${d.team}">${d.team}</a> ${esc(d.name)} <span class="dim">${k === "home" ? (data.venue === "home" ? "Home" : "") : data.venue === "home" ? "Away" : ""}</span>`;
    const assigned = d.assigned;
    f(k, "assigned").innerHTML = Math.abs(assigned - 240) < 0.5 ? `240 / 240 Min` : `<span class="neg">${fx(assigned)} / 240 Min · Scaled</span>`;
    f(k, "o").innerHTML = signed(d.o) + delta(d.o - d.base.o);
    f(k, "d").innerHTML = signed(d.d) + delta(d.d - d.base.d);
    f(k, "net").innerHTML = signed(d.net) + delta(d.change);
    f(k, "rank").innerHTML = `#${d.rank}${d.rank !== d.base.rank ? ` <span class="dim dsm">was #${d.base.rank}</span>` : ""}`;
    el.querySelector(`[data-reset]`).disabled = !set.size;
    const tbody = f(k, "rows");
    if (tbody.dataset.team !== d.team) {
      tbody.dataset.team = d.team;
      const row = (p) => `<tr data-pid="${p.id}"><td class="l w nm"><a href="#/player/${p.id}">${esc(p.name)}</a>${p.starts >= 3 ? ` <span class="dim">S</span>` : ""}</td>
        <td><button type="button" class="io" data-io="${p.id}"></button></td>
        <td class="l rng"><input type="range" min="0" max="48" step="0.5" data-mr="${p.id}" aria-label="${esc(p.name)} minutes"></td>
        <td><input class="mi" type="number" inputmode="decimal" min="0" max="48" step="1" data-mi="${p.id}" aria-label="${esc(p.name)} minutes"></td>
        <td class="dim hide-sm">${fx(p.base)}</td><td class="hide-sm ${tone(p.avpm)}">${sg(p.avpm)}</td><td class="big" data-imp></td><td class="hide-sm" data-chg></td></tr>`;
      const playing = d.players.filter((p) => p.base > 0), bench = d.players.filter((p) => !(p.base > 0));
      tbody.innerHTML = playing.map(row).join("") + (bench.length ? `<tr class="div"><td class="l dim" colspan="8">Outside The Rotation</td></tr>${bench.map(row).join("")}` : "");
    }
    for (const p of d.players) {
      const tr = tbody.querySelector(`tr[data-pid="${p.id}"]`);
      const out = p.min === 0;
      tr.classList.toggle("off", out && p.base > 0);
      const io = tr.querySelector("[data-io]");
      io.textContent = out ? (p.base > 0 ? "Out" : "Add") : "In";
      io.className = `io ${out ? (p.base > 0 ? "out" : "add") : "in"}`;
      io.title = out ? (p.base > 0 ? "Bring him back" : "Put him in the rotation") : "Rule him out";
      const mr = tr.querySelector("[data-mr]"), mi = tr.querySelector("[data-mi]");
      if (document.activeElement !== mr) mr.value = p.min;
      mr.style.setProperty("--fill", `${(p.min / 48) * 100}%`);
      mr.style.setProperty("--base", `${(p.base / 48) * 100}%`);
      if (document.activeElement !== mi) mi.value = p.min > 0 ? p.min.toFixed(1) : "";
      mi.placeholder = p.base > 0 ? "OUT" : "–";
      mi.classList.toggle("set", set.has(p.id));
      const imp = tr.querySelector("[data-imp]"); imp.textContent = sg(p.impact); imp.className = `big ${tone(p.impact)}`;
      const chg = tr.querySelector("[data-chg]"); chg.textContent = Math.abs(p.change) < 0.005 ? "" : sg(p.change); chg.className = `hide-sm ${tone(p.change)}`;
    }
    drawChart(f(k, "chart"), d);
  }

  function drawChart(el, d) {
    if (!d.chart) { el.innerHTML = `<p class="msg">No minute-by-minute data for this season.</p>`; return; }
    const names = new Map(d.players.map((p) => [p.id, p]));
    const NAME_W = 112, ROW = 18, top = 18, w = Math.max(300, el.clientWidth - 16), h = top + d.chart.length * ROW + 4;
    const X = (m) => NAME_W + (m / 48) * (w - NAME_W - 4);
    let s = `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Expected rotation chart">`;
    d.chart.forEach((r, i) => {
      const y = top + i * ROW, p = names.get(r.id);
      s += `<text class="nm" x="2" y="${y + ROW / 2}" dy="0.32em">${esc(surname(p.name).slice(0, 11))}</text><text x="${NAME_W - 8}" y="${y + ROW / 2}" dy="0.32em" text-anchor="end">${fx(p.min, 0)}</text>`;
      r.share.forEach((v, m) => { if (v >= 0.08) s += `<rect class="cell" data-r="${i}" data-m="${m}" x="${X(m)}" y="${y + 2}" width="${Math.max(1, X(1) - X(0) - 1)}" height="${ROW - 4}" fill="var(--amb)" fill-opacity="${(0.08 + 0.92 * v).toFixed(2)}"/>`; });
    });
    for (let qtr = 0; qtr < 4; qtr++) s += `<line class="season" x1="${X(qtr * 12)}" x2="${X(qtr * 12)}" y1="${top - 2}" y2="${h}"/><text x="${X(qtr * 12 + 6)}" y="${top - 5}" text-anchor="middle">Q${qtr + 1}</text>`;
    el.innerHTML = s + "</svg>";
    const svg = el.querySelector("svg");
    svg.addEventListener("pointermove", (e) => {
      const c = e.target.closest?.("rect.cell");
      if (!c) return hideTip();
      const r = d.chart[+c.dataset.r], m = +c.dataset.m;
      showTip(`<b>${esc(names.get(r.id).name)}</b><span><i>${gameClock(m * 60)}</i>${Math.round(r.share[m] * 100)}% On Floor</span>`, e);
    });
    svg.addEventListener("pointerleave", hideTip);
  }

  // Editing: a minute set (0 = out) is locked; in Auto Fill everyone else fills the 240.
  const clamp = (v) => Math.min(48, Math.max(0, v));
  const setMin = (k, id, m) => { state.set[k].set(id, clamp(m)); soon(); };
  for (const k of ["home", "away"]) {
    const el = panel(k);
    el.addEventListener("input", (e) => {
      const id = +(e.target.dataset.mr || e.target.dataset.mi);
      const v = parseFloat(e.target.value);
      if (!id || !Number.isFinite(v)) return;
      const tr = e.target.closest("tr");
      if (e.target.dataset.mr) { tr.querySelector("[data-mi]").value = String(v); e.target.style.setProperty("--fill", `${(v / 48) * 100}%`); }
      setMin(k, id, v);
    });
    el.addEventListener("change", (e) => {
      const id = +e.target.dataset.mi;
      if (id && e.target.value.trim() === "") setMin(k, id, 0);
    });
    el.addEventListener("click", (e) => {
      const io = e.target.closest("[data-io]"), reset = e.target.closest("[data-reset]");
      if (reset) { state.set[k].clear(); soon(); return; }
      if (!io || !data) return;
      const p = data[k].players.find((x) => x.id === +io.dataset.io);
      if (p.min > 0) setMin(k, p.id, 0);
      else if (p.base > 0 && state.fill === "auto") { state.set[k].delete(p.id); soon(); }
      else setMin(k, p.id, p.base > 0 ? p.base : 12);
    });
  }
  const pickTeam = (k, t) => {
    const other = k === "home" ? "away" : "home";
    if (t === state[other]) [state[other], state.set[other], state.names[other]] = [state[k], state.set[k], state.names[k]];
    state[k] = t; state.set[k] = new Map(); state.names[k] = [];
    $("mu-home").value = state.home; $("mu-away").value = state.away;
    refresh();
  };
  $("mu-home").addEventListener("change", (e) => pickTeam("home", e.target.value));
  $("mu-away").addEventListener("change", (e) => pickTeam("away", e.target.value));
  $("mu-swap").addEventListener("click", () => {
    [state.home, state.away] = [state.away, state.home];
    [state.set.home, state.set.away] = [state.set.away, state.set.home];
    [state.names.home, state.names.away] = [state.names.away, state.names.home];
    $("mu-home").value = state.home; $("mu-away").value = state.away;
    refresh();
  });
  onTabs("mu-venue", (v) => { state.venue = v; refresh(); });
  onTabs("mu-fill", (v) => {
    // Switching to Manual keeps every player where he is now; back to Auto keeps only
    // the minutes you set.
    if (v === "manual" && data) for (const k of ["home", "away"]) for (const p of data[k].players) if (state.set[k].has(p.id) || Math.abs(p.min - p.base) > 0.05) state.set[k].set(p.id, p.min);
    state.fill = v; refresh();
  });
  $("mu-reset").addEventListener("click", () => { state.set = { home: new Map(), away: new Map() }; state.names = { home: [], away: [] }; refresh(); });
  resizers = [() => data && (drawChart(f("home", "chart"), data.home), drawChart(f("away", "chart"), data.away))];
  await refresh();
  tonight();
}

// Tonight's games, one tap each into the playground. Quietly absent if the live feed is.
async function tonight() {
  const el = document.getElementById("mu-tonight");
  if (!el || asOf) return;
  try {
    const games = (await Promise.race([api("/games"), new Promise((_, no) => setTimeout(() => no(new Error("slow")), 4000))])).games.filter((x) => x.status === 1);
    if (!games.length || !document.body.contains(el)) return;
    el.innerHTML = `Tonight: ${games.map((x) => `<a href="#/matchup?home=${x.home.team}&away=${x.away.team}">${x.away.team} @ ${x.home.team}</a>`).join(" ")}`;
    el.hidden = false;
  } catch { /* no live feed here */ }
}

// -------------------------------------------------------------------- router
const routes = [
  [/^#?\/?(?:\?(.*))?$/, playersView, "players"],
  [/^#\/player\/(\d+)(?:\/([a-z]+))?(?:\?(.*))?$/, playerView, "players"],
  [/^#\/teams(?:\?(.*))?$/, teamsView, "teams"],
  [/^#\/teams\/([A-Z]{3})(?:\/([a-z]+))?(?:\?(.*))?$/, teamView, "teams"],
  [/^#\/rapm$/, rapmView, "rapm"],
  [/^#\/method$/, methodView, "method"],
  [/^#\/games(?:\?(.*))?$/, gamesView, "games"],
  [/^#\/game\/(\d{10})(?:\/([a-z]+))?$/, gameView, "games"],
  [/^#\/film(?:\?(.*))?$/, filmView, "film"],
  [/^#\/matchup(?:\?(.*))?$/, matchupView, "matchup"],
  [/^#\/api$/, apiView, "api"],
];
// Pages that follow the night picked at the top (asOf), and carry it in their address.
const DATED = /^#?\/?(?:$|\?|player\/|teams|games|matchup)/;
const withDate = (hash, d) => {
  const [path, qs = ""] = hash.split("?");
  const q = new URLSearchParams(qs);
  if (d) q.set("date", d); else q.delete("date");
  const s = q.toString().replaceAll("%3A", ":").replaceAll("%2C", ",");
  return `${path}${s ? `?${s}` : ""}`;
};

const picker = document.getElementById("asof"), latestBtn = document.getElementById("to-latest");
const META = load("meta.json").catch(() => ({}));
let through = "", first = "";
// "" for the latest night (or a later date: nothing newer has been built), else the date.
function setAsOf(d) {
  asOf = /^\d{4}-\d{2}-\d{2}$/.test(d || "") && d < through && d >= first ? d : "";
  document.body.classList.toggle("past", !!asOf);
  picker.value = asOf || through;
  latestBtn.hidden = !asOf;
}
function goTo(hash) {
  if (hash === (location.hash || "#/")) route(); else location.hash = hash;
}
picker.addEventListener("change", () => {
  setAsOf(picker.value);
  const hash = location.hash || "#/";
  // Pages that don't follow the date go to the players as of then, a game to that night's games.
  goTo(withDate(DATED.test(hash) ? hash : /^#\/game\//.test(hash) ? "#/games" : "#/", asOf));
});
latestBtn.addEventListener("click", () => { setAsOf(""); goTo(withDate(location.hash || "#/", "")); });

async function route() {
  hideTip();
  clearInterval(poll);
  resizers = [];
  if (!overlay.hidden) closeClip();
  await META;
  let hash = location.hash || "#/";
  if (DATED.test(hash)) {
    // A date in the address sets the night (a games date after the last night built is
    // simply today's slate); without one, the night picked stays and is written in.
    const want = new URLSearchParams(hash.split("?")[1] || "").get("date");
    if (want != null) setAsOf(want);
    else if (asOf) { hash = withDate(hash, asOf); history.replaceState(null, "", hash); }
  }
  const [re, view, nav] = routes.find(([r]) => r.test(hash)) || routes[0];
  document.querySelectorAll("[data-nav]").forEach((a) => a.toggleAttribute("aria-current", a.dataset.nav === nav));
  // Switching tabs on the same player or team keeps the scroll position.
  const entity = hash.split("?")[0].split("/").slice(0, 3).join("/");
  const sameEntity = entity === lastEntity && /^#\/(player|teams|game)\/\w/.test(hash);
  lastEntity = entity;
  let keep;
  try {
    keep = await view(...(hash.match(re) || []).slice(1));
  } catch (err) {
    app.innerHTML = asOf
      ? `<p class="msg">NOTHING HERE AS OF ${day(asOf, { month: "short", day: "numeric", year: "numeric" })} · <a class="amb" href="#/">Players Then</a></p>`
      : `<p class="msg">NOT FOUND · Press / To Search</p>`;
  }
  if (keep !== "keep-scroll" && !sameEntity) scrollTo(0, 0);
}
let lastEntity = "";
META.then((m) => {
  through = m.through || "";
  // Ratings start with the first season in the database (e.g. "2003-04" → Oct 2003).
  const oldest = (m.team_seasons || []).at(-1);
  first = oldest ? `${oldest.slice(0, 4)}-10-01` : "";
  picker.max = through;
  picker.min = first;
  setAsOf(asOf);
});
addEventListener("hashchange", route);
route();
