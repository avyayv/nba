// APM terminal: a hash-routed single page over the JSON in data/.
const TEAM_NAMES = {
  ATL: "Atlanta", BOS: "Boston", BKN: "Brooklyn", CHA: "Charlotte", CHI: "Chicago", CLE: "Cleveland",
  DAL: "Dallas", DEN: "Denver", DET: "Detroit", GSW: "Golden State", HOU: "Houston", IND: "Indiana",
  LAC: "LA Clippers", LAL: "LA Lakers", MEM: "Memphis", MIA: "Miami", MIL: "Milwaukee", MIN: "Minnesota",
  NOP: "New Orleans", NYK: "New York", OKC: "Oklahoma City", ORL: "Orlando", PHI: "Philadelphia", PHX: "Phoenix",
  POR: "Portland", SAC: "Sacramento", SAS: "San Antonio", TOR: "Toronto", UTA: "Utah", WAS: "Washington",
};
const STAT_ORDER = ["minutes", "pts", "fg2a", "fg2_pct", "fg3a", "fg3_pct", "fta", "ft_pct", "pfd", "ast", "tov", "oreb", "dreb", "stl", "blk", "pf"];
const SHORT = { minutes: "MIN/G", pts: "PTS", fg2a: "2PA", fg2_pct: "2P%", fg3a: "3PA", fg3_pct: "3P%", fta: "FTA", ft_pct: "FT%", pfd: "FOULS DRAWN", ast: "AST", tov: "TOV", oreb: "OREB", dreb: "DREB", stl: "STL", blk: "BLK", pf: "FOULS" };

const app = document.getElementById("app");
const tip = document.getElementById("tip");
const cache = new Map();
const load = (path) => {
  if (!cache.has(path)) cache.set(path, fetch(`data/${path}`).then((r) => { if (!r.ok) throw new Error(`${path}: ${r.status}`); return r.json(); }));
  return cache.get(path);
};

// ---------------------------------------------------------------- formatting
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const sg = (v, d = 2) => (v == null ? "–" : (v > 0 ? "+" : v < 0 ? "−" : " ") + Math.abs(v).toFixed(d));
const tone = (v) => (v == null ? "" : v > 0.005 ? "pos" : v < -0.005 ? "neg" : "");
const fx = (v, d = 1) => (v == null ? "–" : v.toFixed(d));
const int = (v) => (v == null ? "–" : Math.round(v).toLocaleString("en-US"));
const day = (iso, opts = { month: "short", day: "numeric" }) => new Date(`${iso}T12:00:00`).toLocaleDateString("en-US", opts).toUpperCase();
const fold = (s) => s.normalize("NFD").replace(/[̀-ͯ]/g, "").toLowerCase();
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
const surname = (n) => { const w = n.split(" "); return /^(Jr\.?|Sr\.?|II|III|IV)$/.test(w.at(-1)) ? w.at(-2) : w.at(-1); };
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
  if (tr && !e.target.closest("a")) location.hash = `#/player/${tr.dataset.id}`;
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
    let s = `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(series.map((x) => x.label).join(", "))} over time">`;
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

// --------------------------------------------------------------------- views
async function playersView() {
  const [players, teams] = await Promise.all([load("players.json"), load("teams.json")]);
  const rot = players.filter((p) => p.gp >= 5 && p.min >= 15);
  const rank = new Map([...rot].sort((a, b) => b.dpm - a.dpm).map((p, i) => [p.id, i + 1]));
  const state = { scope: "rot", team: "", key: "dpm", desc: true };
  const movers = rot.filter((p) => p.d30 != null).sort((a, b) => b.d30 - a.d30);
  const bins = new Map();
  for (const p of rot) { const b = Math.max(-5, Math.min(9, Math.floor(p.dpm))); bins.set(b, (bins.get(b) || 0) + 1); }
  const maxBin = Math.max(...bins.values());
  const maxNet = Math.max(...teams.map((t) => Math.abs(t.net)));

  app.innerHTML = `<div class="grid">
    <section class="p">
      <h2>1) DPM leaders <span class="ctl">${tabs("scope", [["rot", "Rotation"], ["all", "All"]], state.scope)}
        <span class="tabs"><select id="team" aria-label="Team"><option value="">All teams</option>${Object.keys(TEAM_NAMES).map((t) => `<option value="${t}">${t}</option>`).join("")}</select></span>
        <span id="count" class="dim"></span></span></h2>
      <div class="scroll"><table class="t" id="board"><thead><tr>
        <th>#</th>${th("name", "Name", "l")}${th("team", "Tm", "l")}${th("dpm", "DPM")}${th("o", "Off")}${th("d", "Def")}
        ${th("box", "Box", "hide-sm")}${th("onoff", "On/off", "hide-sm")}${th("min", "Min", "hide-sm")}${th("d30", "30D")}<th class="l hide-sm">Trend</th>
      </tr></thead><tbody id="rows"></tbody></table></div>
    </section>
    <div class="stack">
      <section class="p"><h2>2) 30-day movers</h2><table class="t"><tbody>
        ${movers.slice(0, 6).map((p) => `<tr data-id="${p.id}"><td class="pos">▲</td><td class="l w">${esc(p.name)}</td><td class="l dim">${p.team}</td><td class="pos">${sg(p.d30)}</td></tr>`).join("")}
        ${movers.slice(-6).reverse().map((p) => `<tr data-id="${p.id}"><td class="neg">▼</td><td class="l w">${esc(p.name)}</td><td class="l dim">${p.team}</td><td class="neg">${sg(p.d30)}</td></tr>`).join("")}
      </tbody></table></section>
      <section class="p"><h2>3) DPM distribution <span class="ctl dim">${rot.length} rotation players</span></h2><table class="t"><tbody>
        ${[...Array(15)].map((_, k) => 9 - k).map((b) => `<tr><td class="dim">${b === 9 ? "≥+9" : b === -5 ? "≤−5" : sg(b, 0)}</td><td class="l bars ${b >= 0 ? "pos" : "neg"}">${"█".repeat(Math.round(((bins.get(b) || 0) / maxBin) * 22))}</td><td class="dim">${bins.get(b) || ""}</td></tr>`).join("")}
      </tbody></table></section>
      <section class="p"><h2>4) Team net rating <span class="ctl"><a class="tabs" href="#/teams"><button type="button" tabindex="-1">All 30</button></a></span></h2><table class="t"><tbody>
        ${teams.slice(0, 8).map((t) => `<tr data-team="${t.team}"><td class="l w">${t.team}</td><td class="${tone(t.net)}">${sg(t.net)}</td><td class="l bars pos">${"█".repeat(Math.round((Math.abs(t.net) / maxNet) * 12))}</td><td class="dim">${fx(t.wins, 0)}W</td></tr>`).join("")}
      </tbody></table></section>
    </div>
  </div>`;
  resizers = [];

  const tbody = document.getElementById("rows");
  const render = () => {
    const rows = players.filter((p) => (state.scope === "all" || rank.has(p.id)) && (!state.team || p.team === state.team)).sort(by(state.key, state.desc));
    document.getElementById("count").textContent = `${rows.length}`;
    tbody.innerHTML = rows.map((p) => `<tr data-id="${p.id}">
      <td class="dim">${rank.get(p.id) ?? ""}</td><td class="l w"><a href="#/player/${p.id}">${esc(p.name)}</a></td><td class="l">${p.team}</td>
      <td class="big">${sg(p.dpm)}</td><td class="${tone(p.o)}">${sg(p.o)}</td><td class="${tone(p.d)}">${sg(p.d)}</td>
      <td class="hide-sm ${tone(p.box)}">${sg(p.box)}</td><td class="hide-sm ${tone(p.onoff)}">${sg(p.onoff)}</td><td class="hide-sm">${fx(p.min)}</td>
      <td class="${tone(p.d30)}">${sg(p.d30)}</td><td class="l sp hide-sm">${spark(p.spark)}</td></tr>`).join("") || `<tr><td colspan="11" class="l dim">NO PLAYERS MATCH</td></tr>`;
  };
  render();
  sortable(document.getElementById("board"), state, render);
  goRow(tbody);
  app.querySelectorAll(".stack tbody").forEach(goRow);
  app.querySelectorAll("tr[data-team]").forEach((tr) => tr.addEventListener("click", () => { location.hash = `#/teams/${tr.dataset.team}`; }));
  onTabs("scope", (v) => { state.scope = v; render(); });
  document.getElementById("team").addEventListener("change", (e) => { state.team = e.target.value; render(); });
}

async function playerView(id) {
  const [p, players, meta] = await Promise.all([load(`players/${id}.json`), load("players.json"), load("meta.json")]);
  const pool = players.filter((x) => x.gp >= 5 && x.min >= 15).sort((a, b) => b.dpm - a.dpm);
  const rank = pool.findIndex((x) => x.id === p.id) + 1;
  const row = players.find((x) => x.id === p.id) || {};
  const s = p.series, n = p.now;
  const statMeta = Object.fromEntries(meta.stats.map((x) => [x.name, x]));
  const state = { mode: "dpm", range: "all" };
  const weights = (label, total, box, onoff, w) => {
    const on = Math.round(w * 100);
    return `<div><h3><span>${label}</span><span class="${tone(total)}">${sg(total)}</span></h3>
      <div class="row"><span class="dim">ON/OFF</span><span class="bars" style="color:var(--onoff)">${blocks(w, 24)}</span><span>${on}%</span><span class="${tone(onoff)}">${sg(onoff)}</span></div>
      <div class="row"><span class="dim">BOX</span><span class="bars" style="color:var(--box)">${blocks(1 - w, 24)}</span><span>${100 - on}%</span><span class="${tone(box)}">${sg(box)}</span></div></div>`;
  };
  const projRows = STAT_ORDER.filter((k) => p.proj[k]).map((k) => {
    const st = statMeta[k] || {}, pr = p.proj[k];
    const f = (v) => (v == null ? "–" : st.pct ? `${(v * 100).toFixed(1)}%` : v.toFixed(1));
    return `<tr><td class="l w">${SHORT[k] || k}</td><td class="big">${f(pr.now)}</td><td class="dim">${f(pr.league)}</td>
      <td class="l bars">${pr.pctile == null ? "" : blocks(pr.pctile / 100, 20)}</td><td>${pr.pctile == null ? "" : Math.round(pr.pctile)}</td></tr>`;
  }).join("");

  app.innerHTML = `<div class="grid pl">
    <div class="stack">
      <section class="p"><h2>${esc(p.name)} <span class="ctl dim">${esc(TEAM_NAMES[p.team] || p.team)}</span></h2>
        <div class="ph"><div class="mug"><img src="${headshot(p.id)}" alt="" referrerpolicy="no-referrer" onerror="this.remove()"></div>
          <div><h1>${esc(p.name)}</h1><p>${p.team} ${rank ? `· #${rank} of ${pool.length}` : "· outside rotation"} · ${n.gp} GP</p></div></div>
        <div class="quote"><span class="v ${tone(n.dpm)}">${sg(n.dpm)}</span><span class="r">DPM, next game</span></div>
        <dl class="kv">
          <div><dt>OFF</dt><dd class="${tone(n.o)}">${sg(n.o)}</dd></div><div><dt>DEF</dt><dd class="${tone(n.d)}">${sg(n.d)}</dd></div>
          <div><dt>BOX O</dt><dd class="${tone(n.box_o)}">${sg(n.box_o)}</dd></div><div><dt>BOX D</dt><dd class="${tone(n.box_d)}">${sg(n.box_d)}</dd></div>
          <div><dt>ON/OFF O</dt><dd class="${tone(n.onoff_o)}">${sg(n.onoff_o)}</dd></div><div><dt>ON/OFF D</dt><dd class="${tone(n.onoff_d)}">${sg(n.onoff_d)}</dd></div>
          <div><dt>MIN/G</dt><dd>${fx(p.proj.minutes?.now)}</dd></div><div><dt>30D</dt><dd class="${tone(row.d30)}">${sg(row.d30)}</dd></div>
          <div><dt>POSS</dt><dd>${int(n.poss)}</dd></div><div><dt>LAST</dt><dd>${row.last ? day(row.last) : "–"}</dd></div>
        </dl>
      </section>
      <section class="p"><h2>Weights <span class="ctl dim">by career possessions</span></h2><div class="wt">
        ${weights("OFFENSE", n.o, n.box_o, n.onoff_o, n.wo)}${weights("DEFENSE", n.d, n.box_d, n.onoff_d, n.wd)}</div></section>
    </div>
    <div class="stack">
      <section class="p"><h2>History <span class="ctl">${tabs("mode", [["dpm", "DPM"], ["od", "Off/Def"], ["parts", "Box/On-off"]], state.mode)} ${tabs("range", [["season", "1S"], ["two", "2S"], ["all", "Max"]], state.range)}</span></h2>
        <div class="legend" id="legend"></div><div class="chart" id="chart"></div></section>
      <section class="p"><h2>Projected box score <span class="ctl dim">per 100 poss · next game</span></h2><div class="scroll"><table class="t">
        <thead><tr><th class="l">Stat</th><th>Proj</th><th>Lg</th><th class="l">Percentile</th><th></th></tr></thead><tbody>${projRows}</tbody></table></div></section>
    </div>
  </div>
  <section class="p"><h2>Game log</h2><div class="scroll"><table class="t">
    <thead><tr><th class="l">Date</th><th class="l">Opp</th><th>Min</th><th>Pts</th><th>2P</th><th>3P</th><th>FT</th><th>Reb</th><th>Ast</th><th>Stl</th><th>Blk</th><th>TO</th><th>+/−</th><th>DPM</th></tr></thead>
    <tbody>${p.games.map((g) => `<tr><td class="l dim">${day(g.date)}</td><td class="l">${g.home ? "vs" : "@ "} ${g.opp}</td><td>${fx(g.min)}</td><td class="big">${g.pts}</td>
      <td>${g.fg2m}-${g.fg2a}</td><td>${g.fg3m}-${g.fg3a}</td><td>${g.ftm}-${g.fta}</td><td>${g.oreb + g.dreb}</td><td>${g.ast}</td><td>${g.stl}</td><td>${g.blk}</td><td>${g.tov}</td>
      <td class="${tone(g.plus_minus)}">${sg(g.plus_minus, 0)}</td><td class="${tone(g.dpm)}">${sg(g.dpm)}</td></tr>`).join("")}</tbody></table></div></section>`;

  const draw = () => {
    const seasons = [...new Set(s.season)];
    const keep = state.range === "season" ? seasons.slice(-1) : state.range === "two" ? seasons.slice(-2) : seasons;
    const idx = s.season.map((x, i) => (keep.includes(x) ? i : -1)).filter((i) => i >= 0);
    const pick = (a) => idx.map((i) => a[i]);
    const series = state.mode === "dpm" ? [{ label: "DPM", color: "#ffa028", values: pick(s.dpm), width: 2 }]
      : state.mode === "od" ? [{ label: "OFF", color: "#5ab0ff", values: pick(s.o) }, { label: "DEF", color: "#c78bff", values: pick(s.d) }]
        : [{ label: "BOX", color: "#ffd84d", values: pick(s.box) }, { label: "ON/OFF", color: "#35d06a", values: pick(s.onoff) }];
    document.getElementById("legend").innerHTML = series.map((x) => `<span><i style="background:${x.color}"></i>${x.label}</span>`).join("");
    lineChart(document.getElementById("chart"), { dates: pick(s.date), seasons: pick(s.season), teams: pick(s.team), series });
  };
  draw();
  onTabs("mode", (v) => { state.mode = v; draw(); });
  onTabs("range", (v) => { state.range = v; draw(); });
}

async function teamsView(open) {
  const teams = await load("teams.json");
  const max = Math.max(...teams.map((t) => Math.abs(t.net)));
  app.innerHTML = `<section class="p"><h2>Team net rating <span class="ctl dim">minutes-weighted player DPM vs average team · click a row</span></h2>
    <div class="scroll"><table class="t" id="teams"><thead><tr><th>#</th><th class="l">Team</th><th class="l hide-sm"></th><th>Net</th><th class="l pre hide-sm">${" ".repeat(10)}−│+</th><th>Off</th><th>Def</th><th>Wins</th><th class="l hide-sm">Top three</th></tr></thead>
    <tbody>${teams.map((t, i) => {
      const top = [...t.roster].sort((a, b) => b.impact - a.impact).slice(0, 3).map((r) => surname(r.name)).join(", ");
      return `<tr data-team="${t.team}" aria-expanded="false"><td class="dim">${i + 1}</td><td class="l w">${t.team}</td><td class="l dim hide-sm">${esc(TEAM_NAMES[t.team])}</td>
        <td class="big">${sg(t.net)}</td><td class="l pre hide-sm">${diverge(t.net, max)}</td><td class="${tone(t.o)}">${sg(t.o)}</td><td class="${tone(t.d)}">${sg(t.d)}</td>
        <td>${fx(t.wins, 0)}</td><td class="l dim hide-sm">${esc(top)}</td></tr>
        <tr class="sub" id="roster-${t.team}" hidden><td colspan="9"><table class="t"><thead><tr><th class="l">Player</th><th>Min</th><th>DPM</th><th>Team pts</th></tr></thead>
          <tbody>${t.roster.map((r) => `<tr data-id="${r.id}"><td class="l w"><a href="#/player/${r.id}">${esc(r.name)}</a></td><td>${fx(r.min)}</td><td class="${tone(r.dpm)}">${sg(r.dpm)}</td><td class="${tone(r.impact)}">${sg(r.impact)}</td></tr>`).join("")}</tbody></table></td></tr>`;
    }).join("")}</tbody></table></div></section>`;
  resizers = [];
  const toggle = (tr, force) => {
    const sub = document.getElementById(`roster-${tr.dataset.team}`);
    const show = force ?? sub.hidden;
    sub.hidden = !show;
    tr.classList.toggle("open", show);
    tr.setAttribute("aria-expanded", String(show));
  };
  app.querySelectorAll("tr[data-team]").forEach((tr) => tr.addEventListener("click", () => toggle(tr)));
  app.querySelectorAll(".sub tbody").forEach(goRow);
  if (open) {
    const tr = app.querySelector(`tr[data-team="${open}"]`);
    if (tr) { toggle(tr, true); requestAnimationFrame(() => tr.scrollIntoView({ block: "center" })); return "keep-scroll"; }
  }
}

async function rapmView() {
  const rapm = await load("rapm.json");
  const seasons = Object.keys(rapm);
  const state = { season: seasons[0], key: "rapm", desc: true, q: "" };
  app.innerHTML = `<section class="p"><h2>Season RAPM <span class="ctl">${tabs("season", seasons.map((x) => [x, x]), state.season)}
      <span class="tabs"><input id="q" type="search" placeholder="filter" aria-label="Filter players" autocomplete="off"></span><span id="count" class="dim"></span></span></h2>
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
  onTabs("season", (v) => { state.season = v; render(); });
  document.getElementById("q").addEventListener("input", (e) => { state.q = e.target.value; render(); });
}

async function methodView() {
  const meta = await load("meta.json");
  const rep = meta.report;
  const rows = Object.entries(rep.projection_rmse);
  const kept = { decay: "FADE", kalman: "KALMAN", linear: "MIX", gbdt: "BOOST" };
  app.innerHTML = `<div class="grid">
    <section class="p"><h2>HELP METHOD</h2><div class="help">
      <p><b>DPM</b> points per 100 possessions a player adds vs. average, going into his next game.</p>
      <p><b>BOX</b> projected box score → points, weights fit to 3-season RAPM.</p>
      <p><b>ON/OFF</b> RAPM from play-by-play, every game fading on a 1-year half-life.</p>
      <p><b>BLEND</b> on/off weight = P/(P+10000) offense, P/(P+6000) defense, P = career possessions.</p>
      <p><b>PROJ</b> each stat: fading average + Kalman filter; keep whichever wins on a held-out season.</p>
      <p><b>DATA</b> NBA live play-by-play and box scores, 2019-20 on. Rebuilt nightly 00:00 PT.</p>
      <p class="dim">Rebuild of DARKO's public write-up. No rookie priors, aging curves or rest/travel adjustments.</p>
    </div></section>
    <section class="p"><h2>Box DPM fit</h2><table class="t"><tbody>
      <tr><td class="l">Offense R²</td><td class="big">${fx(rep.box_dpm["box_o weighted R^2"], 2)}</td></tr>
      <tr><td class="l">Defense R²</td><td class="big">${fx(rep.box_dpm["box_d weighted R^2"], 2)}</td></tr>
      <tr><td class="l">Player-seasons</td><td>${int(rep.box_dpm["player-seasons"])}</td></tr>
      <tr><td class="l">On/off ridge α</td><td>${int(rep.onoff_alpha)}</td></tr>
    </tbody></table></section>
  </div>
  <section class="p"><h2>Next-game error (RMSE) <span class="ctl dim">lower is better</span></h2><div class="scroll"><table class="t">
    <thead><tr><th class="l">Stat</th><th>Career avg</th><th>Fade</th><th>Kalman</th><th>Final</th><th>Gain</th><th class="l">Kept</th></tr></thead>
    <tbody>${rows.map(([k, r]) => { const best = r[r.chosen], gain = (1 - best / r["career average"]) * 100; return `<tr><td class="l w">${SHORT[k] || k}</td><td class="dim">${r["career average"].toFixed(4)}</td><td>${r.decay.toFixed(4)}</td><td>${r.kalman.toFixed(4)}</td><td class="big">${best.toFixed(4)}</td><td class="${tone(gain)}">${sg(gain, 1)}%</td><td class="l">${kept[r.chosen] || r.chosen}</td></tr>`; }).join("")}</tbody>
  </table></div></section>`;
  resizers = [];
}

// ----------------------------------------------------------- command line
const cmd = document.getElementById("cmd"), sug = document.getElementById("sug");
const COMMANDS = [["LEADERS", "#/"], ["TEAMS", "#/teams"], ["RAPM", "#/rapm"], ["METHOD", "#/method"], ["HELP", "#/method"]];
let index = null, picks = [], sel = 0;
async function buildIndex() {
  if (index) return index;
  const players = await load("players.json");
  index = [
    ...COMMANDS.map(([c, href]) => ({ k: "CMD", n: c, href, key: fold(c) })),
    ...Object.entries(TEAM_NAMES).map(([t, name]) => ({ k: "TEAM", n: `${t}  ${name}`, href: `#/teams/${t}`, key: fold(`${t} ${name}`) })),
    ...[...players].sort((a, b) => b.dpm - a.dpm).map((p) => ({ k: p.team, n: p.name, r: sg(p.dpm), href: `#/player/${p.id}`, key: fold(p.name) })),
  ];
  return index;
}
function paint() {
  sug.hidden = !picks.length;
  sug.innerHTML = picks.map((x, i) => `<li role="option" data-i="${i}" aria-selected="${i === sel}"><span class="k">${x.k}</span><span class="n">${esc(x.n)}</span><span>${x.r || ""}</span></li>`).join("");
}
cmd.addEventListener("input", async () => {
  const q = fold(cmd.value.trim());
  const idx = await buildIndex();
  picks = q ? idx.filter((x) => x.key.startsWith(q) || x.key.includes(` ${q}`) || (q.length > 2 && x.key.includes(q))).slice(0, 9) : [];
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
  if (e.target.closest("input, select, textarea") || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key === "/") { e.preventDefault(); cmd.focus(); }
  const nav = { 1: "#/", 2: "#/teams", 3: "#/rapm", 4: "#/method" }[e.key];
  if (nav) location.hash = nav;
});

// -------------------------------------------------------------------- router
const routes = [
  [/^#?\/?$/, playersView, "players"],
  [/^#\/player\/(\d+)$/, playerView, "players"],
  [/^#\/teams(?:\/([A-Z]{3}))?$/, teamsView, "teams"],
  [/^#\/rapm$/, rapmView, "rapm"],
  [/^#\/method$/, methodView, "method"],
];
async function route() {
  hideTip();
  const hash = location.hash || "#/";
  const [re, view, nav] = routes.find(([r]) => r.test(hash)) || routes[0];
  document.querySelectorAll(".keys a").forEach((a) => a.toggleAttribute("aria-current", a.dataset.nav === nav));
  let keep;
  try {
    keep = await view(...(hash.match(re) || []).slice(1));
  } catch (err) {
    app.innerHTML = `<p class="msg">NOT FOUND (${esc(err.message)}). Players inactive for a year have no page. Press / to search.</p>`;
  }
  if (keep !== "keep-scroll") scrollTo(0, 0);
}
load("meta.json").then((m) => {
  document.getElementById("thru").textContent = `Thru ${day(m.through)}`;
  document.getElementById("status").innerHTML = `<span>${int(m.games)} games</span><span>${int(m.players)} players</span><span>thru ${m.through}</span><span>built ${m.built.slice(0, 16).replace("T", " ")} UTC</span><span>src NBA live CDN</span><span>next 00:00 PT</span>`;
}).catch(() => {});
addEventListener("hashchange", route);
route();
