// Country facts chat. All user and model text goes in through textContent only;
// markup comes from the <template>s in index.html.
{
  const STORE = "country-chat-v1";
  const MAX_TURNS = 60;
  const thread = document.getElementById("thread");
  const form = document.getElementById("composer");
  const input = document.getElementById("q");
  const send = document.getElementById("send");
  const count = document.getElementById("count");
  const toBottom = document.getElementById("to-bottom");
  const tpl = (id) => document.getElementById(id).content.firstElementChild.cloneNode(true);
  const reduceMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const STATUS = {
    ok: "Answered",
    partial: "Partly answered",
    clarify: "Need more info",
    not_found: "Not found",
    error: "Something went wrong",
  };
  const LABELS = {
    population: "Population", capital: "Capital", currencies: "Currency", languages: "Languages",
    region: "Region", subregion: "Subregion", area: "Area", borders: "Land borders",
    timezones: "Time zones", flag: "Flag", calling_code: "Calling code",
  };
  // Follow-up chips name the country in full, so each one also works as a fresh question.
  const FOLLOW = [
    ["capital", (c) => `Capital of ${c}`],
    ["population", (c) => `Population of ${c}`],
    ["currencies", (c) => `Currency of ${c}`],
    ["languages", (c) => `Languages spoken in ${c}`],
    ["borders", (c) => `Which countries border ${c}?`],
    ["area", (c) => `Area of ${c}`],
    ["timezones", (c) => `Time zones of ${c}`],
  ];
  const EXAMPLES = [
    ["Basics", ["Population of Germany", "What currency does Japan use?", "Capital and population of Brazil"]],
    ["Compare", ["Which is bigger, Brazil or Argentina?", "Languages in Switzerland and Belgium"]],
    ["Edge cases", ["Population of Germany in 1950", "Capital of Congo", "Population of Atlantis"]],
  ];
  const RETRY_EXAMPLES = ["Capital of Canada", "Currency of India", "Which countries border France?"];

  let state = load();
  let pending = false;
  let gen = 0;  // chat generation: New chat increments it

  // ---------- storage ----------
  function load() {
    try {
      const s = JSON.parse(sessionStorage.getItem(STORE) || "null");
      if (s && Array.isArray(s.turns)) return s;
    } catch (_) { /* unreadable storage: start fresh */ }
    return { turns: [], context: null, lastQuestion: "" };
  }
  function save() {
    state.turns = state.turns.slice(-MAX_TURNS);
    try { sessionStorage.setItem(STORE, JSON.stringify(state)); } catch (_) { /* full or disabled */ }
  }

  // ---------- formatting ----------
  const clock = (ts) => new Date(ts).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  function fmt(field, value) {
    if (Array.isArray(value)) return value.join(", ");
    if (typeof value === "number") {
      const n = value.toLocaleString();
      return field === "area" ? `${n} km²` : n;
    }
    return String(value);
  }

  // ---------- rendering ----------
  function atBottom() {
    return thread.scrollHeight - thread.scrollTop - thread.clientHeight < 120;
  }
  function scrollDown(force) {
    if (force || atBottom()) thread.scrollTop = thread.scrollHeight;
  }
  function stamp(el, ts) {
    const t = el.querySelector("time");
    t.dateTime = new Date(ts).toISOString();
    t.textContent = clock(ts);
  }

  function chipButton(text, onClick) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "chip";
    b.textContent = text;
    b.addEventListener("click", onClick || (() => ask(text)));
    return b;
  }
  function chipRow(items) {
    const row = document.createElement("div");
    row.className = "chips";
    items.forEach((q) => row.append(chipButton(q)));
    return row;
  }

  function renderUser(turn) {
    const el = tpl("tpl-user");
    el.querySelector(".text").textContent = turn.text;
    stamp(el, turn.ts);
    thread.append(el);
  }

  function renderGreeting(turn, opened) {
    const el = renderBotShell(turn);
    setText(el, turn.text, true);
    const box = document.createElement("details");
    box.className = "examples";
    box.open = opened;
    const sum = document.createElement("summary");
    sum.textContent = "Example questions";
    const groups = document.createElement("div");
    groups.className = "groups";
    EXAMPLES.forEach(([title, qs]) => {
      const g = document.createElement("div");
      g.className = "chip-group";
      const h = document.createElement("h2");
      h.textContent = title;
      g.append(h, chipRow(qs));
      groups.append(g);
    });
    box.append(sum, groups);
    el.querySelector(".slot").append(box);
    return el;
  }

  function renderBotShell(turn) {
    const el = tpl("tpl-bot");
    stamp(el, turn.ts);
    const pill = el.querySelector(".pill");
    if (turn.status) {
      pill.hidden = false;
      pill.className = `pill ${turn.status}`;
      pill.textContent = STATUS[turn.status] || turn.status;
    }
    thread.append(el);
    return el;
  }

  function setText(el, text, instant) {
    el.querySelector(".full").textContent = text;
    const shown = el.querySelector(".shown");
    if (instant || reduceMotion()) { shown.textContent = text; return Promise.resolve(); }
    // Typewriter, capped at about one second whatever the length.
    const ms = Math.min(1000, text.length * 18);
    const start = performance.now();
    return new Promise((done) => {
      const step = (now) => {
        const n = Math.ceil(text.length * Math.min(1, (now - start) / ms));
        shown.textContent = text.slice(0, n);
        scrollDown(false);
        if (n < text.length) requestAnimationFrame(step); else done();
      };
      requestAnimationFrame(step);
    });
  }

  function factCard(country, values) {
    const card = document.createElement("section");
    card.className = "facts";
    card.setAttribute("aria-label", `Facts for ${country}`);
    const h = document.createElement("h2");
    const name = document.createElement("span");
    name.textContent = country;
    h.append(name);
    if (typeof values.flag === "string" && !values.flag.startsWith("http")) {
      const f = document.createElement("span");
      f.className = "flag";
      f.setAttribute("aria-hidden", "true");
      f.textContent = values.flag;
      h.append(f);
    }
    const dl = document.createElement("dl");
    Object.entries(values).forEach(([k, v]) => {
      if (k === "flag") return;
      const dt = document.createElement("dt");
      dt.textContent = LABELS[k] || k;
      const dd = document.createElement("dd");
      dd.textContent = fmt(k, v);
      dl.append(dt, dd);
    });
    card.append(h);
    if (dl.childElementCount) card.append(dl);
    return card;
  }

  function followUps(turn) {
    const countries = turn.countries || [];
    if (turn.status === "error") return null;
    if (!countries.length) return RETRY_EXAMPLES;
    const asked = new Set(turn.fields || []);
    const first = countries[0];
    const out = [];
    if (countries.length > 1) out.push(`Compare the area of ${countries[0]} and ${countries[1]}`);
    for (const [field, make] of FOLLOW) {
      if (out.length >= 3) break;
      if (!asked.has(field)) out.push(make(first));
    }
    return out;
  }

  function renderExtras(el, turn) {
    const slot = el.querySelector(".slot");
    const data = turn.data || {};
    if (Object.keys(data).length) {
      Object.entries(data).forEach(([c, v]) => slot.append(factCard(c, v)));
      const src = document.createElement("p");
      src.className = "source";
      src.textContent = "From country data, a snapshot from around 2020–2021.";
      slot.append(src);
    }
    const actions = document.createElement("div");
    actions.className = "actions";
    if (turn.retry) {
      const again = document.createElement("button");
      again.type = "button";
      again.className = "btn small";
      again.textContent = "Try again";
      again.addEventListener("click", () => ask(turn.retry));
      actions.append(again);
    }
    if (turn.text && turn.status && turn.status !== "error") {
      const copy = document.createElement("button");
      copy.type = "button";
      copy.className = "btn small";
      copy.textContent = "Copy answer";
      copy.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(turn.text);
          copy.textContent = "Copied";
        } catch (_) {
          copy.textContent = "Copy failed";
        }
        setTimeout(() => { copy.textContent = "Copy answer"; }, 1500);
      });
      actions.append(copy);
    }
    if (turn.rid) {
      const det = document.createElement("details");
      const sum = document.createElement("summary");
      sum.textContent = "Details";
      const code = document.createElement("code");
      code.textContent = `Request id ${turn.rid}`;
      det.append(sum, code);
      actions.append(det);
    }
    if (actions.childElementCount) slot.append(actions);
    const next = followUps(turn);
    if (next && next.length) slot.append(chipRow(next));
  }

  async function renderBot(turn, instant) {
    const el = renderBotShell(turn);
    await setText(el, turn.text, instant);
    renderExtras(el, turn);
    scrollDown(!instant);
  }

  function renderAll() {
    thread.replaceChildren();
    const greeting = { ts: state.turns.length ? state.turns[0].ts : Date.now(), text: GREETING };
    renderGreeting(greeting, state.turns.length === 0);
    state.turns.forEach((t) => (t.role === "user" ? renderUser(t) : renderBot(t, true)));
    // A new chat starts at the top, so a phone shows the greeting and examples first.
    thread.scrollTop = state.turns.length ? thread.scrollHeight : 0;
  }
  const GREETING =
    "Hi. Ask me about any country: population, capital, currency, languages, borders and more. " +
    "I answer only from country data, and I tell you when it has no answer.";

  // ---------- asking ----------
  async function request(question) {
    let res;
    try {
      res = await fetch("/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, context: state.context || undefined }),
      });
    } catch (_) {
      return { status: "error", text: "I can't reach the server. Check your connection, then try again.", retry: question };
    }
    let body = null;
    try { body = await res.json(); } catch (_) { /* non-JSON error page */ }
    if (res.status === 429) {
      const wait = parseInt(res.headers.get("Retry-After") || "60", 10);
      return { status: "error", text: `You asked a lot of questions in a short time. Wait ${wait} seconds, then try again.`, retry: question };
    }
    if (res.status === 422) {
      const d = body && body.detail;
      const msg = Array.isArray(d) ? d.map((e) => e.msg).join("; ") : d;
      return { status: "error", text: `I couldn't use that question: ${msg || "it is not valid"}. Change it and send it again.` };
    }
    if (!res.ok || !body) {
      return { status: "error", text: `The server had a problem (HTTP ${res.status}). Try again in a moment.`, retry: question };
    }
    return {
      status: body.status, text: body.answer, data: body.data || {}, countries: body.countries || [],
      fields: body.fields || [], rid: body.request_id,
      retry: body.status === "error" ? question : undefined,
    };
  }

  async function ask(text) {
    const question = text.trim();
    if (!question || pending) return;
    const my = gen;  // New chat changes gen: an answer for the old chat must not land in the new one
    pending = true;
    send.disabled = true;
    let typing = null;
    try {
      const examples = thread.querySelector(".examples");
      if (examples) examples.open = false;  // give the thread room after the first question

      const userTurn = { role: "user", text: question, ts: Date.now() };
      state.turns.push(userTurn);
      state.lastQuestion = question;
      save();
      renderUser(userTurn);
      typing = tpl("tpl-typing");
      thread.append(typing);
      scrollDown(true);

      const result = await request(question);
      if (my !== gen) return;  // the user started a new chat while this one was loading
      typing.remove();
      const botTurn = { role: "bot", ts: Date.now(), ...result };
      // Context for follow-ups: names and field ids from the last ANSWERED turn only.
      if ((result.status === "ok" || result.status === "partial") && result.countries && result.countries.length) {
        state.context = { countries: result.countries.slice(0, 5), fields: result.fields || [] };
      }
      state.turns.push(botTurn);
      save();
      await renderBot(botTurn, false);
    } finally {
      if (typing) typing.remove();
      if (my === gen) {  // after New chat, the new chat owns these
        pending = false;
        send.disabled = false;
        input.focus();
      }
    }
  }

  // ---------- events ----------
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    const q = input.value;
    if (!q.trim() || pending) return;
    input.value = "";
    updateCount();
    ask(q);
  });
  input.addEventListener("keydown", (e) => {
    if (e.key === "ArrowUp" && !input.value && state.lastQuestion) {
      e.preventDefault();
      input.value = state.lastQuestion;
      updateCount();
    }
  });
  function updateCount() {
    const left = 300 - input.value.length;
    count.textContent = left <= 60 ? `${left} characters left` : "";
  }
  input.addEventListener("input", updateCount);
  thread.addEventListener("scroll", () => { toBottom.hidden = atBottom(); });
  toBottom.addEventListener("click", () => { thread.scrollTop = thread.scrollHeight; input.focus(); });
  document.getElementById("new-chat").addEventListener("click", () => {
    gen += 1;  // drop any answer still loading for the old chat
    pending = false;
    send.disabled = false;
    state = { turns: [], context: null, lastQuestion: "" };
    save();
    renderAll();
    input.value = "";
    updateCount();
    input.focus();
  });

  renderAll();
  // Keyboard and mouse users start in the composer; on touch screens this would pop the keyboard.
  if (window.matchMedia("(pointer: fine)").matches) input.focus();
}
