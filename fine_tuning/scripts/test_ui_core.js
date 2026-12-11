// Checks the page's non-React code (the API caller, history builder, message mapping). Run: node scripts/test_ui_core.js
const fs = require("fs"), path = require("path"), vm = require("vm");
const html = fs.readFileSync(path.join(__dirname, "..", "api_server", "static", "index.html"), "utf8");
const core = html.match(/<script id="core">([\s\S]*?)<\/script>/)[1];
const ctx = {}; vm.createContext(ctx); vm.runInContext(core, ctx);
let bad = 0; const ok = (n, c) => { console.log((c ? "[ ok ] " : "[FAIL] ") + n); if (!c) bad++; };
const resp = (status, body) => async () => ({ ok: status < 400, status, json: async () => body });
(async () => {
  let seen; const rec = (s, b) => async (u, o) => { seen = { u, o }; return resp(s, b)(); };
  let r = await ctx.call("POST", "/auth/login", { email: "a@b.co", password: "x" }, rec(200, { user: { id: 1 } }));
  ok("call posts JSON with the cookie", seen.u === "/auth/login" && seen.o.credentials === "same-origin" && JSON.parse(seen.o.body).email === "a@b.co" && r.user.id === 1);
  r = await ctx.call("GET", "/sessions", undefined, rec(200, { sessions: [] }));
  ok("GET sends no body", seen.o.body === undefined);
  try { await ctx.call("POST", "/auth/login", {}, resp(401, { detail: "Wrong e-mail or password." })); ok("401 throws", false); }
  catch (e) { ok("error carries the server message and status", e.message === "Wrong e-mail or password." && e.status === 401); }
  try { await ctx.call("POST", "/x", {}, resp(400, { detail: [{ loc: ["body"] }] })); } catch (e) { ok("validation list becomes a plain sentence", /check the form/.test(e.message)); }
  try { await ctx.call("GET", "/x", undefined, async () => { throw new Error("Failed to fetch"); }); } catch (e) { ok("network failure is friendly", /not reachable/.test(e.message)); }
  const ui = ctx.toUiMessages([{ id: 1, role: "user", content: "q1" }, { id: 2, role: "assistant", content: "a1", route: "small_talk", latency_s: 0 }, { id: 3, role: "user", content: "q2" }, { id: 4, role: "assistant", content: "a2", route: null, latency_s: 1.2 }]);
  ok("rows -> messages (ids, question linked to its answer)", ui.length === 4 && ui[1].role === "bot" && ui[1].question === "q1" && ui[3].question === "q2" && ui[3].id === "m4");
  const hist = ctx.buildHistory(ui);
  ok("history skips small talk", hist.length === 2 && hist[0].content === "q2");
  ok("initials", ctx.initials("Henry Smith") === "HS" && ctx.initials("henry") === "H" && ctx.initials("") === "?");
  console.log(bad ? bad + " FAILED" : "\nALL OK"); process.exit(bad ? 1 : 0);
})();
