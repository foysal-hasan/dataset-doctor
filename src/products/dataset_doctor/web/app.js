import { $, action, api as call, busy, el, say, showUser } from "/static/common.js";

const api = (path, ...rest) => call("/dataset-doctor" + path, ...rest);
const POLL_MS = 1500, PAGE = 50, FINDINGS = 25;
const KINDS = {
  missing: ["Missing text or label", "These rows cannot be used."],
  label_spelling: ["Label spelling variants", "The most common spelling is used for all."],
  leakage: ["Same text in two splits", "A model that has seen a test example looks better than it is. The test copy stays."],
  duplicate: ["Exact duplicates", "Case and punctuation are ignored. The first copy stays."],
  conflict: ["Same text, different labels", "Decide which label is right, correct your file and check it again."],
  near_duplicate: ["Near duplicates", "Not fixed unless you accept it: “order 12” and “order 13” can both be real."],
  label_error: ["Likely label errors", "A model that never saw the row prefers another label. Read the text before you accept: a change to a test label changes your benchmark. A second opinion sends the text and your list of labels to Anthropic, without the current label."],
  imbalance: ["Class imbalance", ""],
  split_drift: ["Splits have different labels", ""],
};
const count = (n) => n.toLocaleString();
const percent = (part) => `${Math.round(part * 100)}%`;
let data = null, kind = null, timer = 0, picks = 0;

// Datasets
const row = (...cells) => el("tr", {}, ...cells.map((c) => (c instanceof HTMLTableCellElement ? c : el("td", {}, c))));
let oldest = null;
async function loadDatasets(older = false) {
  const list = await api(`/datasets?limit=${PAGE}` + (older && oldest ? `&before=${oldest}` : ""));
  oldest = list.at(-1)?.id ?? oldest;
  $("older").hidden = list.length < PAGE;
  if (!older) $("dataset-list").replaceChildren();
  const status = { checking: "Checking", ready: "Checked", failed: "Not checked" };
  $("dataset-list").append(...list.map((d) => row(el("a", { href: `#dataset/${d.id}`, textContent: d.name }), d.rows ? count(d.rows) : "", status[d.status], `${new Date(d.created_at).toLocaleString()} by ${d.created_by}`)));
  if (!older && !list.length) $("dataset-list").append(row(el("td", { colSpan: 4, textContent: "No datasets yet." })));
}
$("older").onclick = (e) => busy(e.target, "Loading…", () => loadDatasets(true));
$("upload").onsubmit = (e) => { e.preventDefault(); const form = new FormData(e.target); busy(e.submitter, "Uploading…", async () => { const { id } = await api("/datasets", "POST", form); e.target.reset(); location.hash = `#dataset/${id}`; }); };
$("sample").onclick = (e) => busy(e.target, "Adding…", async () => { location.hash = `#dataset/${(await api("/datasets/sample", "POST")).id}`; });

// One dataset
async function openDataset(id) { $("dataset-view").replaceChildren(); const fresh = await api(`/datasets/${id}`); if (location.hash === `#dataset/${id}`) await show(fresh); }
// The check runs in the background, so look again until it is done.
function follow() {
  clearTimeout(timer);
  if (data?.status !== "checking") return;
  const { id } = data;
  timer = setTimeout(async () => {
    try { const fresh = await api(`/datasets/${id}`); if (data?.id !== id) return; if (fresh.status !== "checking") { await show(fresh); return say(""); } } catch (e) { if (data?.id === id) say(e.message, true); }
    follow();
  }, POLL_MS);
}
async function show(fresh) {
  data = fresh; kind = null;
  const d = data, remove = action("Delete dataset", (e) => { if (confirm(`Delete “${d.name}” and its findings? Your own file is not touched.`)) busy(e.target, "Deleting…", async () => { await api(`/datasets/${d.id}`, "DELETE"); location.hash = "#datasets"; }); });
  const parts = [el("h1", { textContent: d.name }), el("small", { textContent: `Added ${new Date(d.created_at).toLocaleString()} by ${d.created_by}` })];
  if (d.status === "checking") parts.push(el("p", { className: "note", textContent: "Checking. This takes a few seconds, or a few minutes for a large file. You can leave this page." }));
  if (d.status === "failed") parts.push(el("p", { className: "note", textContent: `This dataset was not checked. ${d.error}` }));
  if (d.status === "ready") parts.push(...facts(d), d.kinds.length ? el("p", { className: "soft", textContent: "Row numbers start at 0 and do not count the header. Ticked fixes are used in the download." }) : el("p", { textContent: "These checks found no problems." }), result(d), el("div", { className: "columns" }, el("ul", { id: "kinds", className: "kinds", ariaLabel: "Kinds of problems" }), el("section", { id: "findings", ariaLabel: "Findings" })));
  $("dataset-view").replaceChildren(...parts, el("div", { className: "row" }, remove));
  follow();
  if (d.status === "ready") { await loadPreview(); if (d.kinds.length) await pick(d.kinds[0].kind); }
}
function facts(d) {
  const r = d.report, c = r.label_check, sums = (counts) => Object.entries(counts).sort((a, b) => b[1] - a[1]).slice(0, 12).map(([name, n]) => `${name || "(none)"} ${count(n)}`).join(", ") + (Object.keys(counts).length > 12 ? " and more" : "");
  const notes = [`${count(d.rows)} rows. Labels: ${sums(r.labels)}.`];
  if (Object.keys(r.splits).length) notes.push(`Splits: ${sums(r.splits)}.`);
  if (c.accuracy !== null) notes.push(`A model trained on the other rows agrees with ${percent(c.accuracy)} of the labels. Always guessing the largest label would give ${percent(c.baseline)}.`);
  const missing = [];
  if (c.skipped) missing.push(`Labels were not checked, because ${c.skipped}.`);
  else if (c.skipped_labels.length) missing.push(`Too few rows to check these labels: ${c.skipped_labels.slice(0, 12).join(", ")}${c.skipped_labels.length > 12 ? " and more" : ""}.`);
  if (r.near_duplicates_skipped) missing.push(`Near duplicates were not searched, because ${r.near_duplicates_skipped}.`);
  if (r.near_duplicates_left_out) missing.push(`${count(r.near_duplicates_left_out)} less similar pairs are not listed.`);
  return [...notes.map((textContent) => el("p", { textContent })), ...missing.map((textContent) => el("p", { className: "note", textContent }))];
}
function result(d) {
  const url = `/api/v1/dataset-doctor/datasets/${d.id}`;
  return el("div", { className: "result" }, el("p", { id: "preview", role: "status" }), el("a", { className: "main", href: `${url}/cleaned`, textContent: "Download cleaned data" }), el("a", { href: `${url}/changes.csv`, textContent: "Download list of changes" }),
    d.form === "csv" && el("small", { textContent: "Cells stay exactly as they are. A text that starts with =, +, - or @ can run as a formula if you open the file in a spreadsheet." }));
}
async function loadPreview() {
  const { id } = data, p = await api(`/datasets/${id}/preview`);
  if (data?.id === id) $("preview").textContent = `With the ticked fixes, ${count(p.before)} rows become ${count(p.after)}, and ${count(p.relabelled)} labels change.`;
}
function renderKinds() {
  $("kinds").replaceChildren(...data.kinds.map((k) => {
    const b = action("", () => busy(b, "Loading…", () => pick(k.kind)));
    b.append(KINDS[k.kind][0], el("span", { textContent: k.fixable ? `${k.accepted} of ${k.findings}` : k.findings }));
    b.setAttribute("aria-current", k.kind === kind); b.title = k.fixable ? `${k.accepted} of ${k.findings} accepted` : `${k.findings} found`;
    return el("li", {}, b);
  }));
}
async function refreshCounts() {
  const { id } = data, fresh = await api(`/datasets/${id}`);
  if (data?.id !== id) return;
  data.kinds = fresh.kinds; renderKinds(); await loadPreview();
}
async function pick(name) {
  const { id } = data, turn = ++picks, load = (after) => api(`/datasets/${id}/findings?kind=${name}&limit=${FINDINGS}` + (after ? `&after=${after}` : ""));
  const first = await load();
  if (data?.id !== id || turn !== picks) return;
  kind = name; renderKinds();
  let last = first.at(-1)?.id;
  const list = el("div", {}, ...first.map(finding)), more = action("Show more", (e) => busy(e.target, "Loading…", async () => { const next = await load(last); last = next.at(-1)?.id ?? last; more.hidden = next.length < FINDINGS; list.append(...next.map(finding)); }));
  more.hidden = first.length < FINDINGS;
  const all = (accepted, label) => action(label, (e) => busy(e.target, "Saving…", async () => { await api(`/datasets/${id}/kinds/${name}`, "PUT", { accepted }); await refreshCounts(); await pick(name); }));
  const fixable = data.kinds.find((k) => k.kind === name).fixable > 0;
  $("findings").replaceChildren(el("h2", { textContent: KINDS[name][0] }), el("p", { textContent: KINDS[name][1] }), el("div", { className: "row", hidden: !fixable }, all(true, "Accept all"), all(false, "Reject all")), list, el("div", { className: "row" }, more));
}
function finding(f) {
  const rows = f.excerpts.map((x) => el("div", { className: "excerpt" }, el("small", { textContent: [`Row ${x.row}`, x.label || "no label", x.split].filter(Boolean).join(", ") }), el("p", { textContent: x.text || "(empty)" })));
  const hidden = f.rows.length - f.excerpts.length, labels = [...new Set(Object.values(f.relabel))];
  const box = el("article", { className: "finding" }, el("p", { textContent: f.message }), ...rows, hidden > 0 && el("small", { textContent: `and ${count(hidden)} more rows` }));
  const fix = el("div", { className: "fix" });
  if (f.drop.length || labels.length) {
    const tick = el("input", { type: "checkbox", checked: f.accepted }), who = el("small", { textContent: f.decided_by ? `Decided by ${f.decided_by}` : "" });
    const what = f.drop.length ? `Delete row ${f.drop.slice(0, 8).join(", ")}${f.drop.length > 8 ? ` and ${f.drop.length - 8} more` : ""}` : `Change the label to ${labels.join(", ")}`;
    tick.onchange = () => busy(tick, "Saving…", async () => {
      try { f = await api(`/datasets/${data.id}/findings/${f.id}`, "PUT", { accepted: tick.checked, revision: f.revision }); } catch (e) { tick.checked = !tick.checked; throw e; }
      who.textContent = `Decided by ${f.decided_by}`; await refreshCounts();
    });
    fix.append(el("label", {}, tick, what), who);
  }
  box.append(fix);
  if (f.kind === "label_error") box.append(opinion(f));
  return box;
}
function opinion(f) {
  const working = f.opinion_status === "working", o = f.opinion, { id } = data;
  const update = (fresh) => { const next = opinion(fresh); box.replaceWith(next); };
  const ask = action(working ? "The AI is reading…" : o ? "Ask the AI again" : "Ask the AI for a second opinion", (e) => busy(e.target, "Asking…", async () => update(await api(`/datasets/${id}/findings/${f.id}/opinion`, "POST"))));
  ask.disabled = working;
  const text = f.opinion_error ? `No AI opinion: ${f.opinion_error}` : !o ? "" : o.problem ? `The AI's answer was rejected: ${o.problem}.` : o.label === "unclear" ? `The AI finds it unclear: ${o.reason}` : `The AI ${o.verdict}, ${o.label}: “${o.quote}”`;
  const box = el("div", { className: "fix" }, ask, el("small", { className: f.opinion_error || o?.problem ? "bad" : "", textContent: text }));
  if (working) setTimeout(async () => { if (!box.isConnected) return; try { update(await api(`/datasets/${id}/findings/${f.id}`)); } catch (e) { say(e.message, true); update({ ...f }); } }, POLL_MS);
  return box;
}

const VIEWS = { datasets: () => loadDatasets(), dataset: openDataset };
async function route() {
  const [name, id] = location.hash.slice(1).split("/"), view = VIEWS[name] && (name !== "dataset" || id) ? name : "datasets";
  clearTimeout(timer); data = null;
  for (const v of Object.keys(VIEWS)) $(`${v}-view`).hidden = v !== view;
  document.querySelector("nav a").setAttribute("aria-current", view === "datasets" ? "page" : "true");
  say("Loading…");
  try { await VIEWS[view](id); say(""); } catch (e) { say(e.message, true); }
}
addEventListener("hashchange", route);
showUser().then(route, (e) => say(e.message, true));
