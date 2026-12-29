// With the server behind it this page is a chat. Without one (GitHub Pages) it plays recorded evaluation runs.
// Everything the model or a customer wrote is put in with textContent, never as HTML.
const $ = (id) => document.getElementById(id);
const el = (tag, className, text) => {
  const e = document.createElement(tag);
  if (className) e.className = className;
  if (text !== undefined) e.textContent = text;
  return e;
};
const add = (e) => { $("talk").append(e); e.scrollIntoView({ block: "nearest" }); return e; };

function stepText(s) {
  if (s.step === "tool") {
    const args = Object.values(s.args).join(", ");
    return `${s.name}(${args}) → ${s.found}`;
  }
  if (s.step === "looked up for the model") return ["The model answered without looking anything up. Dropped: ", s.dropped];
  if (s.step === "stopped a false promise") return ["The model promised a return it had not made. Dropped: ", s.dropped];
  if (s.step === "gave up") return "Too many attempts, handed over to a person.";
  return null; // plain model calls are not interesting to read
}

function showSteps(steps) {
  const box = el("li", "steps");
  for (const s of steps) {
    const text = stepText(s);
    if (!text) continue;
    const line = el("div", s.step === "tool" ? "" : "guard");
    if (Array.isArray(text)) line.append(text[0], el("q", "", text[1])); else line.textContent = text;
    box.append(line);
  }
  if (box.children.length) add(box);
}

const question = (c) => `Return ${c.item} from order ${c.order_id}?`;

// --- recorded conversations

async function replay() {
  const data = await (await fetch("replay.json")).json();
  const passed = data.conversations.filter((c) => c.passed).length;
  $("mode").textContent = `Recorded ${data.recorded} with ${data.model} in CI: ${passed} of ${data.conversations.length} conversations passed. ` +
    "Nothing here is edited, failures included.";
  $("list").hidden = false;
  const show = (c, button) => {
    document.querySelectorAll("nav button").forEach((b) => b.setAttribute("aria-current", b === button));
    $("talk").replaceChildren();
    for (const t of c.turns) {
      add(el("li", "you", t.ask));
      // The customer was asked just before the return tool did its work.
      const at = t.confirm ? t.steps.findLastIndex((s) => s.name === "request_return") : t.steps.length;
      showSteps(t.steps.slice(0, at));
      if (t.confirm) {
        const box = el("li", "ask");
        box.append(el("p", "", question(t.confirm)), el("strong", "", t.confirm.approved ? "Customer: yes" : "Customer: no"));
        add(box);
      }
      showSteps(t.steps.slice(at));
      add(el("li", "agent", t.answer));
    }
    if (!c.passed) add(el("li", "note", `This one failed: ${c.failures.join("; ")}`));
    scrollTo(0, 0);
  };
  for (const c of data.conversations) {
    const b = el("button", c.passed ? "" : "failed", c.turns[0].ask);
    b.append(el("small", "", `${c.kind}${c.passed ? "" : ", failed"}`));
    b.onclick = () => show(c, b);
    $("list").append(b);
  }
  $("list").firstElementChild.click();
}

// --- live chat

async function post(path, body) {
  const r = await fetch(path, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof data.detail === "string" ? data.detail : "The agent could not answer. Is Ollama running?");
  return data;
}

function busy(on) {
  document.querySelectorAll("#form input, #form button").forEach((e) => (e.disabled = on));
  if (!on) $("text").focus();
}

async function play(request) {
  busy(true);
  const wait = add(el("li", "steps", "Thinking…"));
  try {
    const r = await request();
    wait.remove();
    showSteps(r.steps);
    if (r.answer !== undefined) return void (add(el("li", "agent", r.answer)), busy(false));
    const box = el("li", "ask");
    box.append(el("p", "", question(r.confirm)));
    for (const [label, approved] of [["Yes, return it", true], ["No", false]]) {
      const b = el("button", "", label);
      b.onclick = () => {
        box.querySelectorAll("button").forEach((x) => x.remove());
        box.append(el("strong", "", approved ? "You: yes" : "You: no"));
        play(() => post("api/confirm", { approved }));
      };
      box.append(b);
    }
    add(box).querySelector("button").focus();
  } catch (e) {
    wait.remove();
    add(el("li", "note", e.message));
    busy(false);
  }
}

function chat(model) {
  $("mode").textContent = `Live, answered by ${model} on this computer. You are signed in as a demo customer with five orders.`;
  $("form").hidden = false;
  const send = (text) => { add(el("li", "you", text)); play(() => post("api/say", { text })); };
  $("form").onsubmit = (e) => { e.preventDefault(); const text = $("text").value.trim(); $("text").value = ""; if (text) send(text); };
  for (const idea of ["When will my stove arrive?", "Please return my headlamp.", "What do customers say about the Summit stove?", "Show me order A2001."]) {
    const b = el("button", "", idea);
    b.type = "button";
    b.onclick = () => send(idea);
    $("ideas").append(b);
  }
  fetch("api/restart", { method: "POST" });
}

fetch("api/status")
  .then((r) => (r.ok ? r.json() : Promise.reject()))
  .then((s) => chat(s.model))
  .catch(() => replay().catch(() => ($("mode").textContent = "No recorded conversations found.")));
