// The page. It keeps the chat and the PDF text in memory and sends them with
// each question, because the server remembers nothing.
const $ = (selector) => document.querySelector(selector);
const chat = $("#chat"), box = $("#question"), welcome = $("#welcome");

let messages = [];      // [{ role: "user" | "assistant", content }]
let pdf = null;         // { name, text }
let busy = false;
let running = null;     // lets "New chat" stop a question that is still running

const TOOL_NAMES = {
  find_ticker: "Finding stock symbols for",
  get_stock_info: "Getting stock data for",
  get_price_history: "Getting price history for",
  perform_web_search: "Searching the web for",
  process_research: "Researching",
  query_uploaded_document: "Looking in your PDF for",
};

function add(parent, tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text) element.textContent = text;
  parent.append(element);
  return element;
}

function setBusy(value) {
  busy = value;
  $("#send").disabled = value;
  $("#file").disabled = value;
}

function notice(text) {
  $("#notice").textContent = text || "";
  $("#notice").hidden = !text;
}

async function ask(question) {
  if (busy || !question.trim()) return;
  setBusy(true);
  notice("");
  welcome.hidden = true;
  $("#clear").hidden = false;

  const turn = add(chat, "article");
  add(turn, "p", "question", question);
  const steps = add(turn, "ul", "steps");
  add(steps, "li", "", "Thinking");
  turn.scrollIntoView({ block: "start" });

  const controller = running = new AbortController();
  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, history: messages.slice(-6), document: pdf ? pdf.text : "" }),
      signal: controller.signal,
    });
    if (!response.ok) throw new Error("bad response");

    let finished = false;
    for await (const event of readEvents(response)) {
      if (event.type === "tool") add(steps, "li", "", `${TOOL_NAMES[event.name] || event.name} ${event.input}`);
      if (event.type === "step") add(steps, "li", "", event.text);
      if (event.type === "error") { finished = true; add(turn, "p", "error", event.text); }
      if (event.type === "done") { finished = true; showAnswer(turn, event); messages.push({ role: "user", content: question }, { role: "assistant", content: event.answer }); }
    }
    if (!finished) throw new Error("cut off");
  } catch (error) {
    if (controller.signal.aborted) return;
    add(turn, "p", "error", "The connection was lost before the answer finished. Please try again.");
  } finally {
    if (running === controller) {
      turn.classList.add("finished");
      setBusy(false);
      box.focus();
    }
  }
}

// The server sends one JSON object per line. A network chunk can end in the
// middle of a line, so the unfinished part waits for the next chunk.
async function* readEvents(response) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let rest = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) return;
    const lines = (rest + value).split("\n");
    rest = lines.pop();
    for (const line of lines) if (line) yield JSON.parse(line);
  }
}

function showAnswer(turn, event) {
  // The answer can contain text from other websites, so it is cleaned before
  // it is put on the page. Images are dropped too: they could track visitors.
  const answer = add(turn, "div", "answer");
  answer.innerHTML = DOMPurify.sanitize(marked.parse(event.answer, { breaks: true }), { FORBID_TAGS: ["img", "style", "form", "input"], FORBID_ATTR: ["style"] });
  for (const link of answer.querySelectorAll("a")) { link.target = "_blank"; link.rel = "noopener noreferrer"; }
  if (event.chart) drawChart(turn, event.chart);
  const cost = event.calls ? `${event.calls} AI call${event.calls === 1 ? "" : "s"}, ${event.tokens.toLocaleString()} tokens${event.models.length ? `, ${event.models.join(" + ")}` : ""}` : "Live data, no AI call";
  add(turn, "p", "cost", `${cost}, ${event.seconds} seconds`);
}

function drawChart(turn, { ticker, points }) {
  const prices = points.map((point) => point[1]);
  const low = Math.min(...prices), high = Math.max(...prices), last = points.length - 1;
  const x = (i) => (i / last) * 600;
  const y = (price) => 170 - ((price - low) / (high - low || 1)) * 160;
  const change = (prices[last] / prices[0] - 1) * 100;

  const figure = add(turn, "figure");
  const caption = add(figure, "figcaption");
  add(caption, "span", "", `${ticker}, last 6 months (${change >= 0 ? "+" : ""}${change.toFixed(1)}%)`);
  const reading = add(caption, "span");
  const show = (i) => { reading.textContent = `${points[i][0]}: ${prices[i].toFixed(2)}`; };
  show(last);

  figure.insertAdjacentHTML("beforeend",
    `<svg viewBox="0 0 600 180" preserveAspectRatio="none" role="img"><polyline class="price"/><line class="cursor" y1="0" y2="180" visibility="hidden"/></svg>`);
  const svg = figure.querySelector("svg"), cursor = svg.querySelector("line");
  svg.setAttribute("aria-label", `${ticker} closing price from ${prices[0]} to ${prices[last]}`);
  svg.querySelector("polyline").setAttribute("points", prices.map((price, i) => `${x(i)},${y(price)}`).join(" "));
  svg.addEventListener("pointermove", (event) => {
    const area = svg.getBoundingClientRect();
    const i = Math.max(0, Math.min(last, Math.round(((event.clientX - area.left) / area.width) * last)));
    cursor.setAttribute("x1", x(i)); cursor.setAttribute("x2", x(i)); cursor.setAttribute("visibility", "visible");
    show(i);
  });
  svg.addEventListener("pointerleave", () => { cursor.setAttribute("visibility", "hidden"); show(last); });

  const range = add(figure, "div", "range");
  add(range, "span", "", points[0][0]);
  add(range, "span", "", `low ${low.toFixed(2)}, high ${high.toFixed(2)}`);
  add(range, "span", "", points[last][0]);
}

function setPdf(value) {
  pdf = value;
  $("#document").hidden = !value;
  if (value) $("#document span").textContent = `Using ${value.name}${value.shortened ? " (first part only, it's very long)" : ""}`;
}

$("#file").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  event.target.value = "";
  if (!file) return;
  notice("");
  if (file.size > 4_000_000) return notice("That PDF is over 4 MB. Please use a smaller one.");
  setBusy(true);
  $("#document").hidden = false;
  $("#document span").textContent = `Reading ${file.name}`;
  $("#document button").hidden = true;
  try {
    const body = new FormData();
    body.append("file", file);
    const response = await fetch("/api/document", { method: "POST", body });
    const result = await response.json().catch(() => ({}));
    if (response.ok) {
      setPdf({ name: file.name, ...result });
    } else {
      setPdf(pdf);
      notice(typeof result.detail === "string" ? result.detail : "I couldn't read that PDF. Please try again.");
    }
  } catch {
    setPdf(pdf);
    notice("The upload didn't go through. Check your connection and try again.");
  } finally {
    $("#document button").hidden = false;
    setBusy(false);
    box.focus();
  }
});

$("#document button").addEventListener("click", () => setPdf(null));

$("#clear").addEventListener("click", () => {
  running?.abort();
  running = null;
  messages = [];
  setPdf(null);
  notice("");
  setBusy(false);
  chat.querySelectorAll("article").forEach((turn) => turn.remove());
  welcome.hidden = false;
  $("#clear").hidden = true;
  box.focus();
});

$("#examples").addEventListener("click", (event) => {
  if (event.target.tagName === "BUTTON") ask(event.target.textContent);
});

$("#ask").addEventListener("submit", (event) => {
  event.preventDefault();
  if (busy) return;
  const question = box.value.trim();
  box.value = "";
  box.style.height = "";
  ask(question);
});

box.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); $("#ask").requestSubmit(); }
});
box.addEventListener("input", () => { box.style.height = ""; box.style.height = `${box.scrollHeight + 2}px`; });
