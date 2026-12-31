"""The web server. Vercel runs the `app` object below; public/ is the page.

    POST /api/document   PDF in, its text out (the browser keeps the text)
    POST /api/chat       one question in, live steps and the answer out
    GET  /api/health     is it up, and are the keys set?

The server remembers nothing between requests. The browser sends the recent
chat and the document text each time, so visitors cannot see each other's data
and any copy of the server can answer any question.
"""
import json
import logging
import os
import queue
import re
import threading
import time
import uuid

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import RedirectResponse, StreamingResponse
from langchain_core.callbacks import BaseCallbackHandler
from pydantic import BaseModel, Field

import agent
import tools

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("web")

MAX_PDF_BYTES = 4_000_000     # Vercel refuses request bodies over 4.5 MB
MAX_DOCUMENT_CHARS = 1_000_000
HISTORY_MESSAGES = 6          # the last 3 questions and answers
HISTORY_CHARS = 800           # per message: Groq's free tier allows 8k tokens/minute

app = FastAPI(title="Financial Research Agent", docs_url=None, redoc_url=None)


class Message(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(max_length=50_000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1_000)
    history: list[Message] = Field(default=[], max_length=50)
    document: str = Field(default="", max_length=MAX_DOCUMENT_CHARS)


# --- Deciding how to answer ----------------------------------------------------

BARE_TICKER = re.compile(r"^[A-Za-z]{1,6}(?:\.[A-Za-z]{1,3})?$")
TICKER_IN_TEXT = re.compile(r"\b[A-Z]{2,6}(?:\.[A-Z]{1,3})?\b")
WANTS_CHART = re.compile(
    r"\b(chart|charts|graph|plot|trend|trending|history|historical|"
    r"performance|price action|movement|visuali[sz]e|over time)\b", re.IGNORECASE)
# Uppercase words that are common in finance but are not the company discussed.
NOT_TICKERS = frozenset({
    "AI", "PE", "EPS", "IPO", "GDP", "ETF", "CEO", "CFO", "USD", "EUR",
    "NYSE", "NASDAQ", "SEC", "FED", "API", "USA", "UK", "EV", "ESG",
    "YOY", "QOQ", "TTM", "ROI", "ROE", "EBITDA", "PDF", "AND", "THE",
    "FOR", "WITH", "FROM", "THIS", "THAT", "KEY", "OVERALL",
})


def bare_ticker_answer(question: str) -> tuple[str, str] | None:
    """(answer, ticker) when the question is only a ticker, like "TSLA". That
    needs live data but no AI call."""
    text = question.strip().rstrip("?").strip()
    ticker = tools.validate_ticker(text) if BARE_TICKER.match(text) else None
    if not ticker or ticker in NOT_TICKERS:
        return None
    summary = tools.get_stock_summary(ticker)
    if summary.startswith(("Could not find", "Error")):
        return None
    return summary, ticker


def chart_for(texts: list[str]) -> dict | None:
    """Six months of closing prices for the first real ticker in the texts."""
    candidates = [t for text in texts for t in TICKER_IN_TEXT.findall(text)
                  if t not in NOT_TICKERS]
    for ticker in list(dict.fromkeys(candidates))[:5]:
        history = tools.get_stock_history(ticker)
        if history is None:
            continue
        closes = history["Close"].dropna()
        if len(closes) > 1:
            return {"ticker": ticker,
                    "points": [[d.strftime("%Y-%m-%d"), round(float(c), 2)]
                               for d, c in closes.items()]}
    return None


def format_history(history: list[Message]) -> str:
    return "\n".join(
        f"{'Human' if m.role == 'user' else 'AI'}: {m.content[:HISTORY_CHARS]}"
        for m in history[-HISTORY_MESSAGES:])


# --- Answering -----------------------------------------------------------------

class RunRecorder(BaseCallbackHandler):
    """Notes each tool the agent picks and the tokens it spends."""

    def __init__(self, send):
        self.send, self.tools, self.calls, self.tokens = send, [], 0, 0
        self.models: list[str] = []
        self.looked_up: list[str] = []

    def on_agent_action(self, action, **kwargs):
        # "_Exception" is LangChain's name for "the model's format was wrong".
        if not action.tool.startswith("_"):
            self.tools.append(action.tool)
            if action.tool == "find_ticker":
                self.looked_up += str(action.tool_input).strip(" '\"").split(",")
            self.send({"type": "tool", "name": action.tool, "input": str(action.tool_input)[:200]})

    def on_llm_end(self, response, **kwargs):
        self.calls += 1
        for generations in response.generations:
            for generation in generations:
                message = getattr(generation, "message", None)
                usage = getattr(message, "usage_metadata", None)
                self.tokens += (usage or {}).get("total_tokens", 0)
                model = getattr(message, "response_metadata", {}).get("model_name")
                if model and model not in self.models:
                    self.models.append(model)


# Ways an answer can say "this company isn't on the stock market".
NOT_LISTED = re.compile(
    r"\b(privately[- ](held|owned)|private (company|entity|ownership|firm)|"
    r"(not|isn't|is not) (publicly (traded|listed)|public|listed)|unlisted|delisted)\b"
    r"|\(private\)|: private\b", re.IGNORECASE)


def unchecked_claims(answer: str, looked_up: list[str]) -> list[str]:
    """Sentences saying a company isn't listed, where that company was never
    looked up. The AI's memory is old: it once said SpaceX was still private."""
    names = [name.strip().split()[0].lower() for name in looked_up if name.strip()]
    sentences = re.split(r"(?<=[.!?])\s+|\n+", answer)
    return [s for s in sentences
            if NOT_LISTED.search(s) and not any(name in s.lower() for name in names)]


def ask_agent(request: ChatRequest, recorder: RunRecorder, send) -> str:
    history = format_history(request.history)
    answer = run_agent(request.question, history, recorder, send)
    if unchecked_claims(answer, recorder.looked_up):
        send({"type": "step", "text": "Checking which companies are really listed"})
        answer = run_agent(
            f"{request.question}\n(Call find_ticker first, with every company named above in one "
            "call. Do this even if an earlier answer said a company is private.)",
            history, recorder, send)
        if unchecked_claims(answer, recorder.looked_up):
            answer += ("\n\n**Please check:** I couldn't confirm which of these companies are "
                       "listed on a stock exchange.")
    return answer


def run_agent(question: str, history: str, recorder: RunRecorder, send) -> str:
    executor = agent.make_agent_executor()
    inputs = {"input": question, "chat_history": history}
    try:
        result = executor.invoke(inputs, config={"callbacks": [recorder]})
    except Exception as error:
        # A per-minute limit clears in seconds, so wait and try once more.
        delay = agent.per_minute_retry_delay(error)
        if delay is None:
            raise
        send({"type": "step", "text": f"Busy, trying again in {delay:.0f} seconds"})
        time.sleep(delay)
        result = executor.invoke(inputs, config={"callbacks": [recorder]})
    answer = result["output"]
    if answer.startswith("Agent stopped"):
        return "I couldn't finish that one. Try asking about one company or one point at a time."
    return answer


def answer_question(request: ChatRequest, send) -> None:
    """Answers one question, sending events as it works. Always ends with
    either a "done" or an "error" event, and always writes one log line."""
    started, request_id = time.time(), uuid.uuid4().hex[:8]
    recorder, outcome = RunRecorder(send), "ok"
    try:
        tools.start_request(tools.RequestState(
            report=lambda text: send({"type": "step", "text": text})))

        direct = bare_ticker_answer(request.question)
        if direct:
            answer, ticker = direct
            chart = chart_for([ticker])
        else:
            if request.document:
                tools.store_in_vector_db(tools.chunk_text(request.document), "uploaded_document")
            answer = ask_agent(request, recorder, send)
            chart = chart_for([answer, request.question]) if WANTS_CHART.search(request.question) else None

        send({"type": "done", "answer": answer, "chart": chart,
              "calls": recorder.calls, "tokens": recorder.tokens, "models": recorder.models,
              "seconds": round(time.time() - started, 1)})
    except Exception as error:
        outcome = type(error).__name__
        logger.exception("request %s failed", request_id)
        send({"type": "error", "text": agent.friendly_llm_error(error) or
              f"Something went wrong on our side. Please try again. (Reference: {request_id})"})
    finally:
        # One line per question, easy to search in Vercel's logs. The question
        # itself is left out because it belongs to the visitor.
        logger.info(json.dumps({
            "event": "question", "id": request_id, "outcome": outcome,
            "seconds": round(time.time() - started, 1), "tools": recorder.tools,
            "llm_calls": recorder.calls, "models": recorder.models, "tokens": recorder.tokens,
            "has_document": bool(request.document), "limits": agent.get_rate_limits()}))
        send(None)


# --- Routes --------------------------------------------------------------------

@app.post("/api/chat")
def chat(request: ChatRequest):
    events: queue.Queue = queue.Queue()
    # The work runs in its own thread, so each step reaches the browser as it
    # happens instead of all at the end.
    threading.Thread(target=answer_question, args=(request, events.put), daemon=True).start()

    def stream():
        while (event := events.get()) is not None:
            yield json.dumps(event) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store"})


@app.post("/api/document")
def read_document(file: UploadFile):
    data = file.file.read(MAX_PDF_BYTES + 1)
    if len(data) > MAX_PDF_BYTES:
        raise HTTPException(413, "That PDF is over 4 MB. Please use a smaller one.")
    file.file.seek(0)
    text = tools.parse_pdf(file.file)
    if not text:
        raise HTTPException(422, "I couldn't find any text in that PDF. Scanned pages aren't supported.")
    return {"text": text[:MAX_DOCUMENT_CHARS], "shortened": len(text) > MAX_DOCUMENT_CHARS}


@app.get("/api/health")
def health():
    return {"ok": True, "keys_set": {
        name: bool(os.environ.get(name))
        for name in ("GOOGLE_API_KEY", "GROQ_API_KEY", "SERPER_API_KEY", "FIRECRAWL_API_KEY")}}


@app.get("/", include_in_schema=False)
def home():
    return RedirectResponse("/index.html")
