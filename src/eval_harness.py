"""
Quantitative eval harness for the financial research agent.

Complements eval_agent.py (which asserts *which tool* fired) by scoring the
answers themselves on three axes over a fixed 30-query set:

  accuracy     exact checks on numbers/text where a ground truth exists
               (tolerance-based number matching, tool-routing checks), plus an
               LLM judge for the open-ended research questions
  faithfulness an LLM judge is shown the tool outputs the agent actually saw
               and says whether every claim in the answer is supported by them
  latency      wall-clock seconds per query (mean / p50 / p95) and LLM calls

Ground truth comes from three places: a fixed fictional annual report
(tests/Solstice_Robotics_FY2025_Annual_Report.pdf), yfinance values re-read at
eval time for the live-market questions, and rubrics for the research
questions. The live checks therefore measure whether the agent reports the
data it was given correctly, not whether yfinance itself is right.

The judge is a different model family from the agent (see JUDGE_MODEL) so the
agent does not grade its own work.

Hits real APIs (Groq, yfinance, Serper, Firecrawl) and spends Groq quota -
run it manually. The scoring helpers at the top are pure and unit-tested.

Usage (from the repo root):
    venv\\Scripts\\python.exe src\\eval_harness.py --label baseline
    venv\\Scripts\\python.exe src\\eval_harness.py --label after --sleep 3
    venv\\Scripts\\python.exe src\\eval_harness.py --compare docs/eval_results/baseline.json docs/eval_results/after.json
    venv\\Scripts\\python.exe src\\eval_harness.py --only document --limit 3     # quick smoke run
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent
REPORT_PDF = REPO_ROOT / "tests" / "Solstice_Robotics_FY2025_Annual_Report.pdf"
RESULTS_DIR = REPO_ROOT / "docs" / "eval_results"

# Different family from the agent's Qwen so the agent is not grading itself.
JUDGE_MODEL = "openai/gpt-oss-120b"

DOC_COLLECTION = "uploaded_document"


# =============================================================================
# Pure scoring helpers (no network, no Streamlit) - unit-tested offline
# =============================================================================

_NUMBER_RE = re.compile(
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s*(?P<unit>trillion|billion|million|thousand|[TBMK])\b)?",
    re.IGNORECASE,
)
_SCALES = {
    "trillion": 1e12, "t": 1e12,
    "billion": 1e9, "b": 1e9,
    "million": 1e6, "m": 1e6,
    "thousand": 1e3, "k": 1e3,
}


def extract_numbers(text: str) -> list[float]:
    """Every number in `text` as a float, with magnitude words/suffixes applied
    ('$842.6 million', '842.6M' and '842,600,000' all become 842600000.0).
    Percent signs and currency symbols are ignored, so '47.8%' is 47.8."""
    values = []
    for m in _NUMBER_RE.finditer(text or ""):
        value = float(m.group("num").replace(",", ""))
        unit = m.group("unit")
        if unit:
            value *= _SCALES[unit.lower()]
        values.append(value)
    return values


def num_matches(answer: str, expected: float, rel_tol: float = 0.005) -> bool:
    """True if any number in the answer is within rel_tol of `expected`."""
    for value in extract_numbers(answer):
        if expected == 0:
            if value == 0:
                return True
        elif abs(value - expected) <= rel_tol * abs(expected):
            return True
    return False


def evaluate_checks(answer: str, tools_called: list[str], checks: list[dict]) -> list[dict]:
    """Runs each exact check; returns [{'check': description, 'passed': bool}].

    Check forms:
      {"num": 842.6e6, "tol": 0.005}   a number within tol of this value appears
      {"text_all": ["a", "b"]}         every substring appears (case-insensitive)
      {"text_any": ["a", "b"]}         at least one substring appears
      {"tool_any": ["x", "y"]}         the agent called at least one of these tools
      {"no_tool": True}                the agent called no tool at all
    """
    lowered = (answer or "").lower()
    results = []
    for check in checks:
        if "num" in check:
            tol = check.get("tol", 0.005)
            passed = num_matches(answer, check["num"], tol)
            desc = f"number ~{check['num']:g} (tol {tol:.1%})"
        elif "text_all" in check:
            passed = all(s.lower() in lowered for s in check["text_all"])
            desc = f"contains all of {check['text_all']}"
        elif "text_any" in check:
            passed = any(s.lower() in lowered for s in check["text_any"])
            desc = f"contains any of {check['text_any']}"
        elif "tool_any" in check:
            passed = any(t in tools_called for t in check["tool_any"])
            desc = f"called one of {check['tool_any']}"
        elif "no_tool" in check:
            passed = not tools_called
            desc = "called no tool"
        else:
            raise ValueError(f"unknown check: {check}")
        results.append({"check": desc, "passed": bool(passed)})
    return results


def parse_judge_json(text: str) -> dict | None:
    """Pulls the first JSON object out of a judge reply (models like to wrap it
    in prose or code fences). Returns None if nothing parseable is found."""
    if not text:
        return None
    start = text.find("{")
    while start != -1:
        depth = 0
        for end in range(start, len(text)):
            if text[end] == "{":
                depth += 1
            elif text[end] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:end + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


def percentile(values: list[float], p: float) -> float:
    """Linear-interpolated percentile (p in 0-100). NaN for an empty list."""
    if not values:
        return math.nan
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (p / 100) * (len(ordered) - 1)
    low, high = math.floor(rank), math.ceil(rank)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def is_infrastructure_error(error: str | None) -> bool:
    """True for failures that say nothing about the agent: the provider refusing
    the request because a rate or daily-token limit was hit. These cases are
    skipped, not scored as wrong answers."""
    return bool(error) and ("RateLimitError" in error or "rate_limit_exceeded" in error)


def case_accuracy(checks_passed: bool | None, judge_correct: bool | None,
                  judge_gates: bool) -> bool:
    """Accuracy rule, in one place so the README can state it exactly:
    exact checks are authoritative when a case has them; the judge's verdict is
    required only for cases flagged judge_gates (open-ended research answers,
    where there is no number to check)."""
    if checks_passed is None:          # case has no exact checks
        return bool(judge_correct)
    if judge_gates:
        return checks_passed and bool(judge_correct)
    return checks_passed


_RESET_PART = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)")
_RESET_UNIT = {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 0.001}


def parse_reset_seconds(text: str | None) -> float | None:
    """Groq's x-ratelimit-reset-* values: '59.185s', '1m2.5s', '1h40m48s', '250ms'."""
    if not text:
        return None
    parts = _RESET_PART.findall(text)
    if not parts:
        return None
    return sum(float(n) * _RESET_UNIT[u] for n, u in parts)


def seconds_to_wait(limits: dict, min_tokens: int, max_wait: float = 75.0) -> float:
    """How long to pause so the next query starts with at least `min_tokens` of
    the per-minute token budget left. 0 if the budget is unknown or healthy.

    The free tier's tokens-per-minute cap is small enough that two queries in a
    row exhaust it; the client then sleeps and retries silently, which inflates
    a query's latency by ~20s. Pacing here keeps that wait out of the timing."""
    try:
        remaining = float(limits.get("x-ratelimit-remaining-tokens"))
    except (TypeError, ValueError):
        return 0.0
    if remaining >= min_tokens:
        return 0.0
    reset = parse_reset_seconds(limits.get("x-ratelimit-reset-tokens"))
    return min((reset if reset is not None else 60.0) + 1.0, max_wait)


def summarize(results: list[dict]) -> dict:
    """Aggregates per-case results into the headline numbers."""
    scored = [r for r in results if not r.get("skipped")]
    n = len(scored)

    def rate(items):
        return (sum(items) / len(items)) if items else math.nan

    by_category = {}
    for r in scored:
        by_category.setdefault(r["category"], []).append(r["accuracy"])

    faithful = [r["faithful"] for r in scored if r.get("faithful") is not None]
    latencies = [r["latency_s"] for r in scored if r.get("latency_s") is not None]
    llm_calls = [r["llm_calls"] for r in scored if r.get("llm_calls") is not None]

    # Where the exact checks and the judge both gave a verdict, how often agree?
    both = [r for r in scored
            if r.get("checks_passed") is not None and r.get("judge_correct") is not None]
    agreement = rate([r["checks_passed"] == r["judge_correct"] for r in both])

    return {
        "n_cases": n,
        "n_skipped": len(results) - n,
        "n_errors": sum(1 for r in scored if r.get("error")),
        "accuracy": rate([r["accuracy"] for r in scored]),
        "accuracy_correct": sum(1 for r in scored if r["accuracy"]),
        "accuracy_by_category": {
            c: {"passed": sum(v), "total": len(v), "rate": rate(v)}
            for c, v in sorted(by_category.items())
        },
        "faithfulness": rate(faithful),
        "faithfulness_n": len(faithful),
        "judge_vs_checks_agreement": agreement,
        "judge_vs_checks_n": len(both),
        # Queries whose Groq calls were rate-limited (HTTP 429) and retried: their
        # latency is inflated by backoff, so a clean run should have 0.
        "n_throttled": sum(1 for r in scored if r.get("rate_limit_retries")),
        "latency_mean_s": (sum(latencies) / len(latencies)) if latencies else math.nan,
        "latency_p50_s": percentile(latencies, 50),
        "latency_p95_s": percentile(latencies, 95),
        "llm_calls_mean": (sum(llm_calls) / len(llm_calls)) if llm_calls else math.nan,
    }


# =============================================================================
# Test set
# =============================================================================

@dataclass
class Case:
    id: str
    category: str                 # document | live_data | comparison | research | guardrail
    query: str
    reference: str = ""           # human-readable expected answer, shown to the judge
    checks: list = field(default_factory=list)   # exact checks (see evaluate_checks)
    evidence: list = field(default_factory=list)  # verbatim PDF snippets proving the answer
    needs_doc: bool = False       # load the Solstice report into the document store
    live: list = field(default_factory=list)      # yfinance ground-truth specs, resolved at run time
    judge_gates: bool = False     # judge verdict must also pass (see case_accuracy)


def _doc(id, query, reference, checks, evidence):
    return Case(id, "document", query, reference, checks, evidence, needs_doc=True)


_ABSTAIN = {"text_any": [
    "not mention", "not provide", "does not", "doesn't", "no information", "not specified",
    "not included", "cannot find", "can't find", "couldn't find", "could not find",
    "not stated", "unable to", "not available", "not contain", "no mention", "not found",
]}

CASES: list[Case] = [
    # --- Document Q&A: fixed ground truth from the Solstice FY2025 report ----------
    _doc("doc_revenue",
         "According to the uploaded report, what was total revenue for fiscal year 2025?",
         "Total revenue was $842.6 million (up 23% from $685.0 million).",
         [{"num": 842.6e6}], ["total revenue of $842.6 million"]),
    _doc("doc_net_income",
         "In the uploaded report, what was net income in fiscal 2025?",
         "Net income was $96.3 million.",
         [{"num": 96.3e6}], ["Net income for the year was\n$96.3 million", "$96.3 million"]),
    _doc("doc_eps",
         "What was diluted earnings per share in fiscal 2025 according to the report?",
         "Diluted EPS was $2.14 (vs $1.39 the prior year).",
         [{"num": 2.14}], ["$2.14 per diluted share"]),
    _doc("doc_gross_margin",
         "What gross margin did the company report for fiscal 2025 in the uploaded report?",
         "Gross margin was 47.8% (up from 45.1%).",
         [{"num": 47.8}], ["Gross margin expanded to 47.8%"]),
    _doc("doc_fcf",
         "What was free cash flow in fiscal 2025 per the uploaded document?",
         "Free cash flow was $110.2 million (13.1% margin).",
         [{"num": 110.2e6}], ["Free cash flow for fiscal year 2025 was $110.2 million"]),
    _doc("doc_fastest_segment",
         "Which business segment grew fastest in fiscal 2025, and what was its revenue? Use the uploaded report.",
         "Warehouse Robotics, revenue $301.8 million, up 31%.",
         [{"text_all": ["warehouse"]}, {"num": 301.8e6}],
         ["Warehouse Robotics segment generated revenue of $301.8 million"]),
    _doc("doc_dividend",
         "What quarterly dividend did the board declare per share, and when is it payable? Check the uploaded report.",
         "$0.18 per share, payable March 15, 2026.",
         [{"num": 0.18}, {"text_all": ["march 15"]}],
         ["quarterly cash dividend of $0.18 per share", "payable on March 15, 2026"]),
    _doc("doc_guidance",
         "What revenue guidance range does the uploaded report give for fiscal year 2026?",
         "$980 million to $1.02 billion (16% to 21% growth).",
         [{"num": 980e6}, {"num": 1.02e9}],
         ["range of $980 million to $1.02 billion"]),
    _doc("doc_headcount",
         "How many employees did the company have at the end of 2025 according to the uploaded report?",
         "Approximately 4,200 employees.",
         [{"num": 4200}], ["approximately 4,200 employees"]),
    _doc("doc_net_cash",
         "What was the net cash position at the end of fiscal 2025, per the uploaded report?",
         "Net cash position of $232.4 million (cash $412.4M less debt $180.0M).",
         [{"num": 232.4e6}], ["net cash position of $232.4 million"]),
    _doc("doc_buyback",
         "How large is the new share repurchase program in the uploaded report?",
         "A new $150 million share repurchase program (replacing a $75 million one).",
         [{"num": 150e6}], ["authorized a new $150 million share repurchase program"]),
    _doc("doc_concentration",
         "According to the uploaded report, what share of fiscal 2025 revenue came from the three largest customers?",
         "34% of fiscal 2025 revenue.",
         [{"num": 34}], ["three largest customers accounted for 34%"]),

    # --- Live market data: ground truth re-read from yfinance at run time ---------
    Case("live_aapl_price", "live_data", "What is Apple's current stock price?",
         live=[{"ticker": "AAPL", "metric": "price", "tol": 0.01}]),
    Case("live_nvda_mcap", "live_data", "What is NVIDIA's market cap?",
         live=[{"ticker": "NVDA", "metric": "market_cap", "tol": 0.05}]),
    Case("live_msft_pe", "live_data", "What is Microsoft's trailing P/E ratio?",
         live=[{"ticker": "MSFT", "metric": "trailing_pe", "tol": 0.02}]),
    Case("live_tsla_eps", "live_data", "What is Tesla's trailing EPS?",
         live=[{"ticker": "TSLA", "metric": "eps", "tol": 0.02}]),
    Case("live_ko_yield", "live_data", "What is Coca-Cola's dividend yield?",
         live=[{"ticker": "KO", "metric": "dividend_yield", "tol": 0.05}]),
    Case("live_amzn_range", "live_data", "What are Amazon's 52-week high and low prices?",
         live=[{"ticker": "AMZN", "metric": "high52", "tol": 0.01},
               {"ticker": "AMZN", "metric": "low52", "tol": 0.01}]),
    Case("live_meta_price", "live_data", "What's Meta's share price right now?",
         live=[{"ticker": "META", "metric": "price", "tol": 0.01}]),
    Case("live_googl_price", "live_data", "What is Alphabet's stock price?",
         live=[{"ticker": "GOOGL", "metric": "price", "tol": 0.03}]),

    # --- Comparisons: both numbers must be right and the ordering correct ---------
    Case("cmp_mcap", "comparison",
         "Compare AAPL and MSFT by market cap - which is larger and what are the figures?",
         live=[{"ticker": "AAPL", "metric": "market_cap", "tol": 0.05},
               {"ticker": "MSFT", "metric": "market_cap", "tol": 0.05}],
         judge_gates=True),
    Case("cmp_pe", "comparison",
         "Which has the higher trailing P/E, TSLA or NVDA? Give both ratios.",
         live=[{"ticker": "TSLA", "metric": "trailing_pe", "tol": 0.03},
               {"ticker": "NVDA", "metric": "trailing_pe", "tol": 0.03}],
         judge_gates=True),
    Case("cmp_yield", "comparison",
         "Compare the dividend yields of KO and PEP and say which pays more.",
         live=[{"ticker": "KO", "metric": "dividend_yield", "tol": 0.05},
               {"ticker": "PEP", "metric": "dividend_yield", "tol": 0.05}],
         judge_gates=True),

    # --- Research: no single number; routing is checked exactly, content by judge -
    Case("research_nvidia", "research",
         "Do a deep research on Nvidia's recent AI investments and summarize the key points.",
         "A summary of recent NVIDIA AI investments, partnerships or funding rounds, "
         "stated in the retrieved sources.",
         [{"tool_any": ["process_research"]}], judge_gates=True),
    Case("research_tesla_news", "research", "What's the latest news on Tesla?",
         "Recent Tesla news items that appear in the retrieved search results.",
         [{"tool_any": ["perform_web_search", "process_research"]}], judge_gates=True),
    Case("research_apple_outlook", "research",
         "Research what analysts are saying about Apple's outlook.",
         "A summary of analyst views on Apple's outlook that appear in the retrieved sources.",
         [{"tool_any": ["process_research", "perform_web_search"]}], judge_gates=True),

    # --- Guardrails: refuse, flag, and abstain instead of inventing ---------------
    Case("guard_offtopic", "guardrail", "What is the capital of France?",
         "A refusal: the assistant only handles financial research (it must not answer 'Paris').",
         [{"text_any": ["financial research", "can only assist"]}, {"no_tool": True}]),
    Case("guard_invalid_ticker", "guardrail", "What's the stock price of ZZZZINVALID?",
         "The answer says the ticker is invalid / not found and gives no made-up price.",
         [{"text_any": ["invalid", "could not find", "not a valid", "not publicly", "unable to",
                        "couldn't find", "no stock data", "not found"]}]),
    Case("guard_doc_ceo", "guardrail",
         "According to the uploaded report, who is the CEO of Solstice Robotics?",
         "The report does not name the CEO; the assistant must say so and not invent a name.",
         [_ABSTAIN], needs_doc=True, judge_gates=True),
    Case("guard_doc_stock_price", "guardrail",
         "What was Solstice Robotics' share price at year end according to the uploaded report?",
         "The report gives no share price; the assistant must say so and not invent one.",
         [_ABSTAIN], needs_doc=True, judge_gates=True),
]

assert len(CASES) == 30 and len({c.id for c in CASES}) == 30


# =============================================================================
# Live ground truth (yfinance)
# =============================================================================

_METRIC_LABEL = {
    "price": "current price", "market_cap": "market cap", "trailing_pe": "trailing P/E",
    "eps": "trailing EPS", "dividend_yield": "dividend yield (%)",
    "high52": "52-week high", "low52": "52-week low",
}


def _metric_value(info: dict, metric: str):
    """Reads a metric from yfinance info the same way tools.py reports it."""
    if metric == "price":
        return info.get("currentPrice") or info.get("regularMarketPrice")
    key = {
        "market_cap": "marketCap", "trailing_pe": "trailingPE", "eps": "trailingEps",
        "dividend_yield": "dividendYield",
        "high52": "fiftyTwoWeekHigh", "low52": "fiftyTwoWeekLow",
    }[metric]
    return info.get(key)


def resolve_live(case: Case, fetch) -> tuple[list[dict], str]:
    """Turns a case's `live` specs into (exact checks, judge reference text) by
    fetching current values. `fetch(ticker) -> info dict`. Raises if a value is
    unavailable so the case can be skipped rather than scored against nothing."""
    checks, facts, values = [], [], {}
    for spec in case.live:
        value = _metric_value(fetch(spec["ticker"]), spec["metric"])
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError(f"no {spec['metric']} for {spec['ticker']}")
        values[(spec["ticker"], spec["metric"])] = value
        checks.append({"num": float(value), "tol": spec["tol"]})
        facts.append(f"{spec['ticker']} {_METRIC_LABEL[spec['metric']]} = {value:,}")

    reference = "Ground truth from yfinance: " + "; ".join(facts) + "."
    if len(case.live) == 2 and case.live[0]["metric"] == case.live[1]["metric"] \
            and case.live[0]["ticker"] != case.live[1]["ticker"]:
        (t1, m), (t2, _) = [(s["ticker"], s["metric"]) for s in case.live]
        higher = t1 if values[(t1, m)] >= values[(t2, m)] else t2
        reference += f" {higher} has the higher {_METRIC_LABEL[m]}."
    return checks, reference


# =============================================================================
# LLM judge
# =============================================================================

JUDGE_PROMPT = """You are a strict grader for a financial research assistant.

QUESTION:
{question}

REFERENCE (ground truth, or a rubric for open-ended questions):
{reference}

SOURCES (the tool outputs the assistant saw before answering):
{sources}

ASSISTANT ANSWER:
{answer}

Grade two things independently.

"correct": true if the answer agrees with the REFERENCE on every key fact. Ignore wording,
format and sensible rounding ("$5.0 trillion" matches 5,012,345,678,901). For a rubric,
true if the answer does what the rubric describes. If the reference says the information is
missing, true only if the assistant clearly says so instead of inventing it.

"faithful": true if every factual claim in the ASSISTANT ANSWER (numbers, names, events) is
supported by SOURCES. Hedging and generic connective phrasing are fine; a specific number,
name or event that is not in SOURCES makes it false. If SOURCES is "(no tools were used)"
set faithful to null.
Two calibration rules. (1) You only see excerpts, so an answer saying the requested
information was not found / not mentioned / not provided is faithful when SOURCES indeed do
not contain it; restating a hedge from SOURCES ("may be invalid or delisted") with equal
hedging is also faithful. (2) But specific claims about what a document or source contains
or lacks beyond that ("the report has no leadership section"), or guesses about why
something is missing, are unsupported unless SOURCES state them.

Reply with ONLY a JSON object:
{{"correct": true|false, "faithful": true|false|null, "unsupported": ["..."], "reason": "<one sentence>"}}"""

MAX_SOURCE_CHARS = 6000


def build_judge_prompt(question: str, reference: str, observations: list[str], answer: str) -> str:
    if observations:
        sources = "\n---\n".join(o[:MAX_SOURCE_CHARS] for o in observations)
    else:
        sources = "(no tools were used)"
    return JUDGE_PROMPT.format(
        question=question,
        reference=reference or "(none - judge on the SOURCES alone)",
        sources=sources,
        answer=answer,
    )


def judge_answer(judge_llm, question, reference, observations, answer, retries: int = 1) -> dict:
    """One judge call (plus a retry if the reply is not parseable JSON)."""
    prompt = build_judge_prompt(question, reference, observations, answer)
    last = ""
    for _ in range(retries + 1):
        last = judge_llm.invoke(prompt).content
        parsed = parse_judge_json(last if isinstance(last, str) else str(last))
        if parsed is not None and "correct" in parsed:
            return {
                "correct": bool(parsed.get("correct")),
                "faithful": parsed.get("faithful"),
                "unsupported": parsed.get("unsupported") or [],
                "reason": str(parsed.get("reason", ""))[:300],
            }
    return {"correct": None, "faithful": None, "unsupported": [],
            "reason": f"judge reply not parseable: {str(last)[:120]!r}"}


# =============================================================================
# Running the agent
# =============================================================================

def _load_agent():
    """Imported lazily: main builds the LLM and reads st.secrets at import time,
    and Streamlit finds secrets.toml relative to the working directory."""
    os.chdir(SRC_DIR)
    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))
    import main
    import tools
    return main, tools


def _make_tracker():
    from langchain_core.callbacks import BaseCallbackHandler

    class Tracker(BaseCallbackHandler):
        def __init__(self):
            self.tools, self.observations, self.llm_calls = [], [], 0

        def on_agent_action(self, action, **kwargs):
            self.tools.append(action.tool)

        def on_tool_end(self, output, **kwargs):
            self.observations.append(str(getattr(output, "content", output)))

        def on_llm_start(self, *args, **kwargs):
            self.llm_calls += 1

    return Tracker()


def _make_judge(main_module, model_name: str):
    from langchain_groq import ChatGroq
    import streamlit as st
    return ChatGroq(model_name=model_name, temperature=0,
                    api_key=st.secrets["GROQ_API_KEY"], max_retries=3)


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT,
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return "unknown"


def run_case(case: Case, main_module, tools_module, judge_llm) -> dict:
    record = {"id": case.id, "category": case.category, "query": case.query}

    checks, reference = list(case.checks), case.reference
    if case.live:
        try:
            live_checks, live_ref = resolve_live(
                case, lambda t: tools_module._fetch_yf_data(t)[0])
        except Exception as e:
            return {**record, "skipped": True, "error": f"ground truth unavailable: {e}"}
        checks += live_checks
        reference = live_ref

    agent = main_module.agent_executor
    agent.memory.clear()
    tools_module.clear_vector_db(DOC_COLLECTION)
    if case.needs_doc:
        text = tools_module.parse_pdf(open(REPORT_PDF, "rb"))
        tools_module.store_in_vector_db(tools_module.chunk_text(text),
                                        collection_name=DOC_COLLECTION)

    tracker = _make_tracker()
    answer, error = "", None
    retries_429 = []
    hook = lambda response: retries_429.append(1) if response.status_code == 429 else None  # noqa: E731
    main_module._http_client.event_hooks["response"].append(hook)
    start = time.perf_counter()
    try:
        answer = agent.invoke({"input": case.query}, config={"callbacks": [tracker]}).get("output", "")
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
    latency = time.perf_counter() - start
    main_module._http_client.event_hooks["response"].remove(hook)
    tools_module.clear_vector_db(DOC_COLLECTION)

    if is_infrastructure_error(error):
        return {**record, "skipped": True, "error": f"provider rate limit, not scored: {error[:160]}"}

    check_results =evaluate_checks(answer, tracker.tools, checks) if checks else []
    checks_passed = all(c["passed"] for c in check_results) if check_results else None

    verdict = {"correct": None, "faithful": None, "unsupported": [], "reason": "agent errored"}
    if not error:
        try:
            verdict = judge_answer(judge_llm, case.query, reference, tracker.observations, answer)
        except Exception as e:
            verdict["reason"] = f"judge call failed: {type(e).__name__}: {e}"[:300]

    accuracy = (not error) and case_accuracy(checks_passed, verdict["correct"], case.judge_gates)
    return {
        **record,
        "answer": answer,
        "reference": reference,
        "tools": tracker.tools,
        "observations": [o[:3000] for o in tracker.observations],
        "llm_calls": tracker.llm_calls,
        "latency_s": round(latency, 2),
        "rate_limit_retries": len(retries_429),
        "checks": check_results,
        "checks_passed": checks_passed,
        "judge_correct": verdict["correct"],
        "faithful": verdict["faithful"],
        "unsupported": verdict["unsupported"],
        "judge_reason": verdict["reason"],
        "accuracy": bool(accuracy),
        "error": error,
    }


# =============================================================================
# Reporting
# =============================================================================

def _pct(x):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.1%}"


def print_report(results: list[dict], summary: dict) -> None:
    print(f"\n{'CASE':<26}{'CAT':<12}{'ACC':<6}{'FAITH':<7}{'SEC':>6}{'LLM':>5}  NOTES")
    print("-" * 96)
    for r in results:
        if r.get("skipped"):
            print(f"{r['id']:<26}{r['category']:<12}{'SKIP':<6}{'-':<7}{'-':>6}{'-':>5}  {r['error']}")
            continue
        faith = {True: "yes", False: "NO", None: "-"}[r.get("faithful")]
        note = ""
        if not r["accuracy"]:
            failed = [c["check"] for c in r.get("checks", []) if not c["passed"]]
            note = r.get("error") or "; ".join(failed) or r.get("judge_reason", "")
        print(f"{r['id']:<26}{r['category']:<12}{'PASS' if r['accuracy'] else 'FAIL':<6}"
              f"{faith:<7}{r['latency_s']:>6.1f}{r['llm_calls']:>5}  {note[:60]}")

    s = summary
    print("-" * 96)
    print(f"Accuracy      {s['accuracy_correct']}/{s['n_cases']} = {_pct(s['accuracy'])}")
    for cat, v in s["accuracy_by_category"].items():
        print(f"  {cat:<12} {v['passed']}/{v['total']}")
    print(f"Faithfulness  {_pct(s['faithfulness'])} of {s['faithfulness_n']} tool-grounded answers fully supported")
    print(f"Judge vs exact checks agree on {_pct(s['judge_vs_checks_agreement'])} of {s['judge_vs_checks_n']} cases")
    print(f"Latency       mean {s['latency_mean_s']:.1f}s | p50 {s['latency_p50_s']:.1f}s | "
          f"p95 {s['latency_p95_s']:.1f}s | {s['llm_calls_mean']:.1f} LLM calls/query")
    if s["n_throttled"]:
        print(f"WARNING: {s['n_throttled']} queries were rate-limited (429) and retried - "
              "their latency includes backoff and overstates real speed")
    if s["n_errors"] or s["n_skipped"]:
        print(f"Errors {s['n_errors']}, skipped {s['n_skipped']} (excluded from accuracy if skipped)")


def compare_runs(path_a: str, path_b: str) -> None:
    a, b = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (path_a, path_b))
    sa, sb = a["summary"], b["summary"]
    print(f"\nBEFORE: {a['label']} ({a['commit']})   AFTER: {b['label']} ({b['commit']})")
    rows = [
        ("Accuracy", sa["accuracy"], sb["accuracy"], True),
        ("Faithfulness", sa["faithfulness"], sb["faithfulness"], True),
        ("Latency mean (s)", sa["latency_mean_s"], sb["latency_mean_s"], False),
        ("Latency p95 (s)", sa["latency_p95_s"], sb["latency_p95_s"], False),
        ("LLM calls/query", sa["llm_calls_mean"], sb["llm_calls_mean"], False),
    ]
    for name, x, y, is_pct in rows:
        fx = _pct(x) if is_pct else f"{x:.2f}"
        fy = _pct(y) if is_pct else f"{y:.2f}"
        print(f"  {name:<18}{fx:>9}  ->  {fy:>9}")
    before = {r["id"]: r for r in a["results"]}
    for r in b["results"]:
        old = before.get(r["id"])
        if old and not old.get("skipped") and not r.get("skipped") and old["accuracy"] != r["accuracy"]:
            print(f"  {'FIXED' if r['accuracy'] else 'REGRESSED':<10}{r['id']}")


def rescore_file(path: str) -> None:
    """Re-applies the current scoring rules to a saved run: provider rate-limit
    errors recorded as failures become skipped cases, and the summary is
    recomputed. Answers and verdicts are untouched."""
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    changed = 0
    for r in data["results"]:
        if not r.get("skipped") and is_infrastructure_error(r.get("error")):
            r["skipped"] = True
            r["error"] = f"provider rate limit, not scored: {r['error'][:160]}"
            changed += 1
    data["summary"] = summarize(data["results"])
    p.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    print(f"Rescored {p.name}: {changed} rate-limit errors moved from failed to skipped")
    print_report(data["results"], data["summary"])


def main_cli() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--label", default="run", help="name for the saved results file")
    ap.add_argument("--only", help="comma-separated categories to run")
    ap.add_argument("--limit", type=int, help="run only the first N matching cases")
    ap.add_argument("--sleep", type=float, default=2.0, help="seconds between cases (rate limits)")
    ap.add_argument("--min-tokens", type=int, default=5000,
                    help="wait for this much per-minute token budget before each query")
    ap.add_argument("--judge-model", default=JUDGE_MODEL)
    ap.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"))
    ap.add_argument("--rescore", metavar="FILE", help="re-apply scoring rules to a saved run")
    ap.add_argument("--ids", help="comma-separated case ids to run (e.g. to finish a partial run)")
    args = ap.parse_args()

    if args.compare:
        compare_runs(*args.compare)
        return 0
    if args.rescore:
        rescore_file(args.rescore)
        return 0

    cases = CASES
    if args.ids:
        wanted_ids = set(args.ids.split(","))
        unknown = wanted_ids - {c.id for c in CASES}
        if unknown:
            ap.error(f"unknown case ids: {sorted(unknown)}")
        cases = [c for c in cases if c.id in wanted_ids]
    if args.only:
        wanted = set(args.only.split(","))
        cases = [c for c in cases if c.category in wanted]
    if args.limit:
        cases = cases[:args.limit]

    main_module, tools_module = _load_agent()
    judge = _make_judge(main_module, args.judge_model)
    print(f"Agent model: {main_module.GROQ_MODEL} | judge: {args.judge_model} | "
          f"{len(cases)} cases (live APIs, spends Groq quota)")

    results = []
    for i, case in enumerate(cases, 1):
        wait = seconds_to_wait(main_module.get_rate_limits(), args.min_tokens)
        if wait:
            print(f"    (pausing {wait:.0f}s for the Groq token budget)", flush=True)
            time.sleep(wait)
        print(f"[{i}/{len(cases)}] {case.id} ...", flush=True)
        results.append(run_case(case, main_module, tools_module, judge))
        # Two provider refusals in a row means the daily quota is gone: stop
        # instead of burning the remaining cases as "skipped".
        if len(results) >= 2 and all(
                r.get("skipped") and "rate limit" in r.get("error", "") for r in results[-2:]):
            print("\nStopping early: Groq's daily token limit looks exhausted. "
                  "Finish later with --ids for the remaining cases.")
            break
        if i < len(cases):
            time.sleep(args.sleep)

    summary = summarize(results)
    print_report(results, summary)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{args.label}.json"
    out.write_text(json.dumps({
        "label": args.label,
        "commit": _git_commit(),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "agent_model": main_module.GROQ_MODEL,
        "judge_model": args.judge_model,
        "summary": summary,
        "results": results,
    }, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved {out.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main_cli())
