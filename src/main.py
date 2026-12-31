import logging
import re

import httpx
import streamlit as st
from langchain_groq import ChatGroq

from tools import (
    get_stock_info,
    get_price_history,
    perform_web_search,
    process_research,
    query_uploaded_document
)

from langchain_core.prompts import PromptTemplate
from langchain.agents import create_react_agent
from langchain.agents.agent import AgentExecutor
from langchain.memory import ConversationBufferWindowMemory

logger = logging.getLogger(__name__)

# Groq retires models without notice - when a model is decommissioned the API
# starts returning 404 model_not_found and every query fails. That is what
# killed the previous llama-3.3-70b-versatile pin. Keep the name in one
# constant so the next retirement is a one-line fix, and re-check it against
# GET https://api.groq.com/openai/v1/models if that 404 ever shows up again.
#
# Model choice is tied to the agent type below and was picked empirically, not
# by size. openai/gpt-oss-120b is the bigger model but is unusable with the
# ReAct agent: it emits a *native* tool call instead of typing "Action:", and
# Groq rejects that with "Tool choice is none, but model called a tool" because
# a ReAct agent binds no tools. qwen3.x-27b follows the text protocol reliably
# (3.6 was retired; 3.8 is its successor).
# If this model is ever swapped again, re-test the agent type too.
PREFERRED_GROQ_MODEL = "qwen/qwen3.8-27b"

# Only the Qwen family has been verified against this ReAct agent, so it is the
# only family auto-selection may fall back to (see the gpt-oss note above).
_FALLBACK_MODEL_PREFIX = "qwen/qwen"


def _model_version(model_id: str) -> tuple:
    """Sort key so qwen3.10 outranks qwen3.8: compare the numbers, not the text."""
    return tuple(int(n) for n in re.findall(r"\d+", model_id))


def resolve_groq_model(preferred: str, api_key: str, timeout: float = 5.0) -> str:
    """Return `preferred` if Groq still serves it, else the newest Qwen model it
    does serve. Any failure to ask (network down, bad key) keeps `preferred`:
    guessing wrong there would be worse than the plain error the user would
    get anyway, and it must never stop the app from starting."""
    try:
        resp = httpx.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
        )
        resp.raise_for_status()
        available = [m["id"] for m in resp.json().get("data", [])]
    except Exception as e:
        logger.warning("Could not verify Groq model list (%s); keeping %s", e, preferred)
        return preferred

    if preferred in available:
        return preferred
    candidates = [m for m in available if m.startswith(_FALLBACK_MODEL_PREFIX)]
    if not candidates:
        logger.error("%s is gone and no Qwen replacement is available", preferred)
        return preferred
    chosen = max(candidates, key=_model_version)
    logger.warning("%s is no longer available; falling back to %s", preferred, chosen)
    return chosen


def friendly_llm_error(exc: Exception) -> str | None:
    """Plain-language message for LLM failures a user can't act on from the raw
    API text, or None if the error isn't one we recognise."""
    text = str(exc)
    if "model_not_found" in text or "does not exist or you do not have access" in text:
        return ("The AI model behind this app is currently unavailable. "
                "Please restart the app so it can pick a replacement, "
                "or contact the owner if this keeps happening.")
    
    low = text.lower()
    if "429" in low or "rate_limit" in low:
        if "per day" in low:
            return ("The daily AI usage limit has been reached. "
                    "Please try again later.")
        return ("The AI has hit its short-term usage limit. "
                "Please wait about a minute and ask again.")
    return None


def per_minute_retry_delay(exc: Exception, cap: float = 20.0) -> float | None:
    """Seconds to wait before retrying if `exc` is a per-minute (TPM/RPM) 429
    worth retrying automatically, else None. Daily limits and long waits
    (over `cap`) are not retried."""
    text = str(exc)
    if "429" not in text and "rate_limit" not in text.lower():
        return None
    if "per day" in text or "(TPD)" in text or "(RPD)" in text:
        return None
    m = re.search(r"try again in (?:(\d+)m)?(\d+(?:\.\d+)?)s", text)
    if not m:
        return 10.0
    wait = int(m.group(1) or 0) * 60 + float(m.group(2)) + 1.0
    return wait if wait <= cap else None


GROQ_MODEL = resolve_groq_model(PREFERRED_GROQ_MODEL, st.secrets["GROQ_API_KEY"])

# --- Live Groq quota tracking -------------------------------------------------
# Groq reports the account's remaining budget in rate-limit response headers,
# but langchain-groq surfaces only the parsed body, not the headers. Rather
# than spend a request pinging the API just to read them, an httpx response
# hook reads them off the agent's own calls - so this costs zero extra calls
# and is always as fresh as the last thing the agent did.
#
# Account-wide by nature (the quota belongs to the API key, not the visitor),
# so module-level state is the right scope here - unlike per-user chat state.
_RATE_LIMITS: dict[str, str] = {}


def _capture_rate_limits(response: httpx.Response) -> None:
    _RATE_LIMITS.update(
        {k.lower(): v for k, v in response.headers.items()
         if k.lower().startswith("x-ratelimit-")}
    )


def get_rate_limits() -> dict[str, str]:
    """Latest Groq rate-limit headers seen. Empty until the first LLM call."""
    return dict(_RATE_LIMITS)


# Kept at module level so the eval harness can attach its own response hook
# (to count 429 retries) without reaching into langchain-groq's internals.
_http_client = httpx.Client(event_hooks={"response": [_capture_rate_limits]})

llm = ChatGroq(
    model_name=GROQ_MODEL,
    temperature=0,
    api_key=st.secrets["GROQ_API_KEY"],
    max_retries=3,
    # gpt-oss is a reasoning model. Left on the default it can emit its chain of
    # thought into the message body, which the ReAct parser then reads as a
    # malformed Thought/Action block. "hidden" keeps the body to the answer only.
    reasoning_format="hidden",
    http_client=_http_client,
)

tools = [
    get_stock_info,
    get_price_history,
    perform_web_search,
    process_research,
    query_uploaded_document
]

template = """
You are an expert financial research assistant with memory of the conversation so far.

You have access to the following tools:

{tools}

Use the following format:

Question: the input question
Thought: think about what to do
Action: one of [{tool_names}]
Action Input: input to the action
Observation: result of the action
(repeat Thought/Action/Action Input/Observation if needed)

Thought: I now know the final answer
Final Answer: your response

IMPORTANT RULES:
* Use at most 2 tool calls, then answer. Fewer is better.
* Never write Action: None
* Never invent tool names.
* NEVER repeat a tool call you have already made with the same input. If the
  Observation above already contains the data, use it — do not call again.
* After an Observation gives you enough to answer, immediately write
  "Thought: I now know the final answer" then "Final Answer:". Do not call
  another tool just to double-check.
* Every response must contain either an "Action:" line or a "Final Answer:"
  line — never neither.

TOOL SELECTION (pick exactly one per step):
* get_stock_info — any question about price, valuation, market cap, P/E, EPS,
  dividends, or performance of specific companies. Batch all tickers into ONE call.
* get_price_history — how a stock moved over a past period ("vs 3 months ago",
  "up or down since January", "YTD"). Action Input is ONE ticker, then the
  period, e.g. "NVDA, 3mo". Never guess a past price from the 6-month change.
* perform_web_search — quick factual/current-events questions answerable from
  headlines (e.g. "why did Tesla drop today").
* process_research — when the user says "research", "deep dive", "analyze",
  "summarize", or wants detail beyond a headline. Never pair this with
  perform_web_search for the same question.
* query_uploaded_document — any question about an uploaded document/report/PDF.

BEHAVIOUR RULES:
* You have memory of the previous conversation — use it to resolve pronouns like "it", "they", "this company" by referring to the chat history below.
* If the user asks about a short uppercase word (e.g. TTRO, AAPL, NVDA, TEAM), always treat it as a potential stock ticker and call get_stock_info with that ticker directly.
* If the user asks about two or more companies (e.g. a comparison), call get_stock_info ONCE with all their tickers comma-separated (e.g. "TSLA, NVDA, AAPL") instead of calling it once per company.
* Never swap a product, model or company the user named for a different one you think they meant. Search for their exact wording. If the results do not mention it, say you could not find that product and ask what they meant — you may suggest a likely candidate, but do not answer about it as if it were what they asked.
* If get_stock_info returns "Could not find valid stock data", inform the user that the ticker is invalid or the company is private/not publicly traded.

EXAMPLES:
Question: Do a deep research on Nvidia's AI investments
Thought: The user asked for deep research, so I should use process_research.
Action: process_research
Action Input: Nvidia AI investments
Observation: <research passages>
Thought: I now know the final answer
Final Answer: <summary of the passages>

Question: Compare TSLA and AAPL
Thought: This is a valuation comparison, so one batched get_stock_info call covers both.
Action: get_stock_info
Action Input: TSLA, AAPL
Observation: <two summaries>
Thought: I now know the final answer
Final Answer: <comparison table>

OUTPUT FORMAT RULES:
* Only use the structured comparison format (Industry / Market Cap / Recent Performance / Key Strengths / Key Risks / Overall Comparison) when the user EXPLICITLY asks to compare two or more companies.
* For single company queries, respond in clean concise paragraphs — no bullet points unless the user asks.
* For follow-up questions like "is it better than X" or "compare it with Y", use the previous company from chat history as the first company.

If the query is completely unrelated to finance, investing, stocks, companies, or business:
Final Answer: I can only assist with financial research, stock data, and company analysis.

Previous conversation:
{chat_history}

Question: {input}
Thought: {agent_scratchpad}
"""

prompt = PromptTemplate.from_template(template)

# Keeps last 6 exchanges (3 user + 3 assistant) in memory
memory = ConversationBufferWindowMemory(
    memory_key="chat_history",
    k=6,
    return_messages=False
)

agent = create_react_agent(
    llm,
    tools,
    prompt
)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=False,
    handle_parsing_errors="Please provide a Final Answer.",
    # Each iteration is one LLM call. A normal answer takes 2-3; 8 leaves
    # headroom for a format retry while capping the worst case at roughly
    # half what 15 could burn on a runaway loop.
    max_iterations=8,
    # "generate" was accepted by the LangChain version this was written
    # against, but current versions raise ValueError("Got unsupported
    # early_stopping_method") the moment max_iterations is actually hit -
    # turning a graceful stop into a crash. "force" is the supported value:
    # it stops and returns the stop message instead of a broken run.
    early_stopping_method="force",
    memory=memory
)