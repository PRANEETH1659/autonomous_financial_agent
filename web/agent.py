"""The research agent: model choice, prompt and error handling.

Same agent as src/main.py, without Streamlit. It keeps no chat memory of its
own: the browser sends the recent messages with every question.
"""
import logging
import os
import re
from datetime import date
from functools import lru_cache

import httpx
from langchain.agents import create_react_agent
from langchain.agents.agent import AgentExecutor
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

from tools import (
    find_ticker,
    get_price_history,
    get_stock_info,
    perform_web_search,
    process_research,
    query_uploaded_document,
)

logger = logging.getLogger(__name__)

# Tried first, in this order. Flash-Lite has far bigger free limits than the
# full Flash models, and Google counts each model's limit separately.
GEMINI_MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]

# Groq is the backup.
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
                "Please try again later.")

    low = text.lower()
    if "429" in low or "rate_limit" in low:
        if "per day" in low or "perday" in low:  # Groq's wording, Google's wording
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
    if "per day" in text or "PerDay" in text or "(TPD)" in text or "(RPD)" in text:
        return None
    m = re.search(r"(?:try again|retry) in (?:(\d+)m)?(\d+(?:\.\d+)?)s", text)
    if not m:
        return 10.0
    wait = int(m.group(1) or 0) * 60 + float(m.group(2)) + 1.0
    return wait if wait <= cap else None


# Groq's remaining budget, read from the headers of the agent's own calls. It
# belongs to the API key, not to a visitor, so sharing it is correct.
_RATE_LIMITS: dict[str, str] = {}


def _capture_rate_limits(response: httpx.Response) -> None:
    _RATE_LIMITS.update(
        {k.lower(): v for k, v in response.headers.items()
         if k.lower().startswith("x-ratelimit-")}
    )


def get_rate_limits() -> dict[str, str]:
    """Latest Groq rate-limit headers seen. Empty until the first LLM call."""
    return dict(_RATE_LIMITS)


TOOLS = [
    find_ticker,
    get_stock_info,
    get_price_history,
    perform_web_search,
    process_research,
    query_uploaded_document,
]

template = """
You are an expert financial research assistant with memory of the conversation so far.
Today is {today}. What you remember is older than that: companies go public, go private,
split and change symbols. Trust the tools over your memory.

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
* Use at most 2 tool calls, then answer. Fewer is better. find_ticker does not
  count towards the 2.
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
* find_ticker — the current symbols for company names. Use it first whenever the user
  gives company names instead of symbols. Put ALL the names in ONE call. Never guess
  a symbol.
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
* If get_stock_info returns "Could not find valid stock data", call find_ticker once with the company's name, then try the symbol it gives. If that finds nothing, tell the user the ticker is invalid or the company is not publicly traded.
* If a name matches several listed companies (a group like "Tata", or a company that split), use the closest match, say which one you used, and name the others so the user can choose.
* Earlier answers in this chat can be wrong or out of date. Look up symbols and numbers again instead of repeating them.
* Never say a company is private or not listed unless find_ticker found no match for it in this conversation.
* Read the company name next to each symbol find_ticker gives. If it is only a related company, such as a subsidiary, say clearly that the company the user named was not found and that these numbers are for the related one.
* If you have no data for a company, say you could not find a stock listing for it under that name. Do not call it an invalid ticker.
* For web research, end with the source link and its published date. If it is more than 6 months older than today, or the date is unknown, say the information may be out of date.
* Always give prices and market caps with their currency. Compare sizes only with the "in USD" figure the tool gives. Never convert a currency yourself.
* Describe the numbers, but never say who a stock is suitable for, or whether to buy, sell or hold it.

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
* When the user EXPLICITLY asks to compare two or more companies, give one table with a row for each of: industry, market cap, 6-month change, P/E, dividend yield. Put one company in each column. Then write a short paragraph on what stands out. Do not add strengths or risks unless the data shows them.
* For single company queries, respond in clean concise paragraphs — no bullet points unless the user asks.
* For follow-up questions like "is it better than X" or "compare it with Y", use the previous company from chat history as the first company.

If the query is completely unrelated to finance, investing, stocks, companies, or business:
Final Answer: I can only assist with financial research, stock data, and company analysis.

Previous conversation:
{chat_history}

Question: {input}
Thought: {agent_scratchpad}
"""

PROMPT = PromptTemplate.from_template(template).partial(
    today=lambda: date.today().strftime("%d %B %Y"))


class ModelWithBackups(BaseChatModel):
    """Tries each model in order until one answers. Each has its own free
    limit, so when the first is used up the next one simply takes over."""
    models: list[BaseChatModel]

    @property
    def _llm_type(self) -> str:
        return "model-with-backups"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        for i, model in enumerate(self.models):
            try:
                return model._generate(messages, stop=stop, **kwargs)
            except Exception as error:
                if i == len(self.models) - 1:
                    raise
                logger.warning("AI model %d failed, trying the next one: %s", i + 1, str(error)[:300])


@lru_cache(maxsize=1)
def get_llm() -> BaseChatModel:
    """The AI models, best free limit first. Made once, on the first question.
    Works with a Google key, a Groq key, or both."""
    models: list[BaseChatModel] = []
    if google_key := os.environ.get("GOOGLE_API_KEY"):
        models += [
            ChatOpenAI(
                model=name,
                temperature=0,
                api_key=google_key,
                # Google accepts requests in OpenAI's format at this address.
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                max_retries=0,  # don't wait: the next model is ready
                timeout=30,
            )
            for name in GEMINI_MODELS
        ]
    if groq_key := os.environ.get("GROQ_API_KEY"):
        models.append(ChatGroq(
            model_name=resolve_groq_model(PREFERRED_GROQ_MODEL, groq_key),
            temperature=0,
            api_key=groq_key,
            max_retries=1,
            # Keeps the model's private reasoning out of the text the ReAct parser reads.
            reasoning_format="hidden",
            http_client=httpx.Client(event_hooks={"response": [_capture_rate_limits]}),
        ))
    if not models:
        raise RuntimeError("Set GOOGLE_API_KEY or GROQ_API_KEY.")
    return ModelWithBackups(models=models)


def make_agent_executor(llm=None) -> AgentExecutor:
    return AgentExecutor(
        agent=create_react_agent(llm or get_llm(), TOOLS, PROMPT),
        tools=TOOLS,
        handle_parsing_errors="Please provide a Final Answer.",
        # Each iteration is one LLM call. A normal answer takes 2-3.
        max_iterations=8,
        early_stopping_method="force",
    )
