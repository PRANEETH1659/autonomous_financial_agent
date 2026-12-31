"""The agent's tools: stock data, web search, research and document Q&A.

Same logic as src/tools.py, without Streamlit. The one real difference is that
nothing about a visitor is kept in a global variable: see RequestState.
"""
import logging
import os
import re
import tempfile
import threading
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup
from cachetools import TTLCache, cached
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain_core.tools import tool
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)

# Vercel's disk is read-only except for the temp folder, and yfinance saves a
# small cache file.
yf.set_tz_cache_location(os.path.join(tempfile.gettempdir(), "yfinance"))


@dataclass
class RequestState:
    """Everything that belongs to ONE question from ONE visitor. A new one is
    made for every request, so visitors can never see each other's data."""
    report: Callable[[str], None] = lambda message: None
    chunk_store: dict = field(default_factory=dict)


_state: ContextVar[RequestState] = ContextVar("request_state")


def start_request(state: RequestState) -> None:
    _state.set(state)


def _report(message: str) -> None:
    logger.info(message)
    _state.get().report(message)


TICKER_PATTERN = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")


def validate_ticker(ticker: str) -> str | None:
    """Normalizes and validates a ticker symbol string. Returns the
    normalized (uppercase) ticker, or None if the format is invalid."""
    if not ticker or not isinstance(ticker, str):
        return None
    normalized = ticker.strip().upper()
    return normalized if TICKER_PATTERN.match(normalized) else None


@cached(TTLCache(maxsize=128, ttl=300), lock=threading.Lock())
def _fetch_yf_data(ticker: str, period: str = "6mo"):
    """Fetches and caches yfinance info + history for a ticker (5 min TTL)
    so a single ticker mention doesn't hit the API twice in one turn."""
    stock = yf.Ticker(ticker)
    info = stock.info
    hist = stock.history(period=period)
    return info, hist


def get_stock_history(ticker: str, period: str = "6mo") -> pd.DataFrame | None:
    """Returns a closing-price history DataFrame for charting, or None if
    the ticker is invalid or has no data."""
    normalized = validate_ticker(ticker)
    if not normalized:
        return None
    try:
        _, hist = _fetch_yf_data(normalized, period)
        return hist if not hist.empty else None
    except Exception as e:
        logger.warning("Failed to fetch history for %s: %s", normalized, e)
        return None


def _format_number(value, suffix: str = "") -> str:
    if isinstance(value, (int, float)):
        return f"{value:,.2f}{suffix}" if isinstance(value, float) else f"{value:,}{suffix}"
    return "N/A"


# Some exchanges quote prices in hundredths of their currency (pence, cents).
_SMALL_UNITS = {"GBp": "GBP", "ZAc": "ZAR", "ILA": "ILS"}


def _in_usd(market_cap, currency: str) -> str:
    """The market cap in US dollars at Yahoo's latest exchange rate. Worked out
    here because the AI would use an old rate from memory."""
    if currency == "USD" or not isinstance(market_cap, (int, float)):
        return ""
    try:
        _, rates = _fetch_yf_data(f"{currency}=X")  # how much 1 USD buys
        rate = float(rates["Close"].dropna().iloc[-1])
        return f" (in USD: {market_cap / rate:,.0f}, at 1 USD = {rate:.2f} {currency})"
    except Exception as e:
        logger.warning("No exchange rate for %s: %s", currency, e)
        return " (in USD: not available)"


def _get_stock_info_for_one(ticker: str) -> str:
    normalized = validate_ticker(ticker)
    if not normalized:
        return f"Could not find valid stock data: '{ticker}' is not a ticker symbol. Call find_ticker with the company's name."

    try:
        info, hist = _fetch_yf_data(normalized)
    except Exception as e:
        logger.warning("yfinance fetch failed for %s: %s", normalized, e)
        return f"Error fetching stock info for {normalized}: {e}"

    current_price = info.get('currentPrice') or info.get('regularMarketPrice')
    company_name = info.get('longName')

    if not company_name and current_price is None:
        return f"Could not find valid stock data for '{normalized}'. If this is a company the user named, call find_ticker with its name: the symbol may have changed."

    # Indian stocks are in rupees, so a price without its currency misleads.
    currency = info.get('currency') or 'currency unknown'
    cap_currency = _SMALL_UNITS.get(currency, currency)
    sector = info.get('sector', 'N/A')
    industry = info.get('industry', 'N/A')
    market_cap = info.get('marketCap')
    shares = info.get('sharesOutstanding')
    # Yahoo sometimes leaves the market cap out. It is price x shares, but only
    # when the price is in the main unit (not pence or cents).
    if not market_cap and shares and current_price and currency == cap_currency:
        market_cap = int(shares * current_price)
    market_cap_display = _format_number(market_cap)
    trailing_pe = _format_number(info.get('trailingPE'))
    forward_pe = _format_number(info.get('forwardPE'))
    eps = _format_number(info.get('trailingEps'))
    dividend_yield = info.get('dividendYield')
    dividend_display = f"{dividend_yield:.2f}%" if isinstance(dividend_yield, (int, float)) else "N/A"
    beta = _format_number(info.get('beta'))
    week_52_low = _format_number(info.get('fiftyTwoWeekLow'))
    week_52_high = _format_number(info.get('fiftyTwoWeekHigh'))
    avg_volume = _format_number(info.get('averageVolume'))

    # During market hours yfinance appends a partial row for the in-progress
    # session: Volume is populated but OHLC is still NaN. `hist` is therefore
    # not empty, so the guard below passes and iloc[-1] reads those NaNs -
    # surfacing as "Open: nan ... 6-month change: nan%" both to the user and,
    # worse, to the LLM as tool output it then reasons from. So they are
    # dropped first.
    hist = hist.dropna(subset=['Open', 'Close', 'High', 'Low'])

    if not hist.empty:
        last_day_data = hist.iloc[-1]
        last_open = f"{last_day_data['Open']:.2f}"
        last_close = f"{last_day_data['Close']:.2f}"
        last_high = f"{last_day_data['High']:.2f}"
        last_low = f"{last_day_data['Low']:.2f}"

        period_change = (
            (hist['Close'].iloc[-1] - hist['Close'].iloc[0])
            / hist['Close'].iloc[0] * 100
        )
        period_summary = f"6-month change: {period_change:.2f}%"
    else:
        last_open, last_close, last_high, last_low = 'N/A', 'N/A', 'N/A', 'N/A'
        period_summary = "No historical price data available."

    summary = (
        f"Company: {company_name or normalized} ({normalized})\n"
        f"Sector: {sector}, Industry: {industry}\n"
        f"Market Cap: {market_cap_display} {cap_currency}{_in_usd(market_cap, cap_currency)}\n"
        f"Current Price: {current_price if current_price is not None else 'N/A'} {currency}\n"
        f"Valuation: Trailing P/E {trailing_pe}, Forward P/E {forward_pe}, EPS {eps}, Beta {beta}\n"
        f"Dividend Yield: {dividend_display}\n"
        f"52-Week Range: {week_52_low} - {week_52_high}\n"
        f"Average Volume: {avg_volume}\n"
        f"Last Trading Day (Open: {last_open}, Close: {last_close}, "
        f"High: {last_high}, Low: {last_low})\n"
        f"{period_summary}"
    )

    return summary


def get_stock_summary(ticker: str) -> str:
    """Public single-ticker summary, used by the UI's zero-LLM fast path."""
    return _get_stock_info_for_one(ticker)


@tool
def get_stock_info(tickers: str) -> str:
    """Fetches current price, valuation metrics, and recent performance for
    one or more stock tickers. Pass a single ticker (e.g. 'AAPL') or, when
    comparing companies, ALL tickers comma-separated in one call
    (e.g. 'TSLA, NVDA, AAPL') instead of calling this tool once per company.
    Returns one summary per ticker."""
    # Dedupe while preserving order: the agent sometimes re-issues a ticker
    # twice in one call after a format retry, and each duplicate would
    # otherwise cost a redundant yfinance round-trip.
    seen = set()
    ticker_list = []
    for t in tickers.split(","):
        t = t.strip()
        if t and t.upper() not in seen:
            seen.add(t.upper())
            ticker_list.append(t)

    if not ticker_list:
        return f"Could not find valid stock data: '{tickers}' is not a valid ticker symbol format."

    return "\n---\n".join(_get_stock_info_for_one(t) for t in ticker_list)


@cached(TTLCache(maxsize=256, ttl=3600), lock=threading.Lock())
def _search_tickers(company: str) -> list[dict]:
    """Yahoo Finance's own symbol search (cached for an hour)."""
    return yf.Search(company, max_results=6, news_count=0, timeout=10).quotes


def _describe_matches(company: str) -> str:
    try:
        matches = _search_tickers(company)
    except Exception as e:
        logger.warning("Ticker search failed for %s: %s", company, e)
        return "the ticker search is not working right now. Say you could not look it up."
    listed = [
        f"{m['symbol']} = {m.get('longname') or m.get('shortname') or 'unknown name'} ({m.get('exchDisp', 'unknown exchange')})"
        for m in matches if m.get("symbol") and m.get("quoteType") == "EQUITY"
    ]
    return "; ".join(listed) or "no listed company found."


@tool
def find_ticker(companies: str) -> str:
    """Finds current ticker symbols for company names, and shows whether a
    company is listed at all. Pass ALL the names comma-separated in one call
    (e.g. 'Tata Motors, SpaceX, Nestle')."""
    names = [n.strip().strip("'\"") for n in companies.split(",")]
    names = list(dict.fromkeys(n for n in names if n))[:8]
    if not names:
        return "Give at least one company name."
    return "\n".join(f"{name}: {_describe_matches(name)}" for name in names)


_HISTORY_PERIODS = {"1mo", "3mo", "6mo", "1y", "2y", "5y", "ytd"}


def summarize_price_history(ticker: str, period: str = "3mo") -> str:
    """Compact, LLM-friendly price-history summary for one ticker: start and
    end close, % change, high/low, and ~6 evenly spaced closes. Kept small on
    purpose - the free Groq tier allows only 8k tokens/minute."""
    normalized = validate_ticker(ticker)
    if not normalized:
        return f"Could not find valid stock data: '{ticker}' is not a valid ticker symbol format."
    period = (period or "3mo").strip().lower()
    if period not in _HISTORY_PERIODS:
        return f"Unsupported period '{period}'. Use one of: {', '.join(sorted(_HISTORY_PERIODS))}."

    try:
        hist = yf.Ticker(normalized).history(period=period)
    except Exception as e:
        logger.warning("yfinance history failed for %s: %s", normalized, e)
        return f"Error fetching price history for {normalized}: {e}"

    # Drop the partial in-progress row (NaN OHLC) - see _get_stock_info_for_one.
    hist = hist.dropna(subset=["Close"])
    if hist.empty:
        return f"No price history found for '{normalized}' over {period}."

    closes = hist["Close"]
    first, last = closes.iloc[0], closes.iloc[-1]
    change = (last - first) / first * 100
    direction = "INCREASED" if change > 0 else "DECREASED" if change < 0 else "UNCHANGED"
    step = max(1, len(closes) // 6)
    samples = ", ".join(
        f"{d.strftime('%Y-%m-%d')}: {c:.2f}"
        for d, c in list(closes.items())[::step]
    )
    return (
        f"{normalized} price history over {period}:\n"
        f"Start ({closes.index[0].strftime('%Y-%m-%d')}): {first:.2f}\n"
        f"Latest ({closes.index[-1].strftime('%Y-%m-%d')}): {last:.2f}\n"
        f"Change: {change:+.2f}% ({direction})\n"
        f"Period high: {closes.max():.2f} ({closes.idxmax().strftime('%Y-%m-%d')}), "
        f"low: {closes.min():.2f} ({closes.idxmin().strftime('%Y-%m-%d')})\n"
        f"Sampled closes: {samples}"
    )


@tool
def get_price_history(query: str) -> str:
    """Price history and trend for ONE ticker over a past period: start vs latest
    close, % change, high/low. Use for 'how has X moved', 'compared to 3 months
    ago', 'up or down since...'. Input: 'TICKER, period' e.g. 'NVDA, 3mo';
    period is one of 1mo, 3mo, 6mo, 1y, 2y, 5y, ytd (default 3mo). Does NOT
    explain why the price moved."""
    ticker, _, period = query.partition(",")
    return summarize_price_history(ticker, period or "3mo")


class SearchError(Exception):
    """Raised when a web search fails. Raised rather than returned as a string
    so the cache does not keep the failure - a cached error would keep a
    transient Serper outage 'sticky' for the full 10-minute TTL."""


@cached(TTLCache(maxsize=128, ttl=600), lock=threading.Lock())
def _search_web(query: str) -> str:
    """Cached Serper lookup (10 min TTL). Shared by perform_web_search and
    process_research so an escalation from one to the other on the same
    query doesn't pay for a second identical API round-trip."""
    try:
        serper_api_key = os.environ.get("SERPER_API_KEY")

        if not serper_api_key:
            raise SearchError("Error: SERPER_API_KEY is not set.")

        search = GoogleSerperAPIWrapper(serper_api_key=serper_api_key)
        results = search.results(query)

        formatted_results = []
        if 'organic' in results:
            for i, res in enumerate(results['organic'][:3]):  # Top 3 results
                title = res.get('title', 'No Title')
                link = res.get('link', 'No Link')
                snippet = res.get('snippet', 'No Snippet')
                published = res.get('date', 'unknown')
                formatted_results.append(
                    f"Result {i+1}:\nTitle: {title}\nLink: {link}\nPublished: {published}\nSnippet: {snippet}\n"
                )

        if not formatted_results:
            return f"No search results found for '{query}'."

        return "\n".join(formatted_results)

    except requests.exceptions.RequestException as e:
        logger.warning("Web search network error for '%s': %s", query, e)
        raise SearchError(
            f"Error performing web search for '{query}': network issue, please try again."
        ) from e
    except SearchError:
        raise
    except Exception as e:
        logger.exception("Unexpected error performing web search for '%s'", query)
        raise SearchError(f"Error performing web search for '{query}': {e}") from e


@tool
def perform_web_search(query: str) -> str:
    """Answers questions using a quick web search of headlines and snippets.
    Best for simple, factual, current-events questions (e.g. 'why did Tesla
    stock drop today'). If the user asks for deep research, analysis, or a
    detailed summary of a topic, use process_research instead - do NOT call
    both tools for the same question."""
    try:
        return _search_web(query)
    except SearchError as e:
        return str(e)


FIRECRAWL_SCRAPE_URL = "https://api.firecrawl.dev/v2/scrape"


def _scrape_with_firecrawl(url: str, api_key: str, timeout: int) -> str | None:
    """Single Firecrawl scrape attempt. Returns markdown content, or None on
    any failure (network error, non-200, empty content) so the caller can
    retry or fall back."""
    try:
        response = requests.post(
            FIRECRAWL_SCRAPE_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            json={"url": url, "formats": ["markdown"], "timeout": timeout * 1000},
            timeout=timeout + 15,
        )
    except requests.exceptions.RequestException as e:
        logger.warning("Firecrawl request failed for %s: %s", url, e)
        return None

    if response.status_code != 200:
        logger.warning("Firecrawl returned HTTP %d for %s", response.status_code, url)
        return None

    # A 200 doesn't guarantee JSON - a proxy or CDN error page would make
    # .json() raise, which previously escaped this function and crashed the
    # whole research pipeline instead of falling back to the bs4 scraper.
    try:
        payload = response.json()
    except ValueError:
        logger.warning("Firecrawl returned non-JSON body for %s", url)
        return None

    if not isinstance(payload, dict):
        logger.warning("Firecrawl returned unexpected JSON shape for %s", url)
        return None

    data = payload.get("data")
    if not isinstance(data, dict):
        return None

    markdown = data.get("markdown")
    return markdown or None


def _scrape_with_bs4(url: str, retries: int, timeout: int) -> str:
    """Fallback scraper: raw HTML fetch + <p> tag extraction. Used when
    Firecrawl has no key configured, or fails after its retries."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/114.0 Safari/537.36"
        )
    }

    attempts = retries + 1
    for attempt in range(1, attempts + 1):
        try:
            response = requests.get(url, headers=headers, timeout=timeout)

            if response.status_code != 200:
                return f"Failed to retrieve the webpage. Status code {response.status_code}"

            soup = BeautifulSoup(response.text, "html.parser")
            paragraphs = soup.find_all("p")
            page_text = "\n".join([p.get_text() for p in paragraphs])

            return page_text if page_text else "No content found on this page."

        except requests.exceptions.RequestException as e:
            logger.warning("bs4 scrape attempt %d/%d failed for %s: %s", attempt, attempts, url, e)
            if attempt == attempts:
                return f"Error during scraping: {e}"
        except Exception as e:
            logger.exception("Unexpected error scraping %s", url)
            return f"Error during scraping: {e}"

    # Defensive: every path above returns, but an implicit None here would
    # crash process_research's `scraped.startswith(...)` check.
    return f"Error during scraping: {url} could not be retrieved."


def scrape_website(url: str, retries: int = 1, timeout: int = 10) -> str:
    """Scrapes clean page content via Firecrawl (handles JS-rendered pages),
    retrying once on failure, then falls back to a raw HTML/<p>-tag scrape
    if Firecrawl has no API key configured or keeps failing."""
    firecrawl_api_key = os.environ.get("FIRECRAWL_API_KEY")

    if firecrawl_api_key:
        attempts = retries + 1
        for attempt in range(1, attempts + 1):
            markdown = _scrape_with_firecrawl(url, firecrawl_api_key, timeout)
            if markdown:
                return markdown
            logger.warning("Firecrawl scrape attempt %d/%d failed for %s", attempt, attempts, url)
        logger.warning("Firecrawl exhausted retries for %s, falling back to raw HTML scrape", url)
    else:
        logger.info("FIRECRAWL_API_KEY not set, using fallback scraper for %s", url)

    return _scrape_with_bs4(url, retries, timeout)


def chunk_text(text: str):
    """Splits long text into overlapping chunks for processing."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        length_function=len,
        is_separator_regex=False,
    )

    chunks = text_splitter.create_documents([text])
    return [chunk.page_content for chunk in chunks]


def _tokenize(text: str) -> list[str]:
    """Lowercase word-tokenizer for BM25. BM25Okapi scores token lists, not
    raw strings, so both stored chunks and queries must go through this."""
    return re.findall(r"\w+", text.lower())


def store_in_vector_db(chunks: list, collection_name: str = "financial_research"):
    """
    Takes text chunks and builds a BM25 index for keyword search.
    Replaces the old ChromaDB + HuggingFace embeddings implementation.
    """
    try:
        if not chunks:
            return None

        # Keep only chunks that produce at least one token. BM25Okapi divides
        # by the corpus's average document length, so a corpus where every
        # chunk tokenizes to nothing (e.g. a PDF page of only punctuation)
        # raises ZeroDivisionError. Filtering keeps `chunks` and the BM25
        # index index-aligned, which retrieve_context relies on.
        tokenized = [(c, _tokenize(c)) for c in chunks]
        usable = [(c, toks) for c, toks in tokenized if toks]

        if not usable:
            logger.warning(
                "No searchable text in %d chunk(s) for collection '%s'",
                len(chunks), collection_name,
            )
            return None

        kept_chunks = [c for c, _ in usable]
        bm25 = BM25Okapi([toks for _, toks in usable])

        _state.get().chunk_store[collection_name] = {
            "chunks": kept_chunks,
            "bm25": bm25,
        }
        return _state.get().chunk_store[collection_name]

    except Exception:
        logger.exception("Error storing in Vector DB")
        return None


def retrieve_context(query: str, k: int = 2, collection_name: str = "financial_research"):
    """
    Takes a query, scores it against the stored BM25 index, and returns the
    top-k most relevant chunks as a formatted string.
    """
    try:
        store = _state.get().chunk_store.get(collection_name)
        if not store:
            return "No data stored yet."

        scores = store["bm25"].get_scores(_tokenize(query))

        k = min(k, len(store["chunks"]))
        top_idx = np.argsort(scores)[-k:][::-1]

        context = "\n---\n".join([store["chunks"][i] for i in top_idx])
        return context

    except Exception as e:
        return f"Error retrieving context: {e}"


def parse_pdf(file) -> str:
    """Extracts text from a PDF (a file-like object, e.g. an
    uploaded file). Returns the concatenated text of all pages, or an empty
    string if extraction fails or the PDF has no extractable text (e.g. it's
    a scanned image with no selectable text layer)."""
    try:
        reader = PdfReader(file)
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages).strip()
    except Exception:
        logger.exception("Failed to parse uploaded PDF")
        return ""


@tool
def query_uploaded_document(question: str) -> str:
    """Answers questions about a PDF the user has uploaded (e.g. an earnings
    report or 10-K). Only use this when the user's question refers to an
    uploaded document, report, or file. Returns the most relevant excerpt(s),
    or a message saying no document has been uploaded yet."""
    return retrieve_context(question, k=4, collection_name="uploaded_document")


@tool
def process_research(query: str):
    """Runs deep research on a topic: searches the web, scrapes the best
    source's full article text, and returns the most relevant passages.
    Use this - NOT perform_web_search - whenever the user asks to 'research',
    'deep dive', 'analyze', 'summarize', or wants detail beyond a headline.
    Returns enough context to answer in one call; do not call it twice for
    the same question."""

    # 1. Search
    _report(f"🔎 Searching the web for: {query}")
    try:
        search_results = _search_web(query)
    except SearchError as e:
        _report("⚠️ Search failed")
        return str(e)
    _report("✅ Search completed")

    # 2. Scrape
    links = re.findall(r'Link:\s*(https?://\S+)\nPublished: (.*)', search_results)

    if not links:
        return "No links found to research."

    raw_text = None
    for link, published in links:
        _report(f"🌐 Scraping: {link}")
        scraped = scrape_website(link)
        if not scraped.startswith("Failed to retrieve") and not scraped.startswith("Error"):
            raw_text = scraped
            break

    if not raw_text:
        return "All Links are getting blocked. Try New URL..."

    _report(f"✅ Scraped {len(raw_text)} characters")

    # 3. Chunk
    chunks = chunk_text(raw_text)
    _report(f"✂️ Created {len(chunks)} chunks")

    # 4. Store (BM25)
    store_in_vector_db(chunks)
    _report("📊 Indexed chunks for relevance ranking")

    # 5. Retrieve
    # k=4 (not 2) and a 2000-char cap (not 500): the old limits returned so
    # little context that the agent often had to make another tool call to
    # answer, costing more LLM calls than the larger observation does.
    context = retrieve_context(query, k=4)
    _report("✅ Context retrieved")

    return f"Source: {link}\nPublished: {published}\n\n{context[:2000]}"
