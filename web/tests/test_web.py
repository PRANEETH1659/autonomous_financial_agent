"""Offline tests: the AI, stock data and web are all faked, so they are free."""
import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel

import agent
import app as web
import tools

client = TestClient(web.app)
FINAL = "Thought: I now know the final answer\nFinal Answer: "


def fake_ai(monkeypatch, *replies):
    llm = FakeListChatModel(responses=list(replies))
    monkeypatch.setattr(agent, "get_llm", lambda: llm)


def ask(question, **extra):
    response = client.post("/api/chat", json={"question": question, **extra})
    assert response.status_code == 200
    return [json.loads(line) for line in response.text.splitlines()]


@pytest.fixture(autouse=True)
def fake_stocks(monkeypatch):
    days = pd.date_range("2026-07-01", periods=5)
    history = pd.DataFrame({c: [10.0, 11, 12, 13, 14] for c in ("Open", "High", "Low", "Close", "Volume")}, index=days)
    history.loc[days[-1], ["Open", "High", "Low", "Close"]] = float("nan")

    def fetch(ticker, period="6mo"):
        if ticker != "TSLA":
            return {}, history.iloc[:0]
        return {"longName": "Tesla, Inc.", "currentPrice": 13.0}, history
    monkeypatch.setattr(tools, "_fetch_yf_data", fetch)


def test_bare_ticker_needs_no_ai():
    done = ask("tsla?")[-1]
    assert done["type"] == "done" and "Tesla" in done["answer"] and done["calls"] == 0
    assert done["chart"]["points"][-1][1] == 13.0  # the unfinished day is dropped


def test_agent_reports_tools_then_answers(monkeypatch):
    fake_ai(monkeypatch, "I need data\nAction: get_stock_info\nAction Input: TSLA", FINAL + "Tesla is at 13.")
    events = ask("How is Tesla doing?")
    assert [e["type"] for e in events] == ["tool", "done"]
    assert events[0]["name"] == "get_stock_info" and events[1]["answer"] == "Tesla is at 13."
    assert events[1]["calls"] == 2


def test_each_visitor_only_sees_their_own_pdf(monkeypatch):
    seen = []
    real = tools.retrieve_context
    monkeypatch.setattr(tools, "retrieve_context", lambda *a, **k: seen.append(real(*a, **k)) or seen[-1])
    look = "Look\nAction: query_uploaded_document\nAction Input: revenue"
    fake_ai(monkeypatch, look, FINAL + "a", look, FINAL + "b")
    ask("What is the revenue in my file?", document="Visitor A secret revenue is 42 crore")
    ask("What is the revenue in my file?")
    assert "42 crore" in seen[0]
    assert seen[1] == "No data stored yet."


def test_renamed_company_is_found_by_name(monkeypatch):
    monkeypatch.setattr(tools, "_search_tickers", lambda name: [
        {"symbol": "TMPV.NS", "longname": "Tata Motors Passenger Vehicles", "quoteType": "EQUITY", "exchDisp": "NSE"},
        {"symbol": "TATAFUND", "shortname": "Some fund", "quoteType": "MUTUALFUND"}])
    found = tools.find_ticker.invoke("Tata Motors")
    assert found == "Tata Motors: TMPV.NS = Tata Motors Passenger Vehicles (NSE)"
    assert "find_ticker" in tools.get_stock_summary("TATAMOTORS.NS")


def test_many_companies_are_looked_up_in_one_call(monkeypatch):
    listed = {"SpaceX": [{"symbol": "SPCX", "shortname": "SpaceX", "quoteType": "EQUITY", "exchDisp": "NASDAQ"}]}
    monkeypatch.setattr(tools, "_search_tickers", lambda name: listed.get(name, []))
    assert tools.find_ticker.invoke("SpaceX, Nobody Ltd").splitlines() == [
        "SpaceX: SPCX = SpaceX (NASDAQ)", "Nobody Ltd: no listed company found."]


def test_prompt_tells_the_ai_the_date():
    text = agent.PROMPT.format(tools="", tool_names="", chat_history="", input="", agent_scratchpad="")
    assert f"Today is {web.time.strftime('%d %B %Y')}" in text


def test_ticker_search_failure_is_not_a_crash(monkeypatch):
    def down(name):
        raise ConnectionError("down")
    monkeypatch.setattr(tools, "_search_tickers", down)
    assert "not working" in tools.find_ticker.invoke("Tata Motors")


def test_prices_show_their_currency(monkeypatch):
    monkeypatch.setattr(tools, "_fetch_yf_data", lambda *a: (
        {"longName": "Infosys", "currentPrice": 1500, "currency": "INR"}, pd.DataFrame(columns=["Open", "High", "Low", "Close"])))
    assert "Current Price: 1500 INR" in tools.get_stock_summary("INFY.NS")


def test_market_cap_is_converted_with_a_live_rate(monkeypatch):
    rates = pd.DataFrame({"Close": [89.0, 90.0]})
    empty = pd.DataFrame(columns=["Open", "High", "Low", "Close"])
    monkeypatch.setattr(tools, "_fetch_yf_data", lambda ticker, *a: ({}, rates) if ticker == "INR=X" else (
        {"longName": "TCS", "currentPrice": 2500, "marketCap": 9_000_000_000_000, "currency": "INR"}, empty))
    assert "in USD: 100,000,000,000, at 1 USD = 90.00 INR" in tools.get_stock_summary("TCS.NS")


class BrokenModel(FakeListChatModel):
    def _generate(self, *args, **kwargs):
        raise RuntimeError("Error code: 429 - quota used up")


def test_next_model_takes_over_when_one_fails(monkeypatch):
    llm = agent.ModelWithBackups(models=[
        BrokenModel(responses=["x"]), FakeListChatModel(responses=[FINAL + "Backup worked."])])
    monkeypatch.setattr(agent, "get_llm", lambda: llm)
    assert ask("How is the market?")[-1]["answer"] == "Backup worked."


def test_error_is_shown_when_every_model_fails(monkeypatch):
    monkeypatch.setattr(web.time, "sleep", lambda seconds: None)
    llm = agent.ModelWithBackups(models=[BrokenModel(responses=["x"]), BrokenModel(responses=["x"])])
    monkeypatch.setattr(agent, "get_llm", lambda: llm)
    assert "limit" in ask("How is the market?")[-1]["text"]


def test_gemini_is_first_and_groq_is_last(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "x")
    monkeypatch.setenv("GROQ_API_KEY", "x")
    monkeypatch.setattr(agent, "resolve_groq_model", lambda name, key: name)
    agent.get_llm.cache_clear()
    names = [m.model_name for m in agent.get_llm().models]
    agent.get_llm.cache_clear()
    assert names == [*agent.GEMINI_MODELS, agent.PREFERRED_GROQ_MODEL]


def test_google_limit_messages_are_understood():
    minute = Exception("Error code: 429 - Quota exceeded, quotaId: GenerateRequestsPerMinutePerProject. Please retry in 7.5s.")
    day = Exception("Error code: 429 - Quota exceeded, quotaId: GenerateRequestsPerDayPerProject. Please retry in 7.5s.")
    assert agent.per_minute_retry_delay(minute) == 8.5 and agent.per_minute_retry_delay(day) is None
    assert "daily" in agent.friendly_llm_error(day)


# The two real wrong answers this check was written for.
WRONG_1 = "Please note that SpaceX is a privately held company and does not have public stock data."
WRONG_2 = "Market Cap\n* Nestle: 256 billion USD\n* SpaceX: Private (estimated over 200 billion USD)"


@pytest.mark.parametrize("answer", [WRONG_1, WRONG_2, "* SpaceX: N/A (Private)", "SpaceX is not publicly traded."])
def test_not_listed_claims_need_a_lookup(answer):
    assert web.unchecked_claims(answer, ["Toshiba", " Tata", "Nestle"])
    assert not web.unchecked_claims(answer, ["Toshiba", " SpaceX"])


def test_ordinary_answers_are_not_rechecked():
    assert not web.unchecked_claims("Private equity firms like its private label brands. It is listed on Nasdaq.", [])


def test_unchecked_claim_makes_the_agent_look_it_up(monkeypatch):
    monkeypatch.setattr(tools, "_search_tickers", lambda name: [
        {"symbol": "SPCX", "shortname": "SpaceX", "quoteType": "EQUITY", "exchDisp": "NASDAQ"}])
    fake_ai(monkeypatch, FINAL + WRONG_1,
            "Look it up\nAction: find_ticker\nAction Input: SpaceX", FINAL + "SpaceX trades as SPCX.")
    events = ask("Tell me about SpaceX")
    assert [e["type"] for e in events] == ["step", "tool", "done"]
    assert events[-1]["answer"] == "SpaceX trades as SPCX."


def test_claim_that_stays_unchecked_gets_a_warning(monkeypatch):
    fake_ai(monkeypatch, FINAL + WRONG_1, FINAL + WRONG_1)
    assert "Please check" in ask("Tell me about SpaceX")[-1]["answer"]


def test_missing_market_cap_is_worked_out(monkeypatch):
    empty = pd.DataFrame(columns=["Open", "High", "Low", "Close"])
    monkeypatch.setattr(tools, "_fetch_yf_data", lambda *a: (
        {"longName": "X", "currentPrice": 50.0, "sharesOutstanding": 1000, "currency": "USD"}, empty))
    assert "Market Cap: 50,000 USD" in tools.get_stock_summary("X")


def test_research_gives_its_source_and_date(monkeypatch):
    monkeypatch.setattr(tools, "_search_web", lambda q:
                        "Result 1:\nTitle: T\nLink: https://example.com/a\nPublished: Jul 31, 2025\nSnippet: S\n")
    monkeypatch.setattr(tools, "scrape_website", lambda url: "Apple plans to spend more on AI this year.")
    tools.start_request(tools.RequestState())
    found = tools.process_research.invoke("Apple AI")
    assert found.startswith("Source: https://example.com/a\nPublished: Jul 31, 2025") and "spend more" in found


def test_history_reaches_the_ai_but_is_limited():
    messages = [web.Message(role="user", content=f"q{i} " + "x" * 5000) for i in range(10)]
    text = web.format_history(messages)
    assert "q9" in text and "q4 " in text and "q3 " not in text and len(text) < 5500


def failing_agent(monkeypatch, *errors):
    errors = list(errors)

    class Executor:
        def invoke(self, *args, **kwargs):
            if errors:
                raise errors.pop(0)
            return {"output": "worked"}
    monkeypatch.setattr(agent, "make_agent_executor", lambda: Executor())
    monkeypatch.setattr(web.time, "sleep", lambda seconds: None)


SHORT = Exception("429 tokens per minute (TPM). Please try again in 4.2s.")


def test_short_limit_is_retried_once(monkeypatch):
    failing_agent(monkeypatch, SHORT)
    assert [e["type"] for e in ask("Compare them")] == ["step", "done"]


def test_short_limit_twice_is_not_called_daily(monkeypatch):
    failing_agent(monkeypatch, SHORT, SHORT)
    text = ask("Compare them")[-1]["text"]
    assert "short-term" in text and "daily" not in text


def test_daily_limit_is_not_retried(monkeypatch):
    failing_agent(monkeypatch, Exception("429 tokens per day (TPD). Please try again in 7m2s."))
    events = ask("Compare them")
    assert len(events) == 1 and "daily" in events[0]["text"]


def test_unknown_errors_hide_the_details(monkeypatch):
    failing_agent(monkeypatch, RuntimeError("secret internal detail"))
    text = ask("Compare them")[-1]["text"]
    assert "secret" not in text and "Reference" in text


def test_missing_key_gives_an_error_not_a_hang(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    agent.get_llm.cache_clear()
    assert ask("Compare them")[-1]["type"] == "error"


def test_pdf_upload():
    pdf = Path(__file__).parents[2] / "tests" / "Solstice_Robotics_FY2025_Annual_Report.pdf"
    if not pdf.exists():
        pytest.skip("sample report not found")
    response = client.post("/api/document", files={"file": pdf.read_bytes()})
    assert response.status_code == 200 and "Solstice" in response.json()["text"]


def test_bad_uploads_and_questions_are_refused():
    assert client.post("/api/document", files={"file": b"not a pdf"}).status_code == 422
    assert client.post("/api/document", files={"file": b"x" * 4_000_001}).status_code == 413
    assert client.post("/api/chat", json={"question": ""}).status_code == 422
    assert client.post("/api/chat", json={"question": "x" * 1001}).status_code == 422
