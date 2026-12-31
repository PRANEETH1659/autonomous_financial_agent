"""Edge cases for ticker parsing that the main suites don't pin down: tickers
embedded in real sentences (punctuation, $-prefix, share classes), and the
known limits of the free-text scanner. Some of these are characterization tests
- they document what the code does today, including a limitation - so that a
change in behaviour is a deliberate decision, not a surprise.
"""
import pandas as pd
import pytest

import app
import tools


@pytest.fixture
def every_candidate_is_real(monkeypatch):
    """Any candidate that passes format validation 'has' price history, and the
    candidates actually looked up are recorded."""
    looked_up = []

    def fake_history(ticker, period="1mo"):
        looked_up.append(ticker)
        return pd.DataFrame({"Close": [1.0, 2.0]})

    monkeypatch.setattr(app, "get_stock_history", fake_history)
    return looked_up


class TestFindTickerInSentences:
    @pytest.mark.parametrize(
        "sentence, expected",
        [
            ("Is NVDA overvalued right now?", "NVDA"),
            ("Thoughts on (AAPL), given the recent news?", "AAPL"),
            ("TSLA, NVDA and AAPL are my picks", "TSLA"),       # first one wins
            ("Should I buy $TSLA before earnings", "TSLA"),      # $-prefix still found
            ("How is BRK.B doing this year?", "BRK.B"),          # share class
            ("price of MSFT.", "MSFT"),                           # trailing full stop
        ],
    )
    def test_finds_the_ticker_in_a_natural_sentence(self, every_candidate_is_real, sentence, expected):
        assert app.find_ticker_in_text(sentence) == expected

    def test_stopwords_before_the_ticker_are_skipped(self, every_candidate_is_real):
        assert app.find_ticker_in_text("The CEO and CFO of NVDA discussed AI and EPS") == "NVDA"
        assert every_candidate_is_real == ["NVDA"]      # stopwords cost no lookups

    def test_company_names_in_lowercase_are_not_tickers(self, every_candidate_is_real):
        assert app.find_ticker_in_text("tell me about apple and tesla") is None
        assert every_candidate_is_real == []

    def test_capitalised_words_are_not_matched_only_all_caps_ones(self, every_candidate_is_real):
        assert app.find_ticker_in_text("Apple and Microsoft are large companies") is None

    def test_single_letter_tickers_are_not_found_in_free_text(self, every_candidate_is_real):
        # Known limitation: the candidate pattern needs 2-6 capitals, so Ford
        # ("F") and AT&T ("T") in running text are invisible. The agent's own
        # tool calls and the bare-ticker fast path do handle them.
        assert app.find_ticker_in_text("Compare F and T dividends") is None

    def test_candidate_without_history_is_skipped_for_the_next_one(self, monkeypatch):
        monkeypatch.setattr(
            app, "get_stock_history",
            lambda t, period="1mo": pd.DataFrame({"Close": [1.0]}) if t == "REAL" else None)
        assert app.find_ticker_in_text("FAKE then REAL") == "REAL"

    def test_empty_text(self, every_candidate_is_real):
        assert app.find_ticker_in_text("") is None


class TestBareTickerFastPathEdges:
    @pytest.fixture(autouse=True)
    def _summary(self, monkeypatch):
        self.calls = []
        monkeypatch.setattr(app, "get_stock_summary",
                            lambda t: self.calls.append(t) or f"Company: {t}")

    @pytest.mark.parametrize("message", ["", "   ", "?", "??", "$TSLA", "TSLA!", "TSLA stock",
                                         "TSLA NVDA", "1234", "TS LA"])
    def test_non_ticker_messages_never_reach_the_data_fetch(self, message):
        assert app.try_bare_ticker_fast_path(message) is None
        assert self.calls == []

    def test_mixed_case_is_normalised(self):
        assert app.try_bare_ticker_fast_path("TsLa") == ("Company: TSLA", "TSLA")

    def test_one_letter_symbols_take_the_fast_path(self):
        # Ford / AT&T style one-letter tickers are valid bare messages.
        assert app.try_bare_ticker_fast_path("f") == ("Company: F", "F")

    def test_hyphenated_share_class_is_not_a_fast_path(self):
        # BARE_TICKER_PATTERN only allows a dot suffix, so "brk-b" goes to the agent.
        assert app.try_bare_ticker_fast_path("brk-b") is None


class TestGetStockInfoTickerListParsing:
    @pytest.fixture(autouse=True)
    def _one(self, monkeypatch):
        self.seen = []
        monkeypatch.setattr(tools, "_get_stock_info_for_one",
                            lambda t: self.seen.append(t) or f"<{t}>")

    def test_blank_entries_between_commas_are_ignored(self):
        assert tools.get_stock_info.invoke({"tickers": "TSLA, , ,NVDA,"}) == "<TSLA>\n---\n<NVDA>"

    def test_dedupe_is_case_insensitive_and_keeps_first_spelling(self):
        tools.get_stock_info.invoke({"tickers": "tsla, TSLA, Tsla, aapl"})
        assert self.seen == ["tsla", "aapl"]

    def test_only_commas_is_reported_as_invalid(self):
        out = tools.get_stock_info.invoke({"tickers": " , ,, "})
        assert out.startswith("Could not find valid stock data")
        assert self.seen == []

    def test_order_of_requested_tickers_is_preserved(self):
        tools.get_stock_info.invoke({"tickers": "NVDA, AAPL, TSLA"})
        assert self.seen == ["NVDA", "AAPL", "TSLA"]


class TestValidateTickerExtras:
    @pytest.mark.parametrize("raw, expected", [("BRK.B", "BRK.B"), ("rds-a", "RDS-A"), ("\tmsft\n", "MSFT")])
    def test_normalises_whitespace_and_case(self, raw, expected):
        assert tools.validate_ticker(raw) == expected

    @pytest.mark.parametrize("raw", ["AAPL,TSLA", "AAPL TSLA", ".AAPL", "-AAPL", "AAPL\nTSLA", "A.A.A!"])
    def test_rejects_lists_and_leading_punctuation(self, raw):
        assert tools.validate_ticker(raw) is None
