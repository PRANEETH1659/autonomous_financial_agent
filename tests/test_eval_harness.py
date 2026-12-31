"""Offline tests for the eval harness's scoring logic and test-set integrity.

Nothing here calls an API: the harness keeps its scoring helpers pure so the
numbers it reports (accuracy, faithfulness, latency) can be trusted. The last
class checks the test set itself against the real PDF - a typo in an expected
value would otherwise show up as the *agent* failing.
"""
import math
import re

import pytest

import eval_harness as eh
import tools


class TestExtractNumbers:
    @pytest.mark.parametrize(
        "text, expected",
        [
            ("revenue was $842.6 million", [842.6e6]),
            ("revenue was $842.6M", [842.6e6]),
            ("revenue was 842,600,000 dollars", [842_600_000.0]),
            ("market cap of $5.0 trillion", [5.0e12]),
            ("guidance of $980 million to $1.02 billion", [980e6, 1.02e9]),
            ("gross margin of 47.8%", [47.8]),
            ("about 4,200 employees", [4200.0]),
            ("EPS of $2.14", [2.14]),
            ("no digits here", []),
            ("", []),
        ],
    )
    def test_parses_magnitudes_commas_and_percentages(self, text, expected):
        assert eh.extract_numbers(text) == pytest.approx(expected)

    def test_none_is_treated_as_empty(self):
        assert eh.extract_numbers(None) == []


class TestNumMatches:
    def test_exact_value_matches(self):
        assert eh.num_matches("Revenue was $842.6 million.", 842.6e6)

    def test_different_units_for_same_value_match(self):
        assert eh.num_matches("about $0.8426 billion", 842.6e6)

    def test_rounding_inside_tolerance_matches(self):
        assert eh.num_matches("roughly 843 million", 842.6e6)          # 0.05% off

    def test_wrong_number_does_not_match(self):
        assert not eh.num_matches("Revenue was $824.6 million.", 842.6e6)

    def test_tolerance_is_relative_and_configurable(self):
        assert not eh.num_matches("price is 105", 100)
        assert eh.num_matches("price is 105", 100, rel_tol=0.06)

    def test_any_number_in_the_answer_can_satisfy_the_check(self):
        assert eh.num_matches("In 2024 it was 685.0 and in 2025 it was 842.6 million", 842.6e6)

    def test_answer_without_numbers_never_matches(self):
        assert not eh.num_matches("I could not find that.", 12.0)

    def test_zero_expected_only_matches_zero(self):
        assert eh.num_matches("yield is 0", 0)
        assert not eh.num_matches("yield is 0.5", 0)


class TestEvaluateChecks:
    def test_each_check_kind(self):
        checks = [
            {"num": 2.14},
            {"text_all": ["warehouse", "robotics"]},
            {"text_any": ["nope", "march"]},
            {"tool_any": ["process_research", "perform_web_search"]},
        ]
        out = eh.evaluate_checks("Warehouse Robotics, EPS 2.14, March", ["perform_web_search"], checks)
        assert [c["passed"] for c in out] == [True, True, True, True]

    def test_failures_are_reported_individually(self):
        out = eh.evaluate_checks("EPS was 3.00", [], [{"num": 2.14}, {"text_all": ["EPS"]}])
        assert [c["passed"] for c in out] == [False, True]

    def test_text_checks_ignore_case(self):
        assert eh.evaluate_checks("MARCH 15", [], [{"text_all": ["march 15"]}])[0]["passed"]

    def test_no_tool_check(self):
        assert eh.evaluate_checks("x", [], [{"no_tool": True}])[0]["passed"]
        assert not eh.evaluate_checks("x", ["get_stock_info"], [{"no_tool": True}])[0]["passed"]

    def test_unknown_check_is_an_error_not_a_silent_pass(self):
        with pytest.raises(ValueError):
            eh.evaluate_checks("x", [], [{"typo_key": 1}])


class TestParseJudgeJson:
    def test_plain_json(self):
        assert eh.parse_judge_json('{"correct": true}') == {"correct": True}

    def test_json_wrapped_in_prose_and_fences(self):
        reply = 'Sure!\n```json\n{"correct": false, "faithful": null}\n```\nHope that helps.'
        assert eh.parse_judge_json(reply) == {"correct": False, "faithful": None}

    def test_nested_braces(self):
        assert eh.parse_judge_json('{"a": {"b": 1}, "correct": true}')["a"] == {"b": 1}

    def test_skips_an_unparseable_first_brace_pair(self):
        assert eh.parse_judge_json('{oops} then {"correct": true}') == {"correct": True}

    @pytest.mark.parametrize("text", ["", None, "no json at all", "{unterminated"])
    def test_returns_none_when_nothing_parses(self, text):
        assert eh.parse_judge_json(text) is None


class _FakeJudge:
    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def invoke(self, prompt):
        self.prompts.append(prompt)

        class R:
            content = self.replies.pop(0)
        return R()


class TestJudgeAnswer:
    def test_returns_normalised_verdict(self):
        judge = _FakeJudge(['{"correct": true, "faithful": false, "unsupported": ["x"], "reason": "r"}'])
        v = eh.judge_answer(judge, "q", "ref", ["obs"], "ans")
        assert v == {"correct": True, "faithful": False, "unsupported": ["x"], "reason": "r"}

    def test_retries_once_on_unparseable_reply(self):
        judge = _FakeJudge(["garbage", '{"correct": true, "faithful": true}'])
        assert eh.judge_answer(judge, "q", "ref", [], "ans")["correct"] is True
        assert len(judge.prompts) == 2

    def test_gives_up_with_none_rather_than_guessing(self):
        v = eh.judge_answer(_FakeJudge(["garbage", "still garbage"]), "q", "ref", [], "ans")
        assert v["correct"] is None and "not parseable" in v["reason"]

    def test_prompt_contains_question_reference_sources_and_answer(self):
        p = eh.build_judge_prompt("QQQ", "RRR", ["OBS1", "OBS2"], "AAA")
        for piece in ("QQQ", "RRR", "OBS1", "OBS2", "AAA"):
            assert piece in p

    def test_prompt_says_when_no_tools_were_used(self):
        assert "(no tools were used)" in eh.build_judge_prompt("q", "r", [], "a")

    def test_long_observations_are_truncated(self):
        p = eh.build_judge_prompt("q", "r", ["x" * 50_000], "a")
        assert len(p) < 50_000


class TestPercentile:
    def test_median_and_interpolation(self):
        assert eh.percentile([1, 2, 3, 4], 50) == 2.5
        assert eh.percentile([10, 20], 95) == pytest.approx(19.5)

    def test_single_value_and_empty(self):
        assert eh.percentile([7.0], 95) == 7.0
        assert math.isnan(eh.percentile([], 50))

    def test_unsorted_input(self):
        assert eh.percentile([3, 1, 2], 100) == 3


class TestRateLimitPacing:
    @pytest.mark.parametrize(
        "text, expected",
        [("59.185s", 59.185), ("1m2.5s", 62.5), ("1h40m48s", 6048.0), ("250ms", 0.25),
         ("2m", 120.0)],
    )
    def test_parses_groq_reset_strings(self, text, expected):
        assert eh.parse_reset_seconds(text) == pytest.approx(expected)

    @pytest.mark.parametrize("text", [None, "", "soon", "abc"])
    def test_unparseable_reset_is_none(self, text):
        assert eh.parse_reset_seconds(text) is None

    def test_no_wait_when_budget_is_healthy(self):
        limits = {"x-ratelimit-remaining-tokens": "6000", "x-ratelimit-reset-tokens": "30s"}
        assert eh.seconds_to_wait(limits, min_tokens=5000) == 0.0

    def test_waits_for_the_reset_when_budget_is_low(self):
        limits = {"x-ratelimit-remaining-tokens": "921", "x-ratelimit-reset-tokens": "59.185s"}
        assert eh.seconds_to_wait(limits, min_tokens=5000) == pytest.approx(60.185)

    def test_wait_is_capped(self):
        limits = {"x-ratelimit-remaining-tokens": "0", "x-ratelimit-reset-tokens": "1h"}
        assert eh.seconds_to_wait(limits, min_tokens=5000, max_wait=75) == 75

    def test_unknown_budget_means_no_wait(self):
        assert eh.seconds_to_wait({}, min_tokens=5000) == 0.0
        assert eh.seconds_to_wait({"x-ratelimit-remaining-tokens": "n/a"}, min_tokens=5000) == 0.0

    def test_low_budget_with_unknown_reset_waits_a_minute(self):
        assert eh.seconds_to_wait({"x-ratelimit-remaining-tokens": "10"}, min_tokens=5000) == 61.0


class TestInfrastructureErrors:
    @pytest.mark.parametrize("error", [
        "RateLimitError: Error code: 429 - tokens per day (TPD)",
        "APIError: {'code': 'rate_limit_exceeded'}",
    ])
    def test_provider_rate_limits_are_infrastructure(self, error):
        assert eh.is_infrastructure_error(error)

    @pytest.mark.parametrize("error", [None, "", "ValueError: bad output", "KeyError: 'x'"])
    def test_real_agent_errors_are_not(self, error):
        assert not eh.is_infrastructure_error(error)

    def test_rescore_moves_rate_limit_failures_to_skipped_and_recomputes(self, tmp_path):
        import json
        run = {"label": "x", "results": [
            {"id": "a", "category": "c", "accuracy": True, "latency_s": 1.0, "llm_calls": 2},
            {"id": "b", "category": "c", "accuracy": False, "latency_s": 1.0, "llm_calls": 1,
             "error": "RateLimitError: Error code: 429"},
            {"id": "c", "category": "c", "accuracy": False, "latency_s": 1.0, "llm_calls": 2,
             "error": "ValueError: crashed"},
        ], "summary": {}}
        path = tmp_path / "run.json"
        path.write_text(json.dumps(run), encoding="utf-8")
        eh.rescore_file(str(path))
        out = json.loads(path.read_text(encoding="utf-8"))
        assert out["results"][1]["skipped"] and not out["results"][2].get("skipped")
        assert out["summary"]["n_cases"] == 2 and out["summary"]["n_skipped"] == 1
        assert out["summary"]["accuracy"] == 0.5     # the real crash still counts against the agent


class TestCaseAccuracy:
    def test_exact_checks_are_authoritative_when_judge_does_not_gate(self):
        assert eh.case_accuracy(True, False, judge_gates=False) is True
        assert eh.case_accuracy(False, True, judge_gates=False) is False

    def test_gating_judge_must_also_agree(self):
        assert eh.case_accuracy(True, True, judge_gates=True) is True
        assert eh.case_accuracy(True, False, judge_gates=True) is False
        assert eh.case_accuracy(True, None, judge_gates=True) is False

    def test_no_checks_falls_back_to_the_judge(self):
        assert eh.case_accuracy(None, True, judge_gates=True) is True
        assert eh.case_accuracy(None, None, judge_gates=True) is False


def _r(cat, acc, faithful=None, latency=1.0, calls=2, checks=None, judge=None, **kw):
    return {"category": cat, "accuracy": acc, "faithful": faithful, "latency_s": latency,
            "llm_calls": calls, "checks_passed": checks, "judge_correct": judge, **kw}


class TestSummarize:
    def test_headline_rates_and_category_breakdown(self):
        s = eh.summarize([
            _r("document", True, True), _r("document", False, False),
            _r("research", True, None), _r("research", True, True),
        ])
        assert s["accuracy"] == 0.75 and s["accuracy_correct"] == 3 and s["n_cases"] == 4
        assert s["accuracy_by_category"]["document"] == {"passed": 1, "total": 2, "rate": 0.5}
        assert s["faithfulness"] == pytest.approx(2 / 3)     # None is excluded, not a failure
        assert s["faithfulness_n"] == 3

    def test_skipped_cases_are_excluded_from_every_denominator(self):
        s = eh.summarize([_r("document", True), {"id": "x", "category": "live_data",
                                                  "skipped": True, "error": "no data"}])
        assert s["n_cases"] == 1 and s["n_skipped"] == 1 and s["accuracy"] == 1.0

    def test_latency_stats(self):
        s = eh.summarize([_r("a", True, latency=l) for l in (1.0, 2.0, 3.0, 4.0)])
        assert s["latency_mean_s"] == 2.5 and s["latency_p50_s"] == 2.5
        assert s["latency_p95_s"] == pytest.approx(3.85)

    def test_errors_are_counted_and_still_scored(self):
        s = eh.summarize([_r("a", False, error="boom"), _r("a", True)])
        assert s["n_errors"] == 1 and s["accuracy"] == 0.5

    def test_judge_vs_check_agreement(self):
        s = eh.summarize([_r("a", True, checks=True, judge=True),
                          _r("a", True, checks=True, judge=False),
                          _r("a", True)])                    # no verdict pair -> not counted
        assert s["judge_vs_checks_n"] == 2 and s["judge_vs_checks_agreement"] == 0.5

    def test_counts_throttled_queries(self):
        s = eh.summarize([_r("a", True, rate_limit_retries=2), _r("a", True, rate_limit_retries=0),
                          _r("a", True)])
        assert s["n_throttled"] == 1

    def test_empty_input_does_not_crash(self):
        s = eh.summarize([])
        assert s["n_cases"] == 0 and math.isnan(s["accuracy"])


class TestResolveLive:
    INFO = {
        "AAPL": {"currentPrice": 200.0, "marketCap": 3.0e12, "fiftyTwoWeekHigh": 250.0},
        "MSFT": {"regularMarketPrice": 400.0, "marketCap": 3.2e12},
        "NOPE": {},
    }

    def _case(self, *specs):
        return eh.Case("c", "live_data", "q", live=list(specs))

    def test_builds_numeric_checks_from_fetched_values(self):
        checks, ref = eh.resolve_live(
            self._case({"ticker": "AAPL", "metric": "price", "tol": 0.01}), self.INFO.get)
        assert checks == [{"num": 200.0, "tol": 0.01}]
        assert "AAPL" in ref and "200" in ref

    def test_price_falls_back_to_regular_market_price(self):
        checks, _ = eh.resolve_live(
            self._case({"ticker": "MSFT", "metric": "price", "tol": 0.01}), self.INFO.get)
        assert checks[0]["num"] == 400.0

    def test_two_ticker_comparison_states_which_is_higher(self):
        _, ref = eh.resolve_live(
            self._case({"ticker": "AAPL", "metric": "market_cap", "tol": 0.05},
                       {"ticker": "MSFT", "metric": "market_cap", "tol": 0.05}), self.INFO.get)
        assert "MSFT has the higher market cap" in ref

    def test_missing_value_raises_so_the_case_is_skipped_not_scored(self):
        with pytest.raises(ValueError):
            eh.resolve_live(self._case({"ticker": "NOPE", "metric": "price", "tol": 0.01}),
                            self.INFO.get)


class TestTestSetIntegrity:
    def test_has_30_unique_cases_across_five_categories(self):
        assert len(eh.CASES) == 30
        assert len({c.id for c in eh.CASES}) == 30
        assert {c.category for c in eh.CASES} == {
            "document", "live_data", "comparison", "research", "guardrail"}

    def test_every_case_has_some_way_to_be_graded(self):
        for c in eh.CASES:
            assert c.checks or c.live or c.reference, c.id

    def test_open_ended_cases_are_judge_gated(self):
        for c in eh.CASES:
            if c.category in ("research", "comparison"):
                assert c.judge_gates, c.id

    def test_live_specs_are_well_formed(self):
        for c in eh.CASES:
            for spec in c.live:
                assert spec["metric"] in eh._METRIC_LABEL, c.id
                assert 0 < spec["tol"] < 0.2, c.id


def _normalise(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


@pytest.fixture(scope="module")
def pdf_text():
    if not eh.REPORT_PDF.exists():
        pytest.skip("Solstice fixture PDF not present")
    with open(eh.REPORT_PDF, "rb") as f:
        return _normalise(tools.parse_pdf(f))


@pytest.mark.skipif(not eh.REPORT_PDF.exists(), reason="Solstice fixture PDF not present")
class TestExpectedAnswersMatchTheRealPdf:
    """The document questions' ground truth must literally be in the PDF."""

    def test_every_document_case_has_evidence(self):
        for c in eh.CASES:
            if c.category == "document":
                assert c.evidence, c.id

    def test_evidence_snippets_appear_verbatim_in_the_pdf(self, pdf_text):
        for c in eh.CASES:
            for snippet in c.evidence:
                assert _normalise(snippet) in pdf_text, f"{c.id}: {snippet!r}"

    def test_expected_numbers_appear_in_the_pdf(self, pdf_text):
        pdf_numbers = eh.extract_numbers(pdf_text)
        for c in eh.CASES:
            if c.category != "document":
                continue
            for check in c.checks:
                if "num" in check:
                    assert any(abs(v - check["num"]) <= 1e-6 * check["num"] for v in pdf_numbers), \
                        f"{c.id}: {check['num']} not in PDF"

    def test_abstention_questions_really_are_unanswerable_from_the_pdf(self, pdf_text):
        lowered = pdf_text.lower()
        # \b: "SolsticeOS" (the product) contains the letters "ceo".
        assert "chief executive" not in lowered and not re.search(r"\bceo\b", lowered)
        assert "share price" not in lowered and "closing price" not in lowered
