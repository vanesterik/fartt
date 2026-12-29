import pytest

from fartt.journal import SIGNALS
from fartt.procedure import (
    CHECKIN_SECTIONS,
    CHECKIN_STEPS,
    HORIZON,
    REPORT_SECTIONS,
    STEPS,
    TOOL_SIGNALS,
    analysis_prompt,
    checkin_prompt,
    checkin_tools,
    procedure_tools,
)

PROMPT = analysis_prompt("ASML.AS")

STEP_NAMES = [
    "Market context",
    "Sector selection",
    "Screening",
    "Fundamental analysis",
    "Technical analysis",
    "Trade plan and risk",
    "Execution",
    "Monitoring and review",
]


def step_text(number: int, prompt: str = PROMPT) -> str:
    """The prompt's text for step `number`, up to the next heading."""
    start = prompt.index(f"Step {number}:")
    end = prompt.index("\n#", start)
    return prompt[start:end]


def section(name: str) -> str:
    """The prompt's text under the heading `name`, up to the next one."""
    start = PROMPT.index(f"## {name}")
    end = PROMPT.find("\n## ", start)
    return PROMPT[start:] if end == -1 else PROMPT[start:end]


def test_the_steps_are_the_prds_eight_in_order() -> None:
    assert [step.number for step in STEPS] == list(range(1, 9))
    assert [step.name for step in STEPS][4] == "Technical analysis (timing)"
    positions = [
        PROMPT.index(f"Step {i}: {name}") for i, name in enumerate(STEP_NAMES, 1)
    ]
    assert positions == sorted(positions)


def test_the_prompt_is_about_the_ticker() -> None:
    assert "ASML.AS" in PROMPT


def test_steps_without_tools_are_reported_as_skipped_with_their_epic() -> None:
    # @AC1
    for number, epic in [(3, "G"), (4, "G")]:
        assert f"skipped: no tool yet (epic {epic})" in step_text(number)
    for number in (1, 2, 5, 6, 7, 8):
        assert "skipped: no tool yet" not in step_text(number)
    assert "epic F" not in PROMPT
    assert "epic H" not in PROMPT


def test_step_5_names_the_technical_tools_trend_first() -> None:
    text = step_text(5)
    tools = ["get_trend", "get_indicators", "get_support_resistance", "get_candles"]
    positions = [text.index(tool) for tool in tools]
    assert positions == sorted(positions)


def test_step_6_reads_the_portfolio_then_plans_the_trade() -> None:
    # @AC1
    assert STEPS[5].tools == ("get_portfolio", "plan_trade")
    assert STEPS[5].epic is None
    text = step_text(6)
    assert text.index("`get_portfolio()`") < text.index('`plan_trade(ticker="ASML.AS"')


def test_step_6_says_where_entry_stop_and_target_come_from() -> None:
    # @AC2
    text = step_text(6)
    assert "never from your own idea of prices" in text
    assert "entry at the top of the nearest support zone" in text
    assert "stop below that zone's low" in text
    assert "target at the low of the next resistance zone above the entry" in text
    assert "`valid_for` 5" in text


def test_step_6_allows_one_adjustment_within_the_evidence() -> None:
    # @AC2
    text = step_text(6)
    assert "adjust once within the evidence" in text
    assert "never only to make the numbers pass" in text
    assert "evidence against a buy" in text


def test_step_6_says_what_to_do_without_room_in_the_portfolio() -> None:
    # @AC2
    text = step_text(6)
    for field in ("`kill_switch.tripped`", "`limits.room`", "`totals.free_cash`"):
        assert field in text
    assert "carry on with the analysis" in text
    assert "step 8 records nothing for a buy" in text


def test_step_6_reports_the_plan_or_the_refusal() -> None:
    # @AC2
    text = step_text(6)
    assert "reward-to-risk after costs" in text
    assert "the limit that set the size" in text
    assert "the refusal and its reason" in text


def test_step_7_is_the_quote_and_a_paper_limit_order() -> None:
    # @AC1
    assert STEPS[6].tools == ("get_quote", "get_risk_config")
    text = step_text(7)
    assert text.index('`get_quote(ticker="ASML.AS")`') < text.index(
        "`get_risk_config()`"
    )
    assert "paper limit order at the plan's entry" in text
    assert "No real order is placed" in text
    assert "`slippage_per_leg`" in text


def test_the_analysis_starts_with_the_tickers_earlier_calls() -> None:
    assert PROMPT.index('get_decisions(ticker="ASML.AS")') < PROMPT.index("Step 1:")


def test_step_8_ends_with_record_decision() -> None:
    assert "record_decision" in step_text(8)


def test_the_decision_rules_are_stated() -> None:
    assert "Evidence first, view last" in PROMPT
    assert "No `buy` while the weekly trend" in PROMPT
    assert "`weekly.direction`) is `down`" in PROMPT
    assert "never scored or summed" in PROMPT
    assert "When in doubt, `pass`" in PROMPT
    assert "name what speaks against it" in PROMPT
    assert "evidence pointing down" in PROMPT
    assert "mixed evidence" in PROMPT
    assert '"no plan fits"' in PROMPT
    assert f"horizon={HORIZON}" in PROMPT
    assert HORIZON == 20
    assert "`for` or `against`" in PROMPT


def test_every_journal_signal_is_named_and_mapped_to_a_tool() -> None:
    # @AC2 @AC3
    mapped = {name for names in TOOL_SIGNALS.values() for name in names}
    assert mapped == set(SIGNALS)
    assert TOOL_SIGNALS["get_market_regime"] == ("market_regime",)
    assert TOOL_SIGNALS["get_sector_strength"] == ()
    for name in mapped:
        assert f"`{name}`" in PROMPT


def test_an_unjudged_weekly_trend_is_said_in_the_reasoning() -> None:
    assert "`weekly` is null" in PROMPT


def test_an_open_call_or_stale_data_means_no_new_call() -> None:
    assert "still open" in PROMPT
    assert "`is_current: false`" in PROMPT
    assert PROMPT.count("don't record a call") >= 2


def test_skipped_steps_are_not_filled_in_from_elsewhere() -> None:
    assert "own knowledge" in PROMPT


def test_the_three_kinds_of_pass_are_named() -> None:
    # @AC3
    rules = PROMPT[PROMPT.index("## Decision rules") : PROMPT.index("## Recording")]
    assert "three kinds" in rules
    assert "evidence pointing down" in rules
    assert "mixed evidence" in rules
    assert '"no plan fits"' in rules
    assert "the limit and the value" in rules


def test_a_buy_without_room_in_the_portfolio_is_not_recorded() -> None:
    # @AC3
    rules = PROMPT[PROMPT.index("## Decision rules") : PROMPT.index("## Recording")]
    assert "no room in the portfolio" in rules
    assert "record nothing" in rules
    assert "which limit" in rules


def test_a_buy_is_recorded_with_its_plan() -> None:
    recording = PROMPT[PROMPT.index("## Recording") : PROMPT.index("## Report")]
    assert "`plan`" in recording
    assert "that `plan_trade` accepted" in recording
    assert "A `pass` has no plan" in recording


def test_the_report_sections_are_named_in_order() -> None:
    # @AC3
    assert REPORT_SECTIONS == (
        "The call",
        "Market and sector",
        "Evidence for",
        "Evidence against",
        "The plan",
        "Skipped steps",
        "Earlier calls",
        "What was recorded",
    )
    report = PROMPT[PROMPT.index("## Report") :]
    positions = [report.index(f"**{section}**") for section in REPORT_SECTIONS]
    assert positions == sorted(positions)


def test_procedure_tools_names_every_tool_the_prompt_uses() -> None:
    assert procedure_tools() == {
        "get_market_regime",
        "get_macro_events",
        "get_sector_strength",
        "get_decisions",
        "get_trend",
        "get_indicators",
        "get_support_resistance",
        "get_candles",
        "get_portfolio",
        "plan_trade",
        "get_quote",
        "get_risk_config",
        "record_decision",
    }
    for tool in procedure_tools():
        assert tool in PROMPT


def test_the_plan_section_reports_the_plan_or_why_there_is_none() -> None:
    # @AC3
    report = PROMPT[PROMPT.index("## Report") :]
    plan = report[report.index("**The plan**") : report.index("**Skipped steps**")]
    assert "shares, entry, stop, target, risk, reward-to-risk" in plan
    assert "why there is none" in plan
    recorded = report[report.index("**What was recorded**") :]
    assert "`valid_for`" in recorded


def test_the_prompt_stays_readable_in_one_go() -> None:
    assert len(PROMPT.split()) < 1500


@pytest.mark.parametrize(
    ("ticker", "market"),
    [
        ("AAPL", "us"),
        ("ASML.AS", "europe"),
        ("EQNR.OL", "europe"),
        ("ENEL.MI", "europe"),
    ],
)
def test_step_1_reads_the_regime_of_the_stocks_own_market(
    ticker: str, market: str
) -> None:
    # @AC1
    text = step_text(1, analysis_prompt(ticker))
    assert "Call `get_market_regime()`" in text
    assert f"The market that counts for {ticker} is `{market}`" in text
    assert "it isn't weighed" in text
    assert "doesn't forecast" in text


def test_step_2_reads_the_sector_as_context() -> None:
    # @AC1 @AC3
    text = step_text(2)
    assert 'Call `get_sector_strength(ticker="ASML.AS")`.' in text
    assert "never counts for or against a call" in text
    assert "has no signal" in text


def test_step_2_failing_doesnt_stop_the_analysis() -> None:
    # @AC4
    text = step_text(2)
    assert "the index can't be served" in text
    assert "go on with step 3" in text


def test_risk_off_is_evidence_against_a_buy_and_not_a_ban() -> None:
    # @AC2
    rules = section("Decision rules")
    assert "evidence against a `buy`, not a ban" in rules
    assert "why the stock is worth buying despite it" in rules
    assert "never the only reason for a `pass`" in rules
    assert "Every call in a `risk_off` market records the `market_regime` signal" in (
        rules
    )
    assert "`against` on a `buy`, `for` on a `pass`" in rules
    assert "This is the one hard rule" in rules


def test_the_other_states_are_weighed_and_a_null_one_is_said() -> None:
    # @AC2
    rules = section("Decision rules")
    assert "`risk_on` and `caution` are weighed with the rest" in rules
    assert "Risk-on alone is never a reason to `buy`" in rules
    assert "the market couldn't be judged" in rules
    assert "record no `market_regime` signal" in rules


def test_only_the_stocks_own_stale_data_stops_a_call() -> None:
    # @AC4
    stale = section("Stale data")
    assert "a tool of step 5 returns `is_current: false`" in stale
    assert "don't record a call" in stale
    assert "stale or missing market regime or sector ranking" in stale
    assert "the call is still made" in stale


def test_the_report_says_how_the_market_weighed() -> None:
    # @AC3
    report = section("Report")
    start = report.index("**Market and sector**")
    text = report[start : report.index("**Evidence for**")]
    assert "the numbers behind it" in text
    assert "how it weighed" in text
    assert "the other market's state in a few words" in text
    assert "as context" in text


def test_the_view_weighs_the_market_too() -> None:
    assert "the evidence of steps 1 and 5 to 7" in step_text(8)


CHECKIN = checkin_prompt()


def test_the_checkin_calls_its_tools_in_order() -> None:
    # @AC5 @AC7
    assert [step.tool for step in CHECKIN_STEPS] == [
        "get_portfolio",
        "score_decisions",
        "get_performance",
        "get_market_regime",
        "get_macro_events",
    ]
    positions = [CHECKIN.index(f"`{step.tool}()`") for step in CHECKIN_STEPS]
    assert positions == sorted(positions)


def test_the_checkin_steps_say_what_each_tool_is_for() -> None:
    # @AC5
    assert "settles" in CHECKIN
    assert "`settled`" in CHECKIN
    assert "closed plans" in CHECKIN
    assert "the gate" in CHECKIN


def test_the_checkin_report_sections_are_named_in_order() -> None:
    # @AC5
    assert CHECKIN_SECTIONS == (
        "Settled",
        "Portfolio",
        "Market regime",
        "Upcoming events",
        "Open positions",
        "Waiting plans",
        "New scores",
        "Not scored yet",
        "The gate",
    )
    report = CHECKIN[CHECKIN.index("## Report") :]
    positions = [report.index(f"**{section}**") for section in CHECKIN_SECTIONS]
    assert positions == sorted(positions)


def test_the_checkin_report_says_what_each_section_holds() -> None:
    # @AC5
    report = CHECKIN[CHECKIN.index("## Report") :]
    assert "each exit's reason and P&L" in report
    assert "drawdown from the peak" in report
    assert "distance to stop and target (in ATR)" in report
    assert "stale data flagged" in report
    assert "entry and valid until" in report
    assert "with reasons" in report
    assert "whether it's met" in report


def test_the_checkin_makes_no_calls_or_plans() -> None:
    assert "No analysis, no new calls or plans" in CHECKIN
    assert "record_decision" not in CHECKIN
    assert "plan_trade" not in CHECKIN
    assert "separate analysis" in CHECKIN


def test_checkin_tools_names_every_tool_the_checkin_uses() -> None:
    # @AC7
    assert checkin_tools() == {
        "get_portfolio",
        "score_decisions",
        "get_performance",
        "get_market_regime",
        "get_macro_events",
    }
    for tool in checkin_tools():
        assert tool in CHECKIN


def test_the_checkin_reports_each_market_changed_or_unchanged() -> None:
    # @AC7
    report = CHECKIN[CHECKIN.index("## Report") :]
    start = report.index("**Market regime**")
    text = report[start : report.index("**Open positions**")]
    assert "one line per market" in text
    assert "changed when `since` equals `based_on`" in text
    assert "US: changed to caution on 28 Dec, was risk-on" in text
    assert "Europe: unchanged, risk-on since 3 Nov" in text


def test_the_checkin_reports_a_stale_or_unjudged_market_as_such() -> None:
    # @AC7
    report = CHECKIN[CHECKIN.index("## Report") :]
    assert "as of its `based_on`, with the `warning`" in report
    assert "a null `state` is reported as not judged, with the `note`" in report


def test_a_market_that_turned_risk_off_leads_to_no_call() -> None:
    assert "also when a market turned risk-off" in CHECKIN


def test_step_1_reads_the_events_after_the_regime() -> None:
    # @AC7
    text = step_text(1)
    assert (
        'Call `get_market_regime()`, then `get_macro_events(ticker="ASML.AS")`.' in text
    )
    assert "Report each one, or that none is scheduled" in text
    assert "what is unknown and why" in text
    assert "pass on its `warning`" in text


def test_an_event_is_named_and_never_weighed() -> None:
    # @AC7
    rules = section("Decision rules")
    assert "is named and never counts for or against a call" in rules
    assert "never a reason for a `pass`" in rules
    assert "changes nothing about the plan's prices or `valid_for`" in rules
    assert "has no signal" in rules
    assert "`buy`'s reasoning names each event in the window" in rules
    assert "why the entry still makes sense with it ahead" in rules
    assert "or says that events are unknown" in rules
    assert "Unknown events or an overdue check never stop a call" in rules
    assert TOOL_SIGNALS["get_macro_events"] == ()


def test_the_report_names_the_events_with_the_market_and_the_plan() -> None:
    # @AC7
    report = section("Report")
    market = report[
        report.index("**Market and sector**") : report.index("**Evidence for**")
    ]
    plan = report[report.index("**The plan**") : report.index("**Skipped steps**")]
    assert "the macro events in the window, that none is scheduled" in market
    assert "what is unknown and why, with the `warning`" in market
    assert "name the macro events in its window" in plan


def test_the_checkin_reports_the_upcoming_events() -> None:
    # @AC8
    report = CHECKIN[CHECKIN.index("## Report") :]
    text = report[
        report.index("**Upcoming events**") : report.index("**Open positions**")
    ]
    assert "or that none is scheduled" in text
    assert "what is unknown, with the reason" in text
    assert "each kind its `warning` says to check, with the page" in text
    assert "Upcoming events (to 6 Jan, Amsterdam time)" in text
    assert "To check: Fed rate decision, last checked 41 days ago: <page>" in text
