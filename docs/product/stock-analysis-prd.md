# Stock Analysis MCP — PRD

**Date:** 2026-10-29
**Status:** Approved (2026-10-29); aim, success metrics and deadline revised 2026-12-24
**Owner:** Koen van Esterik

Gaps are tagged inline: 🔶 **Assumption** (plausible, not yet validated) and 🔵 **Open question** (unknown, needs a decision or discovery). Section 10 collects the open questions.

## 1. Executive Summary

Fartt helps one private investor make disciplined stock decisions: every buy is researched, sized and given an exit before any money moves. It then keeps an honest score of whether those decisions beat simply holding a world index ETF. Better decisions come first; knowing whether they beat the index comes second.

It's an MCP server that turns Claude Code into the analyst, for an operator who today picks Euronext and US stocks partly on gut feeling. The agent follows the same eight-step procedure on every analysis (market context, sector, screening, fundamentals, technicals, trade plan, execution, review). Each analysis ends in a journal entry, with a sized trade plan when it's a buy. The plan stays within risk limits the agent can't change, and every call is scored against the ETF.

Paper trading comes first. Real money follows only when the journal shows a positive excess return after costs over at least 30 closed plans. The end state is a server that places the orders the operator approves, behind a second gate. There's also a way out: if the plans still trail the index after 60 closed plans or 18 months, whichever comes first, the operator stops picking stocks and holds the ETF.

## 2. Problem Statement

### Who has this problem?

A private investor in the Netherlands (the operator) who buys individual stocks on Euronext and US exchanges alongside, or instead of, index funds.

### What is the problem?

Picks are made partly on gut feeling, without a repeatable process, and they go wrong in five recurring ways:

1. **No exit plan.** Losers are held too long, waiting for a recovery; winners are sold too early.
2. **Position size by feel.** One bad pick hurts more than it should.
3. **Bad timing.** The stock was right, but the entry came at a local top or just before earnings.
4. **Too little research.** Acting on a headline, a tip or a chart without checking fundamentals or the wider market.
5. **No record.** Nothing is written down at decision time, so there's no way to tell whether the picks beat simply holding a world index ETF.

### Why is it painful?

The first three cost money directly. The fourth makes it likely. The fifth hides all of them: without a record, a run of lucky calls feels like skill, and nothing shows whether the time spent picking stocks is worth more than buying the index.

### Evidence

- The operator's own account of how picks go wrong (the five points above, confirmed 2026-10-29).
- Forecasting returns from price history alone is hard to trust: a single model rarely shows a lasting edge after costs. That's a reason to distrust any single signal, and to measure rather than assume an edge.
- An LLM is good at building a convincing story from mixed signals. Without scoring, the agent's analysis could fix point 4 while making points 1–3 feel safer than they are.

## 3. Target Users & Personas

### Primary user: the operator (you)

- A solo private investor with a technical background who runs Claude Code and this server on their own machine.
- **Rhythm:** a short check-in every trading day after the US close (positions against their plans, calls whose horizon passed), plus deeper analyses whenever a ticker or the market calls for one.
- **Wants, in this order:** better decisions (a procedure that's followed every time, and plans with an exit and a size before any money moves), then an honest record that says whether they beat the index.
- **Doesn't want:** a product, customers, or signals to sell. This is for personal use only.

### Secondary user: the agent (Claude Code)

- It runs the analysis procedure as an MCP prompt and calls the server's tools. It combines signals into a view, proposes a trade plan and records every call.
- **Needs from the tools:** compact, structured output (key numbers with a clear state, such as "RSI 28, below 30 for 3 days"), not raw tables or prose; errors that say what went wrong and what to do next; and a clear flag when data is stale or missing.
- **Constraints:** it can read the risk limits but never change them. In the analysis session's permission profile it can call only this server's tools.

## 4. Strategic Context

### Why now?

The operator picks stocks today, with their own money, and the five problems above cost money on every pick. An MCP server with Claude Code as the analyst is cheap to build for one person, and the discipline helps from the first pick. A journal scored against the index then shows, by a fixed deadline (section 6), whether the effort beats simply holding it.

### End state

The server places real orders through Saxo, each approved by the operator, for trade plans the agent proposed and the server checked against the risk limits. This serves the first aim, better decisions: the server places the stop together with the entry, so the exit plan is carried out and not just written down. It gets there in three stages, each opened by a gate in section 6:

1. **Paper:** every trade plan is paper traded, and the journal scores it.
2. **Small real positions, placed by hand:** the operator places the agent's plans in Saxo personally, in small amounts. The server never touches the real account.
3. **Server-placed orders, approved by hand:** epic J places the orders through Saxo's OpenAPI after the operator approves each one.

The deadline in section 6 holds in every stage: reaching stage 3 doesn't cancel it.

### Broker and data

- **Broker: Saxo** (decided 2026-11-04). It has an OpenAPI with a free simulation environment, trades every exchange in the universe, and includes real-time quotes for European and US stocks for private clients. Trades in a currency other than EUR (the US, Oslo) pay a currency conversion fee, counted in the costs below. **DEGIRO** is out because it has no official API.
- **Development data: yfinance** (free, delayed), behind a `DataProvider` interface. It switches to Saxo's OpenAPI feed for candles and quotes when stage 2 starts (epic L), so the paper period runs on one source throughout.

## 5. Solution Overview

An MCP server (`uv run fartt`, started by Claude Code from `.mcp.json`) that owns all data, risk limits and state. The agent analyses; the server measures and enforces.

### Principles

- **Walking skeleton first.** A full analysis runs end to end on one ticker (epics A–D) before the tool set grows.
- **The server owns data, limits and state.** The agent can read the risk limits, never change them.
- **Compact, structured tool output.** Key numbers and clear states, not raw tables or prose.
- **Errors say what went wrong and what to do next.**
- **Every call goes in the journal** and is scored automatically after its horizon.
- **The data provider sits behind an interface**, so the source can be swapped.
- **A dedicated permission profile**: the analysis session can call only this server's tools.
- **Signals inform, they don't decide alone.** Support and resistance set entries, stops and targets, not buy or sell signals. Technical indicators on their own don't give a reliable edge.

### The analysis procedure

Fundamentals decide **what**, technicals decide **when**, and risk management decides **how much**. The procedure is published as an MCP prompt, so the agent follows the same order every time:

1. **Market context:** the index above or below its 200-day moving average, volatility, upcoming macro events. Each market is judged by an ETF, `SPY` for the US and `IMEU.AS` for Europe: risk-off when it closes below a falling 200-day average, risk-on when it closes on or above a rising one and its realised volatility (20 daily returns, a year) is at most 25%, and caution otherwise. The indices and the threshold are the operator's, in `assets/market.toml`. A risk-off market is evidence against a buy, not a ban: a buy in it says why the stock is worth buying despite it, and risk-off is never the only reason for a pass. Every call in one records the `market_regime` signal. A scheduled macro event in the entry window is named, in the report and in a buy's reasoning, and doesn't count for or against a call: about 60% of all 5-session windows in 2027 hold one.
2. **Sector selection:** each sector's relative strength against the index. The ranking is context, not evidence: on history since 2009 a sector's rank had no reliable link with its return over the next 20 or 60 sessions.
3. **Screening:** filter the universe on liquidity, market cap, profitability and debt, with the operator's thresholds in `assets/screen.toml`. The list is a reason to analyse a stock, not to buy it. The operator can start from it: the agent shows the lists, suggests the highest-ranked European stock without an open call, else the highest-ranked US one, and the operator picks. For a stock the operator names, the screen isn't run. Passing it never counts for or against a call.
4. **Fundamental analysis:** quality, growth, valuation against peers and own history, value-trap checks, earnings dates. The comparison with peers and own history is evidence within the `fundamentals` signal, never the only reason for a buy or a pass, and a low valuation on a falling business is a possible value trap. The growth in cash flow that the price assumes is reported beside the revenue growth achieved, as context: it depends on the assumptions and never counts for or against a call. The fundamentals are evidence for or against a call, never points: a buy names each warning sign and says why the stock is worth buying despite it, good fundamentals alone are no reason to buy, and weak ones can be the main reason for a pass. Every call that had them to weigh records the `fundamentals` signal. Earnings inside the call's horizon, or an estimated date that may fall inside it, are evidence against a buy, not a ban: a buy says why the stock is worth holding through the report, earnings are never the only reason for a pass, and every such call records the `earnings` signal. On ten years of reports by 45 well-known stocks, the opening gap around a report was more than 2 ATR down in 14% of the cases in the US and 7% in Europe, against 0.3% and 0.4% on other days, while the average return didn't suffer: a report makes a stop less reliable, but doesn't say which way the stock will go. Ex-dividend dates are named and don't count. In the news of the last 30 days, only a concrete event about the company counts, for or against a call: results or a changed outlook, a takeover, a large order, a lawsuit, a change of management. Opinion, price targets, stock-pick lists and unconfirmed reports don't. The company's press releases are read by the same rule, for their facts and not their praise: a product launch or an award without a stated effect on results, or a periodic buyback update, doesn't count. Good news alone is no reason to buy, and bad news can be the main reason for a pass. Every call that weighed an event records the `news` signal and names the event with its date and source; without news the call is still made, without the signal.
5. **Technical analysis (timing):** trend, support/resistance zones, momentum (RSI, MACD), volume confirmation. The agent reads the numbers first and then checks them against the chart. If the two disagree, the numbers win and the difference is reported. The chart never counts for or against a call, whatever pattern it seems to show, and a chart that fails doesn't stop one.
6. **Trade plan and risk:** entry, a stop below support, a target at the next resistance, a size within the risk limits, and a reward-to-risk of at least 2.
7. **Execution:** limit orders; avoid the first and last minutes of the session; watch the spread.
8. **Monitoring and review:** track positions against their plans, log every decision, and review which steps add value. After a call is recorded, buy or pass, its chart is drawn for the operator, and the report gives the file's path. The call isn't reconsidered because of it.

### Universe

All of Euronext and the US exchanges. The screen's liquidity and market-cap filters do most of the narrowing. Small caps have patchier data, so every tool reports missing values as missing, never as zero.

### Tool surface

| Epic | Tool | Returns |
|---|---|---|
| A | `get_candles(ticker, count)` | Recent closed daily candles, from the cache |
| A | `get_quote(ticker)` | Last price, bid/ask and spread, volume against its average, delay |
| B | `get_indicators(ticker)` | Moving averages, RSI, MACD, ATR, volume, as values with states |
| B | `get_support_resistance(ticker)` | Price zones with a strength score (touches, volume traded) |
| B | `get_trend(ticker)` | Trend direction on the daily and weekly timeframes |
| C | `record_decision(...)` | Stores the call, horizon, reasoning, signals used and where the stock came from (the screen or the operator), stamped with the regime of the stock's market |
| C | `score_decisions()` | Scores calls whose horizon has passed against realised prices |
| C | `get_performance()` | Hit rate and excess return against the world index ETF, also per market regime and per source of the stock |
| D | prompt `analyze_ticker` | The eight-step procedure for a ticker, or the screen's list to pick one from |
| E | `render_chart(ticker, count, decision)` | Candles, the SMA 20, 50 and 200, the support and resistance zones, volume, RSI and MACD as an image, also saved as `charts/<TICKER>.png` in the assets folder; or a recorded call with its plan, fill and exit against the zones at the call, as `charts/<TICKER>-call-<id>.png` |
| F | `get_market_regime()` | US and Europe: risk-on, caution or risk-off, from an index against its 200-day average and its volatility, and since when |
| F | `get_sector_strength(ticker)` | The sectors of the stock's market ranked by their return against its index, with the stock beside its sector |
| F | `get_macro_events(ticker)` | Rate decisions and US figures scheduled in a new order's entry window, from the operator's list |
| G | `get_fundamentals(ticker)` | Margins, debt, growth and valuation ratios from the financial statements, with source and age, and named warning signs (falling profit or revenue, cheap on a falling business, a loss, negative free cash flow, profit without cash, high debt, thin interest cover, negative equity) |
| G | `compare_peers(ticker)` | P/E, P/B and EV/EBITDA against up to 8 companies of its industry (EUR 2 billion or more, its own market first) and against the stock's own past of up to four years; no past for a listing whose share isn't one ordinary share |
| G | `screen(market, sector)` | At most 10 stocks per market that pass the operator's thresholds (`assets/screen.toml`: market cap, turnover, profit, debt, above the 200-day average), by one-year return, with why each passed and the id of an open call |
| G | `get_events(ticker, horizon)` | The next earnings date (and whether it's an estimate) and ex-dividend date, with the sessions until each, and a warning when earnings fall inside the horizon (5 to 60 sessions, 20 by default) or their date is unknown |
| G | `estimate_value(ticker, discount_rate, long_term_growth, growth)` | The yearly growth in cash flow today's price assumes, as a range, beside the revenue growth achieved; with a growth rate, the value per share at it. Visible, adjustable assumptions; context, not evidence; none for banks and insurers |
| H | `get_risk_config()` | The risk limits (read only) |
| H | `plan_trade(...)` | Entry, stop, target, size, reward-to-risk; rejects plans that break a limit |
| H | `get_portfolio()` | Paper positions against their plans, P&L after costs |
| L | `SaxoProvider` | Candles and quotes from Saxo's OpenAPI, behind the same `DataProvider` interface |
| J | `place_order(plan)` | Places an approved plan's limit order and its stop through Saxo's OpenAPI |
| K | `get_news(ticker, days)` | Headlines of the last 30 days, or fewer with `days`, with source, publication time and link, only from before the call, in two groups: the newest 15 that name the company and the newest 5 of the rest, each marked when it's new since the close before the newest one, with how many were left out; and apart from them the newest 5 press releases about the company |

Tool names and outputs are settled in each epic's design; this table is the intent.

### User journey

**Daily check-in (after the US close).** The server has already settled paper positions whose stop or target was hit in the day's candles. The operator asks for a check-in, and the agent calls `get_portfolio`, `score_decisions`, `get_performance`, `get_market_regime` and `get_macro_events`, and `get_news` for each stock with an open position or a waiting plan. It then reports positions against their plans, calls whose horizon passed and how they scored, and any change in the market regime. A market has changed when its current state began on the newest session; otherwise it's reported as unchanged, with the date the state began. It names the macro events of the coming 5 sessions, and which dates the operator should compare with the official page. It names what happened to those companies in the last 7 days, what is new first. News closes or cancels nothing: an event that speaks against a position or a waiting plan is named for a separate analysis.

**Analysis.** The operator invokes `analyze_ticker` with a ticker, or with none to start from the screen. Without one, the agent shows the screen's list with any open call, suggests one stock and waits for the operator's pick. The agent then works through the eight steps. The analysis ends in a trade plan (`plan_trade`) or a decision not to trade, and both go into the journal (`record_decision`). In stage 1 an accepted plan opens a paper position. In stage 2 the operator places it in Saxo by hand. In stage 3 `place_order` places it after the operator approves.

## 6. Success Metrics

The two aims are measured separately, in their order: a disciplined process can still trail the index, and a lucky one can beat it.

### Primary metric: disciplined decisions

**Procedure adherence:** the share of stock buys that followed the process: every available step run in order, a plan with an entry, a stop, a target and a size within the risk limits, and an entry in the journal before the money moved. The target is all of them. The server already refuses to record a buy without a plan. The operator buys no stocks outside Fartt, so the journal covers every buy. 🔶 Whether every step ran isn't measured by a tool; the operator judges it in review.

### Second metric: beating the index

**Excess return after costs:** the average return of closed trade plans, after fees and slippage, minus the return of the benchmark, IWDA (`IWDA.AS`), over the same holding periods. This decides the gates and the deadline below.

### Supporting metrics

- **Hit rate:** the share of closed plans that reached their target before their stop. It's read together with the average reward-to-risk, because a 40% hit rate at 2:1 has positive expectancy.
- **Step value:** for each step, whether calls that used it scored better than calls that didn't (reviewed, not optimised). This is how the process improves while the plans trail the index.

### Gate: stage 1 (paper) → stage 2 (small real positions, placed by hand)

- At least 3 months of paper trading, and at least 30 closed trade plans.
- A positive average excess return after costs.
- A hit rate and average reward-to-risk (at least 2) that together give positive expectancy.

### Gate: stage 2 → stage 3 (server-placed orders, approved by hand)

- The stage 1 gate's results hold for 3 more months with real, small positions.

### Deadline: when to stop

Judged at 60 closed plans, or 18 months after the first recorded plan, whichever comes first. Paper and real plans both count. If the average excess return after costs isn't above zero by then, the operator stops picking stocks and holds the index ETF. Until then, trailing the index is a reason to improve the process, not to stop.

The gates protect real money; the deadline protects against going on forever. 60 plans is still a small sample, so a narrow result either way can be luck. 🔶 The numbers are a judgement, not a calculated threshold.

### Guardrails (the default risk config, enforced by the server)

| Limit | Default |
|---|---|
| Starting paper capital | €10,000 |
| Maximum risk per position (loss if the stop is hit) | 2% of the portfolio |
| Maximum position size | 20% of the portfolio |
| Maximum open positions | 8 |
| Minimum reward-to-risk | 2 |
| Kill switch | blocks new plans at 16% below the portfolio's peak, until the operator resets it outside the agent |
| Costs | Saxo's Bronze tariff (the level below €200,000): 0.08% per trade, with a minimum of €2 and a maximum of €150 on Euronext Amsterdam, Paris, Brussels and Lisbon, a minimum of $1 and a maximum of $150 in the US, a minimum of €3 in Milan and NOK 10 in Oslo, and 0.12% (minimum €5) in Dublin; 0.25% currency conversion on every trade not in EUR; the SEC fee of 0.00229% on US sales; the taxes Saxo collects on top: the French FTT of 0.4% and the Italian FTT of 0.2% on purchases, Irish stamp duty of 1% on purchases and the Irish Takeover Panel levy of €1.25 per trade, charged per exchange (they follow the company, so this overstates them); plus 0.1% slippage per leg 🔶 |

Only the operator can change these, in `assets/risk.toml`, a checked-in file outside the agent's reach (#149); the agent reads them with `get_risk_config`. The commissions are Saxo's Dutch tariff "Tarieven Zelf Beleggen" of 13 July 2026 (`NL/TAR-ZB/UNIFIED/DIGI/13072026`); the taxes come from Saxo's international trading conditions; Silver (from €200,000) charges 0.05% and Gold (from €1,000,000) 0.03%, with the same minimums.

At this portfolio size the minimums and the currency conversion weigh more than the rate. A €2,000 position (20% of €10,000) on Euronext pays the €2 minimum, 0.1% per leg, so a round trip costs about 0.4% with slippage. The same position in a US stock pays 0.08% per leg plus 0.25% currency conversion each way, about 0.86% a round trip. A US call needs roughly twice the edge of a Euronext call to clear the same gate. The kill switch matches the maximum open risk: 8 positions at 2% each put 16% at risk, so every stop being hit as planned brings the portfolio to the threshold but not past it. Only losing more than the plans allowed trips it (see risk 5).

## 7. User Stories & Requirements

### Epic hypothesis

If we give Claude Code a fixed analysis procedure, tools that turn data into compact signals, server-enforced risk limits, and a journal that scores every call against a world index ETF, then the operator's stock picks will be planned, sized and timed rather than made on gut feeling. Whether that beats the index is judged on evidence: at the first gate, before real money is involved, and finally at the deadline.

### Epics

Built in the order of this table (decided 2026-11-05, at the walking-skeleton milestone; letters are the order they were planned in). Each epic is a GitHub issue on the [project board](https://github.com/users/vanesterik/projects/3) in the epic-hypothesis format.

| Epic | Issue | Scope |
|---|---|---|
| A. Data Foundation | #88 | `DataProvider` (yfinance), stock candle cache, `get_candles`, `get_quote` |
| B. Technical Analysis | #89 | `get_indicators`, `get_support_resistance`, `get_trend` |
| C. Journal & Evaluation | #90 | `record_decision`, `score_decisions`, `get_performance` |
| D. Analysis Pipeline | #91 | The procedure as an MCP prompt; the permission profile |
| | | **Milestone: walking skeleton.** A full analysis runs end to end on one ticker. |
| H. Trade Plan & Risk | #95 | Risk config, `plan_trade`, paper portfolio, kill switch |
| F. Market Context | #93 | `get_market_regime`, `get_sector_strength`, `get_macro_events` |
| G. Fundamentals & Screening, first part | #94 | `get_fundamentals`, `get_events` |
| | | **Milestone: paper trading starts.** The clocks for the first gate (3 months) and the deadline (18 months) run from the first recorded plan after this. |
| G. Fundamentals & Screening, the rest | #94 | `screen`, `compare_peers`, `estimate_value` |
| K. News | #133 | `get_news`, and news as a journal signal |
| E. Visualization | #92 | `render_chart` with indicator panels |
| L. Saxo Market Data | #140 | `SaxoProvider` behind `DataProvider`; candles and quotes switch to Saxo when stage 2 starts |
| J. Live Orders | #101 | Saxo order placement with approval, behind the stage 2 → 3 gate |

Paper trading starts once the tools a researched buy needs are there (decided 2026-12-24): epic F, and `get_fundamentals` and `get_events` from epic G, which come first in that epic. Epic H made paper trading possible, but with steps 1 to 4 skipped a buy would rest on the chart alone, and every closed plan counts towards the deadline in section 6. The cost is that the first gate moves back by the same time, so the starting line is fixed here: nothing else is added to it. Until then, analyses are practice runs that aren't recorded. The rest of G (`screen`, `compare_peers`, `estimate_value`) and K land while the paper clock runs, so the system still changes during it; the gate judges the procedure as a whole, and `get_performance` splits results per signal, so what each addition contributed stays visible. F comes first: it's small, and the index against its 200-day average is the best-supported filter after trend. E comes after them, since the agent works from numbers and charts mostly help the operator check its work. L is built during the paper months and switched on when the stage 1 gate passes, which is when stage 2 starts: at the earliest 3 months after paper trading starts, and only if the gate's results hold.

Epic I (Validation, #96: `backtest_rule` and walk-forward checks) was dropped on 2027-01-01. The journal already tests the procedure itself, on calls stamped when they're made, and the gates and the deadline rest on it. A backtest tests a mechanical rule, and the agent weighs evidence instead of following one. The cost is that fixed choices, such as the 20-session horizon and the support and resistance thresholds, aren't tested on history.

### Stories

Stories are written just in time, one epic at a time, as GitHub issues in the Use Case + Gherkin format. Epic A's stories are #97–#100.

### Constraints

- Daily candles only. Holding periods are days to weeks.
- The cache must handle trading sessions, exchange holidays, and split and dividend adjustments, which change every earlier candle's adjusted price.
- yfinance data is delayed and unofficial. Each tool reports where its data came from and how old it is.
- Positions in USD stocks are held from a EUR account, and Saxo's 0.25% currency conversion fee on each buy and sale is part of the trading costs (section 6). 🔶 Paper P&L is reported in EUR at the day's rate.

## 8. Out of Scope

- **Forecast models.** A price forecast may return later as one signal among many, not as the basis of a decision.
- **Backtesting trading rules.** The journal judges the procedure on calls made in advance (section 7). Revisit only if a mechanical rule is to be adopted or a fixed one changed.
- **Crypto,** and any market outside Euronext and the US exchanges.
- **Order book (L2) data.** It's expensive and of little value for holding periods of days to weeks. Revisit only if the journal shows a real hit rate.
- **Intraday trading** and timeframes shorter than a day.
- **Sentiment scores and agent-driven retraining.** Recent news headlines, read as evidence, are epic K.
- **Short selling, options and leverage.**
- **Unattended operation.** The agent runs in a session the operator starts. No order is placed without approval.
- **Anyone but the operator.** No product, no customers, no selling signals.

## 9. Dependencies & Risks

### Dependencies

- **yfinance** for development data. It's unofficial and can break or be rate-limited without notice.
- **A Saxo account and access to its OpenAPI simulation environment.** Real-time quotes for European and US stocks are included once activated; 🔶 that this holds for the OpenAPI feed too, so the universe needs no market data subscription. Open them while developing on yfinance.
- **The MCP SDK** and Claude Code's MCP support.

### Risks and mitigations

1. **Convincing stories, no edge.** The agent builds a persuasive case from mixed signals. *Mitigation:* every call is journalled with the signals used, scored automatically and benchmarked against the index. The gates are set on the score, not on the reasoning.
2. **Overfitting the procedure to the journal.** A change to the procedure suggested by past results looks good only in hindsight. *Mitigation:* such a change counts as proven only on calls made after it, never on the calls that suggested it. This is the operator's rule; the server doesn't enforce it.
3. **Bad data looks like a signal.** Unadjusted splits, missing fundamentals or stale prices produce false levels and ratios. *Mitigation:* the cache rebuilds a ticker's history when an adjustment appears, and tools report missing values as missing and stale data as stale.
4. **Patchy small-cap data.** The universe includes small caps, where yfinance coverage is thin. *Mitigation:* the screen filters on liquidity and data completeness; a ticker without enough data is reported, not analysed.
5. **Losses beyond the plan.** A stock can gap through its stop (overnight news, earnings), losing more than 2%, and the drawdown counts open profit given back since the peak. Either can reach the 16% kill switch even though no plan broke a limit. *Mitigation:* that is the switch's job: losing more than the plans allowed is the moment to stop and look. Each position records the slippage on its stop, so the journal shows how often gaps happen; `get_events` warns when earnings fall inside a call's horizon, and the procedure counts that as evidence against a buy and has a buy say why the stock is worth holding through the report. It doesn't limit the position's size, which still assumes the stop holds.
6. **The agent widens its own permissions.** It calls tools outside the server (shell, web, file edits) and changes state the server should own. *Mitigation:* the analysis session's permission profile (epic D) allows only this server's tools, and the risk config lives outside the agent's reach.
7. **Survivorship and look-ahead in scoring.** Scoring against prices that weren't known at decision time, or only on tickers that still exist. *Mitigation:* each decision stores the prices at decision time, and scoring uses only candles after it.

## 10. Open Questions

1. **Benchmark.** Decided in epic C: IWDA (`IWDA.AS`).
2. **Order of epics E–K.** Decided 2026-11-05 at the walking-skeleton milestone: H, F, G, K, E, I, L, J. Refined 2026-12-24: paper trading starts partway through G (section 7). Changed 2027-01-01: I is dropped (section 7).
3. 🔵 **Costs per exchange:** decided in #149 (section 6): Saxo's commissions, maximums and currency conversion fee, and the French, Italian and Irish taxes and the Irish levy, per exchange in `assets/risk.toml`. Still open: whether 0.1% slippage per leg matches real fills.
4. **Horizon of a call.** Decided: each call records its own horizon, 5 to 60 sessions, and the procedure uses 20. A plan closes at its stop, its target or that horizon, whichever comes first.
5. **Macro events** for step 1. Decided in #169: a list of dates in the repository, `assets/events.toml`, which the operator checks against the official calendars. It holds Fed and ECB rate decisions, US inflation and the US jobs report. An event is named and doesn't count for or against a call. A calendar API was left out: the free one gives no times and lacks the ECB, and the full ones appear to be paid.
6. 🔵 **Real positions in the journal:** how fills placed by hand in stage 2 are recorded, so that they count towards the second gate and the deadline. To be decided before stage 2 starts.
