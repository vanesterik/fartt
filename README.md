![Fartt](./fartt.avif)

# Fartt

**Fartt helps one private investor make disciplined stock decisions, and keeps an honest score of whether they beat simply holding a world index ETF.**

It's an [MCP](https://modelcontextprotocol.io) server that turns [Claude Code](https://claude.com/claude-code) into a stock analyst for Euronext and US exchanges. The agent does the analysis. The server owns the data, the risk limits and the journal.

## Why it exists

Picking stocks partly on gut feeling goes wrong in familiar ways:

1. **No exit plan.** Losers are held too long, winners sold too early.
2. **Position size by feel.** One bad pick hurts more than it should.
3. **Bad timing.** The right stock, bought at a local top or just before earnings.
4. **Too little research.** Acting on a headline, a tip or a chart.
5. **No record.** Nothing shows whether the picks beat the index.

Fartt is built against those five. Better decisions come first: every buy is researched, sized and given an exit before any money moves. Knowing whether those decisions beat the index comes second.

An AI agent could easily make this worse, because it's good at telling a convincing story from mixed signals. So its reasoning is never the proof. Every call it makes is recorded when it's made and scored later.

## How it works

1. **Analyse.** The agent follows the same eight-step procedure for every stock: market context, sector, screening, fundamentals, technicals, trade plan, execution and review. You can name the stock, or start from the screen's list and pick one.
2. **Decide.** Each analysis ends in a recorded call: `buy` or `pass`. A buy needs a plan with an entry, a stop, a target and a size, and the server refuses a plan that breaks a risk limit.
3. **Paper trade.** The server fills and closes each plan on real daily prices, with trading costs.
4. **Score.** Every call and every closed plan is compared with a world index ETF (IWDA) over the same period.

The agent can read the risk limits but not change them. They include at most 2% of the portfolio at risk per position, a reward of at least twice the risk, and a kill switch that blocks new plans when the portfolio falls 16% below its peak.

## Where it's going

| Stage | What happens | Opens when |
| --- | --- | --- |
| 1. Paper | Every plan is paper traded and scored | Market context, fundamentals and earnings dates are built, so a buy is properly researched |
| 2. Small real positions | The investor places the plans by hand | At least 3 months and 30 closed plans, with a positive excess return after costs |
| 3. Server-placed orders | The server places each order, with its stop, after approval | Those results hold for 3 more months with real money |

The tools stage 1 waits for are there. When recording starts is the operator's decision.

There's a way out too. If the plans still trail the index after 60 closed plans or 18 months, whichever comes first, the conclusion is to stop picking stocks and buy the ETF.

**Built so far:** market data, technical analysis, the journal and its scoring, the analysis procedure, trade plans with paper trading, the market regime and sector strength, macro events, fundamentals and earnings dates, peer comparison, the growth a price assumes, screening, recent headlines and price charts. **Next:** Saxo market data and live orders. The [project board](https://github.com/users/vanesterik/projects/3) has the current state, and the [PRD](docs/product/stock-analysis-prd.md) has the full reasoning.

This is a personal research project: not a product, not financial advice, and not a source of signals.

## Using it

### Install

You need [uv](https://docs.astral.sh/uv/), [Task](https://taskfile.dev) (for example `mise use -g aqua:go-task/task`) and Claude Code. uv installs the right Python if needed. No API keys are required.

```bash
task setup
```

### Analyse a stock

```bash
task analyse
```

This starts a Claude Code session that can use only Fartt's tools: no shell, files or web. Then ask in plain words, and the agent follows the procedure:

```
> analyse ASML.AS
```

Ask for an analysis without naming a stock ("analyse a stock") and the agent shows the screen's list with a suggestion, and you pick.

Tickers use Yahoo's format: `AAPL` for a US listing, and a suffix for Euronext: `.AS` Amsterdam, `.PA` Paris, `.BR` Brussels, `.LS` Lisbon, `.MI` Milan, `.IR` Dublin, `.OL` Oslo.

### Check in daily

After the US close, start a session with `task analyse` and ask:

```
> do the daily check-in
```

It settles the paper positions, scores what's due, and reports the portfolio and the progress towards stage 2. It also reports the markets and the events ahead, and says when the list of dates needs a check. It also lists the news of the last 7 days on the stocks you hold or have a waiting plan for.

### Good to know

- **Until you decide to start stage 1, only do practice runs:** add "don't record anything" to the request, so the journal stays empty.
- **Slash commands** do the same as asking: `/mcp__fartt__analyze_ticker ASML.AS` and `/mcp__fartt__daily_checkin`. `analyze_ticker` works without a ticker too.
- **Ask for a chart** ("show me a chart of ASML.AS") to have it saved as `assets/charts/ASML.AS.png`. Open it yourself; it's replaced each time.
- **Every recorded call gets a chart** with its entry, stop and target, saved as `assets/charts/<TICKER>-call-<id>.png`. The report gives the path.
- **Never delete `assets/journal/`.** It's the record of every call, it can't be rebuilt, and it isn't in git. `assets/stocks/` is only a cache and is safe to delete.
- **Risk limits and trading costs** are in `assets/risk.toml`. Restart the session after changing them.
- **The market indices, the volatility threshold and the sector funds** are in `assets/market.toml`. Restart the session after changing them.
- **The screen's thresholds** are in `assets/screen.toml`. Restart the session after changing them.
- **The dates of rate decisions and US figures** are in `assets/events.toml`. Every month or so, compare them with the page listed for each kind, correct them, set `checked` to that day and commit. A change takes effect at once. The dates run to the end of 2027; extend them, and `through`, when the 2028 calendars are out.
- **After the kill switch trips,** run `get_portfolio` in a session first, then `task reset-kill-switch -- --note "why"` in a shell. If it says the switch can't be judged because prices are missing and `get_portfolio` can't get them back, `task reset-kill-switch -- --accept-unknown --note "why"` resets it anyway.
- **Prices** come from Yahoo Finance through [yfinance](https://github.com/ranaroussi/yfinance): daily, delayed and unofficial.

## Finding your way around

| Path | What's there |
| --- | --- |
| `docs/product/` | The PRD: the problem, the stages, the risk limits and the open questions |
| `src/fartt/server/` | The MCP server and its tools |
| `src/fartt/procedure.py` | The analysis procedure and the daily check-in |
| `src/fartt/data/`, `stock_cache.py` | Market data and its cache |
| `src/fartt/technical/` | Indicators, trend, support and resistance |
| `src/fartt/visualization/` | The price chart |
| `src/fartt/trade_plan.py`, `positions.py`, `portfolio.py` | Plans, paper trading and the portfolio |
| `src/fartt/journal.py`, `scoring.py`, `performance.py` | The journal, its scores and the results |
| `assets/` | The risk limits, the market indices and sector funds, the screen's thresholds, the event dates, the journal, the price cache and the charts |
| `CLAUDE.md` | The detailed technical reference, also read by Claude Code |

`task --list` shows every command, and `task check` runs all the checks the git hooks run.

## The name

**Fartt** stands for **F**inancial **A**nalysis **R**eal **T**ime **T**rading. It's also a nod to Fart, the gaseous being from the [Mortynight Run](https://www.imdb.com/title/tt4832254/) episode of [Rick and Morty](https://www.imdb.com/title/tt2861424/), whose musical number I really enjoyed.

## License

MIT, see [LICENSE](LICENSE).
