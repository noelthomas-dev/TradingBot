# tradingbot — VIX carry + VIX spike fade + QQQ Noise Area (PAPER ONLY)

One Python process (APScheduler) runs three independent strategies that share one risk
manager, one data layer and one notifier:

| Tag | Strategy | Instrument | Holds |
|---|---|---|---|
| `VIXA-` | VIX carry | VIX/VIXW vertical spreads (defined risk) | days–weeks |
| `VIXB-` | VIX spike fade (Claude news check) | VIX/VIXW put debit spreads | ≤ 5 trading days |
| `QQQ-` | QQQ intraday momentum ("Noise Area", Zarattini/Aziz/Barbon 2024) | QQQ shares, long/short | intraday only |

**Paper trading only.** The bot refuses to start unless `ALPACA_BASE_URL` is
`https://paper-api.alpaca.markets`. That check runs when the config loads and again when the
Alpaca client is created.

---

## 1. Setup (local)

```bash
cd ~/Desktop/tradingbot
python3.12 -m venv .venv && source .venv/bin/activate      # or: uv venv -p 3.12 .venv
pip install -r requirements.txt
cp .env.example .env        # then fill it in (section 2)
pytest -q                   # 77 unit/integration tests
python -m bot check-vix     # confirms Alpaca serves VIX options + prints the implied futures curve
python -m bot test-notify   # sends a Telegram test message
python -m bot run           # start everything
```

> **Check `check-vix` first.** Alpaca's public docs don't say whether VIX/VIXW index options can
> be traded on every account. If `check-vix` reports 0 quotes, the two VIX strategies have nothing
> to trade. Set `enabled: false` for them in `config.yaml` until your account has access.

## 2. `.env` template

Secrets come only from `.env` or environment variables. They are never hard-coded, and a log
filter scrubs them if one ever appears in a log line. `.env` is in `.gitignore` and `.dockerignore`.

```ini
# Alpaca (PAPER ONLY)
ALPACA_API_KEY=PK...
ALPACA_SECRET_KEY=...
ALPACA_BASE_URL=https://paper-api.alpaca.markets

# Anthropic — news classifier for the VIX spike strategy
ANTHROPIC_API_KEY=sk-ant-...

# Telegram
TELEGRAM_BOT_TOKEN=123456789:AA...
TELEGRAM_CHAT_ID=123456789

# Email fallback (Gmail + App Password)
SMTP_HOST=smtp.gmail.com
SMTP_PORT=465
SMTP_USER=you@gmail.com
SMTP_APP_PASSWORD=abcdefghijklmnop
ALERT_EMAIL_TO=you@gmail.com
```

### Create the Telegram bot (free)
1. In Telegram, open a chat with **@BotFather** and send `/newbot`.
2. Choose a display name, then a username ending in `bot` (e.g. `my_vix_qqq_bot`).
3. BotFather replies with a token like `123456789:AAH...`. Put it in `TELEGRAM_BOT_TOKEN`.
4. Open a chat with your new bot and send it any message (e.g. `hi`). Bots can't message you first.
5. Find your chat ID. In a browser, open
   `https://api.telegram.org/bot<YOUR_TOKEN>/getUpdates` and look for `"chat":{"id":123456789,...}`.
   Put that number in `TELEGRAM_CHAT_ID`. (A group chat ID is negative, e.g. `-100...`.)
6. Optional: send `/setcommands` to BotFather, pick your bot, and paste:
   ```
   status - positions, today's P&L per strategy, equity
   pause - stop new entries (positions still managed)
   resume - undo /pause
   ```
7. Run `python -m bot test-notify`.

The bot only answers messages from `TELEGRAM_CHAT_ID` and silently ignores everyone else.

### Gmail fallback (used only if Telegram fails)
Turn on 2-Step Verification for your Google account. Then go to
**Google Account → Security → App passwords**, create one for "Mail", and put the 16 characters
in `SMTP_APP_PASSWORD`.

---

## 3. What runs when (US Central)

| Time (CT) | Job |
|---|---|
| 07:45 | Daily prep: start-of-day equity and P&L marks, VIX/VIX3M daily refresh, QQQ noise-area sigma (14 days of 1-min bars) and 14-day volatility |
| every minute | heartbeat, fill sync, kill-switch check, data-source health; per-strategy P&L and daily loss limits every 5 min |
| 09:00, 09:30 … 14:30 | QQQ checks at :00/:30 (entries, reversals, trailing stop) |
| 14:58 | QQQ flatten. Never held overnight. On early-close days this moves to 2 min before the close. |
| 10:00 | VIX carry daily signal/entry (once per day, restart-safe) |
| every 5 min | VIX carry exits; VIX spike trigger check (09:00 to 15 min before close) |
| 15:15 | Daily Telegram P&L report |

Holidays and early closes come from Alpaca's market calendar. No VIX entries in the first or last
15 minutes of the session. Every VIX position is closed by the Monday before its Wednesday AM
settlement (or the trading day before, if that Monday is a holiday).

### Telegram messages
- **Daily report** (15:15), in the format you specified:
  ```
  📊 Dec 8 P&L
  VIX Carry: +$42.10 (MTD +$180.55)
  VIX Spike: $0.00 (no trades)
  QQQ Momentum: -$31.20 (MTD +$95.00)
  Total: +$10.90 | Equity: $100,410
  Open: 1 VIX call spread
  ```
- **🚨 alerts**, sent immediately: kill switch fired, a strategy hit its daily loss limit, bot
  crashed or restarted, a data source failing for more than 15 min, no heartbeat for 10 min during
  market hours (from the separate watchdog container).
- **Commands**: `/status`, `/pause`, `/resume`.

### P&L attribution
Every order carries a `client_order_id` prefix (`VIXA-`, `VIXB-`, `QQQ-`). Fills are synced from
Alpaca into SQLite. A strategy's daily P&L is **cash flow of its fills today + (mark value of its
holdings now − mark value at the start of the day)**. That equals realized profit plus the change in
unrealized profit. MTD uses the same formula from the first trading day of the month.

---

## 4. Risk rules (enforced in `bot/risk.py`, which every order must pass)

- VIX: two-leg vertical spreads only, sent as **one multi-leg order** (open and close), so a short
  leg is never naked. The risk manager rejects anything else, including single legs and
  mismatched expiries, types or ratios.
- QQQ: QQQ shares only, no entries at or after the flatten time, at most 2x leverage, and buying
  power is checked before every order.
- **Kill switch:** equity 15% below its peak → cancel all orders, close all spreads with multi-leg
  market orders, close QQQ, then close any leftover option legs (shorts first). All strategies stop.
- Daily loss limits (share of start-of-day equity): VIXA 3%, VIXB 3%*, QQQ 2%. Hitting one blocks
  only that strategy's new entries until the next day. Exits keep running.
- Per trade: VIXA 2% of equity at risk, max 3 open spreads; VIXB 1.5%; backwardation call spread 1%.
- ONGOING news verdict → no VIXA entries that day.
- `/pause` blocks new entries for every strategy. Exits, stops and the 14:58 flatten still run.

\* The spec gave no daily loss limit for VIXB, so it uses the carry strategy's 3%. Change it in
`config.yaml`.

### Restart after the kill switch (by hand only)
```bash
# local
python -m bot status                         # review what happened
python -m bot reset-kill-switch --confirm    # clears it; the peak resets to current equity
# docker
docker compose run --rm bot python -m bot reset-kill-switch --confirm
docker compose restart bot
```
Without `--confirm` the command refuses. `/resume` in Telegram does **not** clear the kill switch.

---

## 5. Deploy to a $6/month Linux VPS (e.g. DigitalOcean, Hetzner, Vultr)

1. Create an Ubuntu 24.04 server (1 vCPU / 1 GB is enough) and add your SSH key.
2. SSH in, then install Docker:
   ```bash
   ssh root@YOUR_SERVER_IP
   curl -fsSL https://get.docker.com | sh
   adduser trader && usermod -aG docker trader && su - trader
   ```
3. Copy the project up from your Mac (the cache, venv and secrets stay out):
   ```bash
   rsync -av --exclude .venv --exclude data --exclude logs --exclude backtests/cache \
     ~/Desktop/tradingbot/ trader@YOUR_SERVER_IP:~/tradingbot/
   scp ~/Desktop/tradingbot/.env trader@YOUR_SERVER_IP:~/tradingbot/.env
   ssh trader@YOUR_SERVER_IP 'chmod 600 ~/tradingbot/.env'
   ```
4. Start it:
   ```bash
   cd ~/tradingbot
   mkdir -p data logs && sudo chown -R 1000:1000 data logs   # container user
   docker compose up -d --build
   docker compose ps                      # both "bot" and "watchdog" should be Up
   ```
   You should get a 🚨 "Bot (re)started" Telegram message within a minute.
5. `restart: always` restarts the containers after a crash and after a server reboot.
6. Update later: `rsync` again, then `docker compose up -d --build`.

### Checking logs
```bash
docker compose logs -f bot              # live
docker compose logs --since 1h bot
tail -f logs/bot.log                    # rotating file log, 10 x 10 MB
docker compose logs -f watchdog
```
Log line format: `time LEVEL module | message`. Things to watch for:
- `risk_reject` lines say why an order was blocked (journaled with full inputs).
- `KILL SWITCH`, `ALERT:` are the same events that go to Telegram.
- `[VIXA] task failed` is a strategy exception, with the stack trace below it. The bot keeps running.

### The trade journal (SQLite)
Every decision is stored in `data/tradingbot.sqlite` with its inputs, signal values, Claude's
news answers and fill prices.
```bash
sqlite3 data/tradingbot.sqlite "select ts,strategy,action,note from journal order by id desc limit 30;"
sqlite3 data/tradingbot.sqlite "select * from news_votes order by id desc limit 9;"
sqlite3 data/tradingbot.sqlite "select * from spreads where status='open';"
sqlite3 data/tradingbot.sqlite "select * from daily_pnl order by day desc limit 15;"
```

---

## 6. Backtests

```bash
python -m bot backtest vix-carry       # free Cboe data, no keys needed
python -m bot backtest spike-events    # free Cboe data, no keys needed
python -m bot backtest qqq             # needs Alpaca keys (downloads 1-min QQQ+SPY, cached)
python -m bot backtest all             # everything + combined 1+3
```
Reports are written to `backtests/output/*.md` (plus equity and trade CSVs).

- **Strategy 1:** a short VIX future stands in for the bearish spread. It uses Cboe settlement
  history (2010–present) and VIX/VIX3M. Entry is at the next day's settle, so there's no
  look-ahead. A loss is capped at the 2% risk budget to mimic the spread's defined risk. The report
  covers Sharpe, max drawdown, worst month, Feb 2018, Mar 2020 and Aug 2024 separately, by year,
  and a walk-forward check.
- **Strategy 2:** lists every trigger date and models what the rules would have done (Black-76
  priced put spread on the futures settle).
- **Strategy 3:** Alpaca 1-min bars from 2016. Costs are $0.001/share plus half the spread per
  side. Fills are at the next bar's open. The report includes CAGR, Sharpe, max drawdown, win rate,
  average profit per trade, trades per year, results by year, QQQ buy & hold, the same rules on SPY,
  a 10/14/20 × 15/30/60 sensitivity grid with an overfitting flag, and walk-forward settings.
- **Walk-forward:** the spec parameters are fixed, so nothing is fitted. The robustness sections
  pick a setting each year using only earlier years.

---

## 7. Configuration

Every threshold lives in `config.yaml`, along with an `enabled:` switch per strategy.
FOMC/CPI days for the QQQ first-check skip are in `events.yaml`. Fill in the CPI dates from the
BLS schedule and check the FOMC dates every year.

## 8. Design notes and spec interpretations

- **Implied VIX futures:** for each expiration, `F = K + C − P` at the strike where the call and
  put mids are closest. Strikes are picked by Black-76 delta against **the traded expiration's own
  implied future** (never spot VIX). That is the same as `F_front` when the traded expiry is the
  front one.
- **Delta window:** VIX strikes are 1 point apart, so no strike may fall inside 0.25–0.30 delta.
  The bot then takes the nearest strike within ±0.05 (`delta_tolerance`).
- **Repricing:** start at the mid, then every 20 s move 10% of the mid→natural distance toward
  the worse side (never past the natural price), and cancel at 3 min. Mandatory exits (Monday
  deadline, time limit, kill switch) fall back to a multi-leg market order.
- **Spike fade and the ratio > 1.0 exit:** the spec reuses Strategy 1's exits, but VIX/VIX3M is
  almost always above 1.0 during a spike, which would close the fade right after entry. That exit
  is **off** for VIXB by default (`exit_on_ratio: false`). Set it to `true` to follow the spec
  literally.
- **News check:** Claude (`claude-opus-5-5`, structured JSON output) is asked 3 times. The bot
  proceeds only if all 3 answers are ONE_OFF. Any error or refusal counts as a "no" vote.
- **Spot VIX intraday** comes from yfinance (Yahoo index quotes can be delayed). Cboe's
  delayed-quote endpoint is behind Cloudflare. Daily history comes from Cboe's public CSVs. To
  change the source, set `data.index_source` (`composite`/`cboe`/`yfinance`) or add a class in
  `bot/data/index_source.py`.
- **Startup:** fills are synced and stale bot orders cancelled (then fills re-synced). The spread
  ledger is reconciled against Alpaca positions: missing legs mark a spread closed, and loose legs
  are paired back into spreads. A once-per-day key stops the 10:00 entry from repeating after a
  restart.
