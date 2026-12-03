# What to do when someone asks the assistant for analytics

Do not invent prices, returns, drawdowns, or indicators. Live figures come from Django analytics APIs, not from this guide.

## 1. Call Django with the question's full context

When the user names a metric, instrument, and exchange, the assistant calls the matching Django analytics GET with the caller's access token.

Pass the named `instrument_symbol` and `exchange_code`. If the user names start and end dates, pass them:

- Drawdown and returns use `start_date` and `end_date` as `YYYY-MM-DD`.
- SMA, EMA, MACD, Bollinger, ATR, RSI, Stochastic, and candles use timezone-aware `start` and `end`, plus `timeframe`.

This guide is not ingestion status. Do not say ingestion is unknown. Django's JSON is the source of truth.

## 2. Empty Django results

If Django returns no rows for that instrument and window, say that no daily bars or aggregated candles exist for that window. Do not invent a figure.

If the named symbol is not listed on that exchange, name the instruments that are.

## 3. If ingestion is still in the queue

If import is queued, pending, or still processing, say that plainly.

- The file is not ready yet.
- Analytics cannot be read yet.
- Ask them to wait until import finishes, then ask again with the symbol, exchange, and dates.

Do not describe a chart, a return, or an indicator while the job is still in the queue.

## 4. After Django returns a series

Explain the platform's results. Leave early observations blank when there were not enough earlier bars. Blank is not zero.
