# What to do when someone asks the assistant for analytics

Do not invent prices, returns, drawdowns, or indicators. Stop and work through these checks in order. If a check is not confirmed, say so. Do not guess.

## 1. Confirm the instrument and that a file is ingested

Ask which instrument and exchange the numbers are for.

If that instrument is missing, tell the user to create it first: symbol, name, currency, and exchange.

Then confirm that a daily price file or a tick trade file has already been imported for that instrument.

If nothing has been imported:

- Upload the daily file or the tick file from the upload panel.
- Wait until import finishes successfully.
- If rows were rejected, open the rejection list for that import and fix the source file.
- Do not answer with analytics until import has succeeded.

## 2. If a file is ingested but analytics has not been run

The assistant does not calculate analytics. After a successful import, the user still has to run the analytics APIs for the metric they want.

- Daily returns and maximum drawdown need a successful daily file import, then the returns or drawdown analytics API.
- Candles, SMA, EMA, MACD, Bollinger Bands, ATR, RSI, and Stochastic need a successful tick import, completed candle grouping, then the matching analytics API.

Tell the user to run those analytics APIs. Do not fill in numbers as if they had already run.

## 3. If ingestion is still in the queue

If import is queued, pending, or still processing, say that plainly.

- The file is not ready yet.
- Analytics cannot be read yet.
- Ask them to wait until import finishes, then run the analytics APIs.

Do not describe a chart, a return, or an indicator while the job is still in the queue.

## 4. After analytics has actually been run

Only then explain the platform's results. Leave early observations blank when there were not enough earlier bars. Blank is not zero.
