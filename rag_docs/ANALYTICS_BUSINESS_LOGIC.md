# Analytics Guide

## Who calculates the numbers

The market data platform calculates every analytics figure. The assistant explains those results. It does not recalculate prices, returns, drawdowns, or indicators, and it does not invent a value when one is missing.

## Two market series

Keep these two series separate.

Daily bars come from imported daily files. Each bar is open, high, low, close, volume, and adjusted close when the file supplied one. Daily returns and maximum drawdown use this series only.

Candles come from tick trades. They are built for one-minute, five-minute, fifteen-minute, thirty-minute, hourly, and daily buckets. Moving averages, MACD, Bollinger Bands, ATR, RSI, and Stochastic use candles, including daily candles. A daily candle built from trades is not the same as an imported daily bar.

Aggregation turns stored trades into candles. It never overwrites imported daily bars. Empty trade intervals are omitted rather than stored as zero-volume bars. A late trade updates the existing candle.

## Shared reading rules

Ask for one instrument at a time, by its identifier, symbol, or name. If the same symbol or name is listed on more than one exchange, also name the exchange.

You can instead read analytics for a portfolio you own. Another person's portfolio is treated as missing. Shared candle history is readable by any signed-in user.

Indicator windows use event times. When both a start and an end are given, the end is on or after the start and the span is at most ten years. One indicator response reads at most ten thousand candles in range. Choose one timeframe: one minute, five minutes, fifteen minutes, thirty minutes, one hour, or one day.

Open candles are left out unless you ask to include incomplete bars. When a start time is set, earlier candles are used only to warm up the calculation and are not shown as result rows.

Warm-up observations are unavailable, not zero. Values are computed on each read, so a candle corrected by a late tick appears on the next request.

Daily bar analytics use calendar dates, not a candle timeframe.

## Imported daily bars

A daily file maps to one bar per exchange, symbol, and trading date. Rows that cannot be mapped, break the open-high-low-close relationship, or have negative volume are rejected. An identical bar already stored is a duplicate and is not inserted again. A different value for the same exchange, symbol, and date is a conflict: the stored bar is kept. Analytics never see rejected rows.

### Daily returns

Simple return is the fractional change from the previous close. 0.02 means 2%. Log return is the logarithm of the same close ratio. Also a fraction, not a percentage.

Observations are ordered by trading date for one instrument. The first date stays unavailable when no earlier valid close exists. These returns are not computed from trade candles.

### Maximum drawdown

Drawdown uses imported daily closes. Adjusted close is preferred when it is present. Trade candles are not used. Dividends and splits are not modelled unless those adjusted closes were supplied.

The running peak starts at the first valid close inside the requested period. Closes before the start date are not a peak. That first valid close has drawdown zero because it is the peak. Later drawdown is a negative fraction: −0.25 means −25%. Each date has a drawdown and a peak, plus a period-level maximum drawdown.

## Tick trades and candles

Tick files become trades. A repeated trade is not inserted again. Rejected tick rows are not trades.

After trades are accepted, candle aggregation is scheduled. Empty files do not add trades. Aggregation recomputes affected buckets from stored trades. A late trade updates the existing candle.

Intraday buckets are fixed UTC intervals. Daily buckets run midnight to midnight in the exchange timezone, which is the exchange-local calendar day, not the official session open and close.

Volume is the sum of trade quantities. Trades that share a timestamp are ordered so the candle open and close are stable.

You can request aggregation for one instrument and one or more timeframes, optionally limited to a time range. Candles stay empty until that run has persisted them.

## Indicators on candles

Windows count stored candles in timeframe order. Omitted empty intervals are not observations. Calendar gaps do not insert bars.

### Simple moving average

The arithmetic mean of candle closes. The window is an integer from 2 through 500. The default is 20. The result is a price. A date is unavailable until the window has that many closes.

### Exponential moving average

Same window bounds and the same default of 20. The first value is the simple average of the first full window. Later values are the exponential update of candle closes. The result is a price.

### MACD

Returns the MACD line, the signal average, and the histogram. Fast, slow, and signal periods are each from 2 through 500. Defaults are 12, 26, and 9. The fast period must be shorter than the slow period. The line and histogram are price differences, not returns and not percentages.

### Bollinger Bands

Computed from candle closes with a population standard deviation. Window defaults to 20. The band width multiplier defaults to 2 and must sit between 0.1 and 5. The result has middle, upper, lower, and width. Width is unavailable when the middle is zero. This is not an annualized return volatility.

### Average true range

ATR is in price units. The first bar's true range is high minus low when no previous close exists. ATR is seeded as the mean of the first window of true ranges, then smoothed. Window defaults to 14 and must sit between 2 and 500.

### Relative strength index

RSI uses smoothed average gain and average loss of candle closes. The result is on a 0–100 scale. Window defaults to 14. 100 when there is no loss, 0 when there is no gain, and 50 when both are zero. Incomplete windows stay unavailable.

### Stochastic

%K places the close inside the lookback high-low range. %D is the simple moving average of %K. Window defaults to 14 and the signal period defaults to 3. A high-low range of zero makes %K unavailable. It does not become zero or 50.

## Combined overview

An overview can return several metrics together. The default set is the simple moving average, returns, and drawdown. The moving average still comes from trade candles and needs a timeframe. Returns and drawdown still come from imported daily bars and use calendar dates.

## Not available

Volume indicators, price-action indicators, and statistical indicators are later work. There is no annualized sample-volatility series and no close-only summary of count, minimum, maximum, and average. Do not describe those as available results.

Validation-rule documents for daily bars or ticks are not applied during ingestion and are not analytics.

## How to talk about the numbers

- Name the metric, the series (imported daily bars or trade candles), the instrument, the exchange, and the date or timeframe window.
- Keep imported daily bars and trade-derived candles apart, including when both use a one-day step.
- Quote the stored value. Convert a fraction to a percentage only with an explicit label.
- Leave unavailable values as unavailable. Do not replace warm-up, a missing prior close, a zero Bollinger middle, or a zero stochastic range with zero.
- State drawdown as a negative fraction from the in-range peak. Mention adjusted close when that is the series used.
- State SMA and EMA as prices, MACD as a price difference, ATR as a price, Bollinger width as a price distance, and RSI as a 0–100 index.
- Say that Bollinger uses population standard deviation. Do not call it a forecast or an annualized volatility.
- Say that empty trade intervals are omitted, so an indicator window counts stored candles.
- Say that open candles are excluded unless incomplete bars were requested.
- Do not compare symbols or windows without stating both scopes.
