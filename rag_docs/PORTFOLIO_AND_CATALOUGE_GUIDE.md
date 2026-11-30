# Portfolio, Instrument & Ingestion Reference Guide

## 1. Resolving Portfolios, Instruments & Exchanges
- **Portfolios are user-owned and dynamic:** Users can create portfolios and attach instruments at any time. Always look up the user's current portfolios (`list_user_portfolios`) before answering questions about a named portfolio (such as *"Core book"*). Another user's portfolio is never visible.
- **Instruments and exchanges are shared master data:** Resolve company names or partial tickers via `search_instruments` and exchange codes via `list_exchanges` rather than guessing ticker symbols.
- **Disambiguation:** If a symbol exists on more than one exchange, ask the user which `exchange_code` (for example, `XNAS`, `XNYS`, `XLON`, or `XCME`) they want before running analytics. If a user has two portfolios with the same name, disambiguate using the portfolio ID.

## 2. Seeded Reference Catalog Examples
Common seeded instruments include:
- `ACME` — Acme Industrial (`XNAS`, equity, USD)
- `BETA` — Beta Markets (`XLON`, etf, EUR)
- `CHRP` — (`XCME`, equity, GBP)
- `DLTA` — (`XNYS`, equity, JPY)
- `EPSN` — (`XNAS`, crypto, CNY)
- `FBNK` — (`XLON`, equity, CHF)
- `GLXO` — (`XCME`, etf, USD)
- `HRZN` — (`XNYS`, equity, EUR)
- `INFX` — (`XNAS`, equity, GBP)
- `JVNL` — (`XLON`, crypto, JPY)

*(Always prefer live `search_instruments` results over this static list because new instruments may be added at any time.)*

## 3. When Analytics Results Are Empty
- **Missing daily bars (`returns`, `drawdown`):** Requires importing a daily OHLCV file (`POST /api/v1/ingestion/files/import/`).
- **Missing trade candles (`candles`, `sma`, `ema`, `macd`, `bollinger`, `atr`, `rsi`, `stochastic`):** Requires importing a tick trade file and running candle aggregation (`POST /api/v1/analytics/aggregations/`) for the requested instrument, exchange, timeframe, and time range.
- **Never invent missing numbers:** If an analytics response returns empty results or `null` warm-up values, state that clearly and explain which import or aggregation step is needed.