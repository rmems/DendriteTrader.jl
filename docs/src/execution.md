# Execution

The core `DendriteTrader` module provides the execution engine, ZMQ signal listener, dYdX v4 REST client, price cache, and rate limiter.

## Signal Types

```@docs
DendriteTrader.TradeSide
DendriteTrader.TradeSignal
DendriteTrader.SignalEvent
DendriteTrader.ExecutionDecision
```

## Signal Validation and Processing

```@docs
DendriteTrader.validate_signal
DendriteTrader.latency_ns
DendriteTrader.passes_gate
```

## Execution Engine

```@docs
DendriteTrader.ExecutionEngine
DendriteTrader.DEFAULT_MAX_POSITION_FRACTION
DendriteTrader.execute_signal!
DendriteTrader.start!
DendriteTrader.stop!
DendriteTrader.events
DendriteTrader.fill_rate
DendriteTrader.portfolio_risk
DendriteTrader.load_config
DendriteTrader.load_history
DendriteTrader.close_log!
```

## File configuration

`load_config(path)` creates an `ExecutionEngine` from a flat TOML or YAML file.
Only the constructor keys below are accepted; omitted keys retain their defaults.

| Key | Type | Default |
|-----|------|---------|
| `confidence_threshold` | finite number in `[0, 1]` | `0.85` |
| `max_position_size` | positive finite number (absolute unit cap) | none (`Inf`) |
| `max_position_fraction` | positive finite number (projected per-ticker position notional ÷ the `account_balance` passed to `execute_signal!`; `run_backtest` passes its cash balance, which does not fall when a position opens (only commissions and realized PnL change it)) | `1.0` |
| `max_portfolio_exposure` | positive finite number (gross notional, all tickers) | none (`Inf`) |
| `payoff_ratio` | positive finite number | `1.5` |
| `log_file` | string or YAML `null` | no event log |
| `truncate` | boolean | `false` |

```toml
# engine.toml
confidence_threshold = 0.9
max_position_size = 25.0
payoff_ratio = 1.75
log_file = "events.jsonl"
truncate = true
```

```yaml
# engine.yaml
confidence_threshold: 0.9
max_position_size: 25.0
payoff_ratio: 1.75
log_file: events.jsonl
truncate: true
```

```julia
engine = load_config("engine.toml")
```

Unknown keys, non-mapping documents, and values with the wrong type throw an
`ArgumentError`; malformed TOML or YAML propagates its parser error. Relative
`log_file` paths are resolved from the directory containing the configuration
file.

## dYdX v4 REST Client

```@docs
DendriteTrader.DydxClient
DendriteTrader.DydxPrice
DendriteTrader.get_price
DendriteTrader.mid_price
DendriteTrader.spread_bps
```

## Rate Limiter

```@docs
DendriteTrader.RateLimiter
DendriteTrader.acquire!
DendriteTrader.set_rate!
```

## Price Cache

```@docs
DendriteTrader.PriceCache
DendriteTrader.get_cached
DendriteTrader.put_cached!
DendriteTrader.invalidate!
DendriteTrader.clear!
DendriteTrader.cache_size
DendriteTrader.is_fresh
```
