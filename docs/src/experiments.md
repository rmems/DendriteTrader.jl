# SNN Market-Microstructure Experiments

DendriteTrader is an experimental market-microstructure and paper-execution
laboratory. It evaluates whether spike-based models produce useful, calibrated
forecasts from causally available market events after declared latency, fill, fee,
and risk assumptions.

It is not a production HFT runtime, an authenticated exchange client, or a source of
financial advice. Venue-critical execution remains outside this Julia package.

## Experiment boundary

The research pipeline is intentionally decomposed:

```text
market events -> causal features -> spike encoder -> forecast model
              -> calibration -> policy -> paper simulator -> evidence artifacts
```

DendriteTrader owns finance-specific schemas, features, labels, policies, paper
execution, and experiment orchestration. Reusable neuron dynamics, plasticity, and
generic SNN training belong in dedicated neuromorphic packages and connect through
adapters. Deterministic low-latency IPC and real venue execution belong in separate
services.

## Scientific requirements

Every reported experiment must preserve:

- a chronological train/validation/test split with an embargo at least as long as
  the maximum feature or forecast horizon;
- training-only normalization and calibration;
- explicit event-time and physical-time horizons;
- non-SNN baselines evaluated on the same decisions and market events;
- declared fees, latency, fill, and queue assumptions;
- per-session metrics and aggregate uncertainty, not only one headline total;
- configuration, data hashes, code revision, seeds, environment, and model identity;
- negative and null findings;
- no credentials, wallet material, or live order submission.

## Evidence families

Experiments report four complementary groups of measurements:

1. Predictive: MCC, macro F1, balanced accuracy, and per-class precision/recall.
2. Calibration: Brier score, expected calibration error, and reliability bins.
3. Paper execution: net PnL, implementation shortfall, turnover, fill rate,
   inventory exposure, drawdown, and completed-transaction correctness.
4. Systems/SNN: encoding and inference latency percentiles, throughput, spike
   density, silent or saturated channels, memory, and a clearly labeled energy proxy
   or hardware measurement.

Classification performance alone is not evidence of an actionable strategy.

## Initial campaign

The first campaign compares a queue-imbalance rule, a linear classifier, a
uniform-time-constant LIF network, and a mixed-memory LIF network. All models consume
the same causal book-derived features and are evaluated at the same decision times.

The campaign starts with deterministic synthetic fixtures in CI. Real-data runs use
separately acquired data with a session manifest recording license, venue,
instrument, timestamp semantics, depth, parser revision, raw hashes, sequence-gap
policy, and known limitations. Raw licensed or large market data is not committed.

Zero-cost and zero-latency scenarios are diagnostics, not realistic claims. L2 data
may support an explicitly approximate queue model; queue-accurate claims require
suitable order-level data.

## Canonical replay input

The replay kernel accepts newline-delimited JSON containing `book_delta` and
`trade_print` events. Prices and sizes use integer ticks and units; floating-point
prices are deliberately excluded from this boundary. Every record identifies one
venue and instrument and carries positive exchange/receive nanosecond timestamps
plus a positive sequence number.

```json
{"type":"book_delta","venue":"SIM","instrument":"XYZ","exchange_ts_ns":1000,"receive_ts_ns":1010,"sequence":1,"side":"BID","price_ticks":100,"size_delta":10}
{"type":"trade_print","venue":"SIM","instrument":"XYZ","exchange_ts_ns":1001,"receive_ts_ns":1011,"sequence":2,"aggressor_side":"BUY","price_ticks":102,"size":3}
```

```julia
session = load_session_jsonl("session.jsonl")
book = OrderBookState(session.venue, session.instrument)
snapshots = replay!(book, session)
```

Replay is fail-closed by default: sequences must strictly increase without gaps,
exchange and receive timestamps cannot move backward, depth cannot become negative,
and an update cannot cross the book. Batch replay is transactional: any invalid
event leaves the destination book unchanged. A feed known to omit events or use
non-contiguous sequence values may use `ReplayPolicy(allow_sequence_gaps=true)`
explicitly; that assumption remains part of the `ReplaySession`. Trade prints
advance event time and sequence but do not invent unobserved changes to L2 depth.

## Causal dataset layer

`microstructure_features` emits one row only after both sides of the book exist. Each
row contains the integer spread, mid-price, size-weighted microprice, top-level
imbalance, and signed top-of-book order flow. The calculation reads the current and
immediately preceding complete snapshots only; it rejects mixed venues, mixed
instruments, and non-monotonic event streams. Sequence gaps are rejected by
default because signed order flow requires adjacent exchange events. Set
`allow_sequence_gaps=true` only when the input is intentionally an observed-event
stream.

`RollingZScore` is fit explicitly on a supplied training `FeatureFrame` and records
the final training sequence. `transform!` never updates those fitted parameters, so
validation and test observations cannot change the training normalization evidence.
`normalization_parameters` returns the feature order, means, scales, and fitting
boundary in JSON-serializable form.

`label_event_horizon` compares an anchor with the snapshot at the exact future event
offset in the original stream. It omits incomplete anchors or exact targets rather
than compressing time, and each `MovementTarget` records both sequences for
unambiguous alignment. Sequence gaps are rejected by default. Labels never cross the
supplied session boundary. `walk_forward_splits` constructs expanding training
windows with disjoint validation/test windows and explicit embargo gaps; it rejects
an embargo shorter than the declared maximum feature or label horizon.

## Tiny CPU baseline

This no-network, no-GPU example fits a stationary baseline on chronological training
data, then returns a normalized three-class forecast:

```julia
using DendriteTrader

rows = FeatureFrame([FeatureRow(10, 1, 1, 100, 100, -0.2, 0),
                     FeatureRow(20, 2, 1, 101, 101, 0.3, 1)])
model = fit!(StationaryModel(), rows, [MovementTarget(1, 2, 1, Up)])
forecast = only(predict!(model, FeatureFrame([rows[1]]), ForecastHorizon(1)))
```

`Forecast.probabilities` use `(Down, Flat, Up)` order. They are class probabilities,
not calibrated win probabilities, and must not be passed directly to Kelly sizing.

## Latency-aware paper simulation

`simulate!(portfolio, session, decide; config)` replays one `ReplaySession` as a
deterministic event-driven **paper** simulation. It never submits orders, reads
credentials, or touches a network, and its fills are hypothetical inferences from L2
data, not observed executions.

Four clocks are kept separate for every order: the time the information used by the
decision became observable (`info_available_ts_ns`, from the feed-delay model —
`ReceiveTimestampFeed` or `FixedFeedDelay`), the decision time, the activation time
(`decision + FixedLatency.order_entry_ns`), and each fill time (never earlier than
activation). Cancels take effect after `cancel_ns`, and fills become visible to the
decision function only after `report_ns`.

Zero latency is allowed only as a labelled diagnostic. If any of `order_entry_ns`,
`cancel_ns` or `report_ns` is zero, `assumptions["latency"]["diagnostic_zero_latency"]` is
`true` and `assumptions["latency"]["zero_latency_components"]` names the zero components;
`is_zero_latency_diagnostic(result)` reads the flag. All three trigger it because each
removes a delay that favours the strategy: zero order entry fills at the decision instant,
zero cancel withdraws orders before any venue event can reach them, and zero report shows
the decision its own fills immediately. The flag is part of `result_hash`, and such a run
must not be reported as evidence. Feed delay is recorded separately under
`assumptions["feed"]` and does not set this flag.

`decide(ctx::DecisionContext)` sees only: the decision time; the newest observable
event (`event`, its `info_sequence` and `info_exchange_ts_ns`); a private copy of the
observed book snapshot; the causal `microstructure_features` row for it; reported
inventory and cash; and reported working orders. Mutating `ctx.snapshot` cannot change
later features or fills.

The hard guarantee against label leakage is structural: `DecisionContext` has no label,
target, or outcome fields, and reading any other property throws. In addition, a
best-effort runtime scan refuses a decision closure or callable struct that captures
`MovementTarget` values within 4 nested levels (the closure's captured variable is
level 1). The scan does not see globals or deeper
nesting; it is a guard against accidental capture, not a sandbox.
`ForecastPolicy` is a minimal example that wires a fitted Task 4 forecast model into
long/flat IOC orders; it is not a strategy claim.

`L2QueueApproximation` is an explicitly approximate fill model (compare the
hftbacktest order-fill documentation). Its rules are copied into
`SimulationResult.assumptions`: marketable orders sweep displayed liquidity within
the limit; consumed displayed liquidity is not reused; resting orders join the back
of their level (or a seeded position with `queue_position = :random`, never ahead of an
earlier simulated order at that level); prints at the order's price advance the queue,
and a displayed-size decrease advances it only when the level becomes smaller than the
venue size still ahead; simulated orders at one level are first-in, first-out by join
order; a print walks the hit side from the best price to the print price, filling
better-priced queues first; quote-throughs fill better-priced resting orders first;
orders whose activation falls after the last replayed event expire unfilled; and there
is no market impact or matching-engine guarantee.

`FeeSchedule` applies one integer fee per fill (positive commission, negative rebate,
parts-per-million of notional, commissions rounded up). Declared taker slippage is in
the fill price and reported separately; neither is charged again.

`PaperPortfolio` is an integer evaluation state, not an authoritative ledger. In the
default `:long_flat` mode it follows the `metabolic-ledger` accounting contract
exactly (single instrument, inventory never negative, sells beyond inventory rejected
as `unsupported_short`, truncating cost allocation, full close takes remaining cost).
`:signed` mode is a Julia-only research extension; its results are labelled outside
the parity subset and `parity_document` refuses to export them. Marks use only the
venue mid at or before each step (rounded half a tick against the position); a
one-sided book yields a `:stale` mark and no prior mid yields `:missing` (no equity is
invented). `reconciliation_errors` independently re-derives cash, inventory, fees,
unrealized PnL, equity and drawdown at every step.

The vendored `metabolic-ledger.parity.v1` fixtures (with `PROVENANCE.json` recording
the source commit and SHA-256 of each file) are replayed by `run_parity_fixture`, and
`parity_document` emits a long/flat simulation in the same schema for the Rust
harness. `decision_records` and `fill_records` emit normalized JSON-ready records for
the trajectory export.

## Experiment runner and trajectory export

`load_experiment_config` reads a validated `dendritetrader.experiment.v1` TOML file
(dataset path and optional pinned hash, account, latency, feed, fill model, fees,
risk limits, policy, split sizes and outcome horizons). `run_experiment` executes it
end to end: it loads and hashes the replay session, builds a chronological
train/embargo/validation/embargo/test split over event positions, fits the declared
baseline model and the `RollingZScore` on **train rows only**, drives `simulate!`
with a wrapped decision function that may only act on the `evaluate_on` phase, and
emits the issue #76 trajectory export. `evaluate_on` is `test`, `validation_test`,
or `all`. An external policy can act on training observations in `all` mode for
in-sample diagnostics. The fitted forecast policy first becomes available after
training. The execution replay ends at the last test event. Any remaining input
events have phase `unused` and are excluded from execution.
`write_artifacts` writes the artifact set: `manifest.json`, `metrics.json`,
`predictions.jsonl`, `trajectory.jsonl`, `snn_trajectory.jsonl`,
`normalization.json` and `summary.md`. Each file is written atomically (unique
temp file then a no-clobber hard link) and the manifest — which records the SHA-256 of every other
artifact — is written last. Artifact paths must not already exist, so use a fresh output directory. A manifest whose hashes match the files on disk
marks a complete set. If publication is interrupted, retry into a fresh directory,
for example `julia --project=. scripts/run_experiment.jl config.toml fresh-output`.

Each `trajectory.jsonl` row is a `paper_trajectory_step` preserving
`market state -> signal -> decision -> paper action -> outcome`: the observed book
and causal feature row, the forecast or external signal, every intent with its
accept/reject record, the reported account state, and per-horizon outcomes
(`events`, `wall_ns`, `close`, `session_end`) carrying paper PnL in integer
subunits, return in parts-per-million of entry equity, window maximum drawdown,
and MAE/MFE in integer subunits. Rejected decisions — including orders the venue
refused at activation — appear as `rejected` / `rejected_at_activation` without
fabricated PnL. `snn_trajectory.jsonl` is the compact supervisor-training view:
phase, raw features, causal train-normalized features where available, offline train-normalized features, the signal, the decision target and per-horizon
paper PnL. The offline normalized field uses the complete training fit and is intended for offline model fitting. The compact export uses a null decision target when the policy did
not run and uses `cancel` for cancellation-only calls. Its outcomes only include
completed windows that end within the row's contiguous phase segment. For a
wall-clock reward, market replay must cover its deadline. The full trajectory
also reports later ledger endpoints, such as order expiry, without assuming
market data exists beyond the final venue event. The compact `outcome_end_ts_ns`
field records the sampled endpoint for each reward, including wall-clock windows
and `outcome_complete_ts_ns` records when the window becomes complete. Wall-clock windows are
resolved at the last ledger step at or before the requested deadline; all steps at an exact deadline are included. Full trajectory outcomes can cross phase
boundaries. Horizon aggregates summarize overlapping windows. The simulation
metrics report run-level PnL. `compare_experiments` compares independently
produced test-only runs after checking their shared data, split, risk, execution,
seed and horizon assumptions. A neural candidate can be supplied through the
external-policy callbacks; only qualified candidates should be compared.
Comparisons require a verifiable single OpenBLAS backend, its loaded library checksum,
thread count and attributed routine routing. Other backend configurations can run and
publish artifacts, but are rejected for comparison until their settings can be verified.
External callbacks must keep BLAS settings stable throughout a run. Endpoint snapshots
cannot detect temporary changes, and effective Julia package preferences are not recorded.
Before comparing external policies, independently verify their inference settings throughout
each run, including preferences and transient BLAS settings, and pass
`external_inference_settings_verified=true` to attest that verification. Comparisons reject
runs whose loaded package IDs or BLAS settings differ at their endpoints. Orders whose
activation would cross a phase boundary remain visible as pending until that boundary,
when they expire before activation. Run-level drawdown is sampled at
ledger steps, while horizon excursions also include the fill states retained in the audit.
Forecast scores include the multiclass Brier score and per-class error rates,
with validation and test reported separately. Overlapping window statistics are
not trade win rates. The manifest records code provenance (including
resolved dependency versions), dataset and result hashes, seeds,
split boundaries, normalization parameters, assumptions and diagnostic flags
(zero-latency, zero-cost); `run_id` and `core_hash` cover only the deterministic
core. `scripts/run_experiment.jl` is the CLI;
`experiments/configs/001_imbalance_baseline.toml` is the smallest runnable example.

## API reference

```@docs
BookDelta
TradePrint
BookSnapshot
ReplayPolicy
ReplaySession
OrderBookState
apply!
snapshot
best_bid
best_ask
spread_ticks
replay!
load_session_jsonl
FeatureRow
FeatureFrame
microstructure_features
RollingZScore
fit!
transform!
normalization_parameters
label_event_horizon
MovementTarget
ChronologicalSplit
walk_forward_splits
chronological_split
OutcomeHorizonSpec
ExperimentConfig
load_experiment_config
TrajectoryCall
ExperimentResult
run_experiment
write_artifacts
ForecastHorizon
Forecast
StationaryModel
ImbalanceRule
RidgeClassifier
DeltaEncoder
SpikeFrame
encode!
spike_density
reset_state!
OrderIntent
CancelIntent
RiskLimits
PaperOrder
OpenOrderView
FixedLatency
ReceiveTimestampFeed
FixedFeedDelay
FeeSchedule
L2QueueApproximation
Fill
ParityScale
PortfolioError
PaperPortfolio
apply_fill!
record_non_fill!
SimulationConfig
DecisionContext
DecisionRecord
LedgerPoint
SimulationMetrics
SimulationResult
simulate!
ForecastPolicy
reconciliation_errors
zero_latency_components
is_zero_latency_diagnostic
decision_records
fill_records
run_parity_fixture
parity_document
load_parity_fixture
PARITY_SCHEMA_ID
AuditRow
audit_dict
AbstractFeedDelay
activation_time
cancel_effective_time
available_time
fill_fee
notional_subunits
unrealized_pnl
weighted_cost_basis_ticks
in_parity_subset
reconciles
```

In `validation_test` mode the paper account and resting orders continue across phases.
Test rewards and metrics can therefore include exposure from validation actions; exports
label test rows with `prior_phase_exposure`, and metrics report the continuous exposure.
In `all` mode validation and embargo rows can also inherit exposure from earlier orders.
Use test-only runs for isolated held-out comparisons; `compare_experiments` requires them.

Experiment results retain top-of-book prices and sizes; external callbacks receive the full observed book during each decision. Reconstruct deeper levels by replaying the original input identified by the manifest's dataset hash and matching the audit event sequence. The audit alone is not a full-depth book history.

A `close` horizon ends when the anchored position becomes flat or reverses sign; a reversal closes the old position and opens a new one.
