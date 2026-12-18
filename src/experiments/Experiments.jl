# SPDX-License-Identifier: MIT OR Apache-2.0

"""
    Experiments

Research experiment tooling: chronological train/validation/test splits
(`ChronologicalSplit`, `walk_forward_splits`, `chronological_split`) and the Task 6
experiment runner (`load_experiment_config`, `run_experiment`, `write_artifacts`)
that produces the issue #76 paper-trading trajectory export, outcome labels,
manifest and SNN-ready rows. Included after `Simulation` because it drives it.
"""
module Experiments

using Dates
using FileWatching.Pidfile: mkpidlock
using JSON
using LinearAlgebra
using Pkg
using SHA
using TOML
using ..DendriteTrader: Buy, Sell, fit!, Simulation
using ..DendriteTrader.Market:
    MarketEvent,
    BookDelta,
    BookSnapshot,
    OrderBookState,
    ReplayPolicy,
    ReplaySession,
    replay!,
    load_session_jsonl
using ..DendriteTrader.Features:
    FeatureRow,
    FeatureFrame,
    RollingZScore,
    microstructure_features,
    label_event_horizon,
    transform!,
    normalization_parameters
using ..DendriteTrader.Models:
    AbstractForecastModel,
    ForecastHorizon,
    Forecast,
    predict!,
    StationaryModel,
    ImbalanceRule,
    RidgeClassifier
using ..DendriteTrader.Simulation:
    AbstractFeedDelay,
    CancelIntent,
    DecisionContext,
    DecisionRecord,
    FeeSchedule,
    Fill,
    FixedLatency,
    FixedFeedDelay,
    L2QueueApproximation,
    LedgerPoint,
    OrderIntent,
    OpenOrderView,
    PaperOrder,
    PaperPortfolio,
    ParityScale,
    ReceiveTimestampFeed,
    RiskLimits,
    SimulationConfig,
    SimulationResult,
    simulate!,
    reconciliation_errors,
    zero_latency_components,
    is_zero_latency_diagnostic

export ChronologicalSplit, walk_forward_splits, chronological_split
export OutcomeHorizonSpec, ExperimentConfig, load_experiment_config
export TrajectoryCall, ExperimentResult, run_experiment, write_artifacts, compare_experiments

include("Splits.jl")
include("Config.jl")
include("Runner.jl")
include("Trajectory.jl")
include("Artifacts.jl")

const _LOADED_SOURCE_SHA = Ref{Union{Nothing, String}}(nothing)
const _LOADED_PROJECT = Ref{Union{Nothing, String}}(nothing)
const _LOADED_MANIFEST_SHA = Ref{Union{Nothing, String}}(nothing)
function __init__()
    _LOADED_SOURCE_SHA[] = _source_fingerprint()
    _LOADED_PROJECT[] = Base.active_project()
    _, _LOADED_MANIFEST_SHA[] = _dependency_provenance()
end

end # module
