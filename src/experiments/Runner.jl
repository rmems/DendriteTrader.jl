# SPDX-License-Identifier: MIT OR Apache-2.0

# Task 6 experiment runner (DendriteTrader #76 / Linear RM-2118). One declared TOML
# configuration drives replay, train/validation/test split enforcement, optional
# baseline model fitting (train rows only), the Task 5 paper simulator, trajectory
# export, outcome labeling and the artifact set in `Artifacts.jl`.

"""
    TrajectoryCall

One decision-function invocation captured by `run_experiment`: the observable
market state, the signal the policy produced (if any), and the intents it
returned. `decision_id` matches the simulator's per-call counter and the
`:decision` `LedgerPoint` reference.
"""
struct TrajectoryCall
    decision_id::Int64
    decision_ts_ns::Int64
    info_sequence::Int64
    info_exchange_ts_ns::Int64
    event::MarketEvent
    snapshot::BookSnapshot
    features::Union{Nothing, FeatureRow}
    reported_inventory_lots::Int64
    reported_cash_subunits::Int64
    signal::Union{Nothing, Dict{String, Any}}
    open_orders::Vector{OpenOrderView}
    intents::Vector{Union{OrderIntent, CancelIntent}}
    phase_blocked::Vector{Union{OrderIntent, CancelIntent}}
end

TrajectoryCall(
    decision_id,
    decision_ts_ns,
    info_sequence,
    info_exchange_ts_ns,
    event,
    snapshot,
    features,
    inventory,
    cash,
    signal,
    intents,
) = TrajectoryCall(
    decision_id,
    decision_ts_ns,
    info_sequence,
    info_exchange_ts_ns,
    event,
    snapshot,
    features,
    inventory,
    cash,
    signal,
    OpenOrderView[],
    intents,
    Union{OrderIntent, CancelIntent}[],
)

"""
    ExperimentResult

Everything one `run_experiment` produced: the validated config, replay session and
causal snapshots, the chronological split and per-event phase tags, the
train-fitted normalizer and model, the `SimulationResult`, the captured decision
calls, and the derived trajectory / prediction / SNN rows plus metrics, manifest,
`run_id` and `core_hash`. `write_artifacts` serializes all of it.
"""
struct ExperimentResult
    config::ExperimentConfig
    session::ReplaySession
    snapshots::Vector{BookSnapshot}
    split::ChronologicalSplit
    phase::Vector{Symbol}
    eval_sequences::Vector{Int64}
    normalizer::RollingZScore
    model::Union{Nothing, AbstractForecastModel}
    simulation::SimulationResult
    calls::Vector{TrajectoryCall}
    trajectories::Vector{Dict{String, Any}}
    predictions::Vector{Dict{String, Any}}
    snn::Vector{Dict{String, Any}}
    metrics::Dict{String, Any}
    manifest::Dict{String, Any}
    run_id::String
    core_hash::String
    dataset_sha256::String
    dataset_resolved_path::String
    dataset_identity::Tuple{UInt64, UInt64}
    metadata_hash::String
    hashes_hash::String
end

_canon(x) = Simulation.canonical_json(x)

function _jsonl_digest(rows)
    ctx = SHA.SHA2_256_CTX()
    for row in rows
        SHA.update!(ctx, codeunits(_canon(row)))
        SHA.update!(ctx, UInt8[0x0a])
    end
    return bytes2hex(SHA.digest!(ctx))
end

function _build_model(config::ExperimentConfig)
    config.model === nothing && return nothing
    config.model == :stationary && return StationaryModel()
    config.model == :imbalance && return ImbalanceRule(config.imbalance_threshold)
    config.model == :ridge && return RidgeClassifier(config.ridge)
    throw(ArgumentError("unknown model $(config.model)"))
end

# Events between split ranges are embargo; events past the test range are not part
# of any split and are tagged `:unused` rather than mislabeled as embargo.
function _phase_tags(split::ChronologicalSplit, n::Int)
    phase = fill(:unused, n)
    for index in (last(split.train) + 1):(first(split.validation) - 1)
        phase[index] = :embargo
    end
    for index in (last(split.validation) + 1):(first(split.test) - 1)
        phase[index] = :embargo
    end
    for index in split.train
        phase[index] = :train
    end
    for index in split.validation
        phase[index] = :validation
    end
    for index in split.test
        phase[index] = :test
    end
    return phase
end

function _eval_sequences(events, split::ChronologicalSplit, evaluate_on::Symbol)
    evaluate_on == :all && return Set{Int64}(events[i].sequence for i in 1:last(split.test))
    indices = Int[]
    evaluate_on in (:validation_test, :validation) && append!(indices, collect(split.validation))
    evaluate_on == :validation || append!(indices, collect(split.test))
    return Set{Int64}(events[index].sequence for index in indices)
end

_package_root() = something(pkgdir(parentmodule(@__MODULE__)), dirname(dirname(@__DIR__)))

function _git(args...)
    try
        cmd = Cmd(["git", "-C", _package_root(), args...])
        return strip(read(cmd, String))
    catch
        return nothing
    end
end

# Hash and parse the same manifest bytes from the active experiment project.
function _dependency_provenance(project = Base.active_project())
    project === nothing && return (nothing, nothing)
    isfile(project) || return (nothing, nothing)
    manifest_path = Base.project_file_manifest_path(project)
    (manifest_path !== nothing && isfile(manifest_path)) || return (nothing, nothing)
    bytes = read(manifest_path)
    manifest_sha = bytes2hex(sha256(bytes))
    deps = try
        parsed = TOML.parse(String(bytes))
        Dict{String, Any}(
            name => [
                Dict(
                    "uuid" => get(entry, "uuid", nothing),
                    "version" => get(entry, "version", nothing),
                    "path" => get(entry, "path", nothing),
                    "git_tree_sha1" => get(entry, "git-tree-sha1", nothing),
                ) for entry in entries
            ] for (name, entries) in get(parsed, "deps", parsed) if
            entries isa AbstractVector && !isempty(entries)
        )
    catch
        nothing
    end
    return (deps, manifest_sha)
end

# Copy JSON-like callback data so subsequent callback calls cannot change past rows.
function _signal_payload(dict::AbstractDict)
    result = Dict{String, Any}()
    for (key, value) in dict
        key isa Union{AbstractString, Symbol} ||
            throw(ArgumentError("signal object keys must be strings or symbols"))
        name = String(key)
        haskey(result, name) && throw(ArgumentError("duplicate signal key $(name)"))
        result[name] = _signal_payload(value)
    end
    return result
end
_signal_payload(values::Union{AbstractVector, Tuple}) = [_signal_payload(value) for value in values]
_signal_payload(value::Union{Nothing, Bool, Integer, AbstractString, Symbol}) = value
function _signal_payload(value::AbstractFloat)
    number = Float64(value)
    isfinite(number) || throw(ArgumentError("signal floats must be finite Float64 values"))
    return number
end
_signal_payload(value) = throw(ArgumentError("unsupported signal value type $(typeof(value))"))

function _source_fingerprint()
    root = _package_root()
    source = joinpath(root, "src")
    paths = sort!([
        joinpath(dir, file) for (dir, _, files) in walkdir(source) for
        file in files if endswith(file, ".jl")
    ])
    entries = [
        Dict(
            "path" => replace(relpath(path, root), '\\' => '/'),
            "sha256" => bytes2hex(sha256(read(path))),
        ) for path in paths
    ]
    return bytes2hex(sha256(_canon(entries)))
end

function _is_stdlib_module(id, mod)
    if isdefined(Base, :is_stdlib)
        return getfield(Base, :is_stdlib)(id)
    end
    path = pathof(mod)
    (path === nothing || !isdefined(Sys, :STDLIB)) && return false
    return try
        relative = relpath(realpath(path), realpath(getfield(Sys, :STDLIB)))
        relative != ".." && !startswith(relative, ".." * string(Base.Filesystem.path_separator))
    catch
        false
    end
end

function _verified_extension(id, mod, loaded_modules, deps)
    extension_path = pathof(mod)
    extension_path === nothing && return false
    for (parent_id, parent) in loaded_modules
        parent_path = pathof(parent)
        parent_path === nothing && continue
        (haskey(deps, parent_id.name) || _is_stdlib_module(parent_id, parent)) || continue
        Base.get_extension(parent, Symbol(id.name)) === mod || continue
        root = dirname(dirname(parent_path))
        project_path = joinpath(root, "Project.toml")
        isfile(project_path) || continue
        project = TOML.parsefile(project_path)
        haskey(get(project, "extensions", Dict()), id.name) || continue
        relative = relpath(realpath(extension_path), realpath(root))
        (relative == ".." || startswith(relative, ".." * string(Base.Filesystem.path_separator))) &&
            continue
        return true
    end
    return false
end

function _loaded_dependencies_match(deps)
    deps === nothing && return false
    project = TOML.parsefile(joinpath(_package_root(), "Project.toml"))
    for (name, uuid) in project["deps"]
        entries = get(deps, name, nothing)
        entries === nothing && return false
        any(entry -> entry["uuid"] == uuid, entries) || return false
    end
    for (name, entries) in deps
        name == "DendriteTrader" && continue
        any(entry -> get(entry, "path", nothing) !== nothing, entries) && return false
    end
    loaded_modules = lock(Base.require_lock) do
        collect(Base.loaded_modules)
    end
    for (id, mod) in loaded_modules
        entries = get(deps, id.name, nothing)
        if entries === nothing
            (
                id.name == "DendriteTrader" ||
                _is_stdlib_module(id, mod) ||
                pathof(mod) === nothing ||
                _verified_extension(id, mod, loaded_modules, deps)
            ) && continue
            return false
        end
        matching = filter(entry -> entry["uuid"] == string(id.uuid), entries)
        isempty(matching) && return false
        loaded_path = pathof(mod)
        resolved_path = Base.locate_package(id)
        (
            loaded_path !== nothing &&
            resolved_path !== nothing &&
            isfile(loaded_path) &&
            isfile(resolved_path) &&
            Base.Filesystem.samefile(loaded_path, resolved_path)
        ) || return false
        version = Base.pkgversion(mod)
        any(
            entry -> entry["version"] === nothing || string(version) == entry["version"],
            matching,
        ) || return false
        if !_is_stdlib_module(id, mod) && id.name != "DendriteTrader"
            tree_hash = try
                bytes2hex(Pkg.GitTools.tree_hash(dirname(dirname(loaded_path))))
            catch
                return false
            end
            any(entry -> get(entry, "git_tree_sha1", nothing) == tree_hash, matching) ||
                return false
        end
    end
    return true
end

function _active_extensions(deps)
    loaded_modules = lock(Base.require_lock) do
        collect(Base.loaded_modules)
    end
    return deps === nothing ? String[] :
           sort([
        string(id.uuid) * ":" * id.name for (id, mod) in loaded_modules if !haskey(deps, id.name) &&
            !_is_stdlib_module(id, mod) &&
            pathof(mod) !== nothing &&
            _verified_extension(id, mod, loaded_modules, deps)
    ])
end

function _loaded_package_ids(deps)
    deps === nothing && return String[]
    loaded = lock(Base.require_lock) do
        collect(Base.loaded_modules)
    end
    return sort([
        string(id.uuid) * ":" * id.name for (id, _) in loaded if
        haskey(deps, id.name) && any(entry -> entry["uuid"] == string(id.uuid), deps[id.name])
    ])
end

function _code_provenance()
    root = realpath(_package_root())
    git_root = _git("rev-parse", "--show-toplevel")
    matching_root =
        git_root !== nothing && ispath(git_root) && Base.Filesystem.samefile(root, git_root)
    commit = matching_root ? _git("rev-parse", "HEAD") : nothing
    dirty = matching_root ? _git("status", "--porcelain") : nothing
    version = Base.pkgversion(parentmodule(@__MODULE__))
    deps, manifest_sha = _dependency_provenance()
    active_extensions = _active_extensions(deps)
    return Dict{String, Any}(
        "julia_version" => string(VERSION),
        "package" => "DendriteTrader",
        "package_version" => version === nothing ? nothing : string(version),
        "git_commit" => commit === nothing || isempty(commit) ? nothing : commit,
        "git_dirty" => dirty === nothing ? nothing : !isempty(dirty),
        "source_sha256" => _source_fingerprint(),
        "loaded_source_sha256" => _LOADED_SOURCE_SHA[],
        "loaded_project" => _LOADED_PROJECT[],
        "active_project" => Base.active_project(),
        "loaded_manifest_sha256" => _LOADED_MANIFEST_SHA[],
        "dependencies" => deps,
        "loaded_dependencies_match" => _loaded_dependencies_match(deps),
        "manifest_toml_sha256" => manifest_sha,
        "os" => String(Sys.KERNEL),
        "arch" => String(Sys.ARCH),
        "julia_threads" => Threads.nthreads(),
        "julia_interactive_threads" => Threads.nthreads(:interactive),
        "active_extensions" => active_extensions,
        "loaded_package_ids" => _loaded_package_ids(deps),
    )
end

function _zero_cost(fees::FeeSchedule, fill_model::L2QueueApproximation)
    return fees.maker_fee_ppm == 0 &&
           fees.taker_fee_ppm == 0 &&
           fees.per_fill_fee_subunits == 0 &&
           fill_model.taker_slippage_ticks == 0
end

function _outcome_aggregates(
    trajectories,
    horizons,
    phase_ends = fill(typemax(Int), length(trajectories)),
    ledger = nothing,
)
    aggregates = Dict{String, Any}()
    for spec in horizons
        outcomes = [
            row["outcome"]["horizons"][spec.name] for
            (row, phase_end) in zip(trajectories, phase_ends) if row["decision"]["evaluated"] &&
                (
                    isempty(get(row["decision"], "phase_blocked_intents", [])) ||
                    !isempty(get(row["decision"], "intents", []))
                ) &&
                row["phase"] in ("validation", "test") &&
                haskey(row["outcome"]["horizons"], spec.name) &&
                !(
                    !isempty(get(row["decision"], "intents", [])) && all(
                        intent -> get(intent, "action", "") == "cancel",
                        row["decision"]["intents"],
                    )
                ) &&
                (
                    !any(
                        intent -> get(intent, "action", "") == "submit",
                        get(row["decision"], "intents", []),
                    ) || row["outcome"]["horizons"][spec.name]["decision_fills"] > 0
                ) &&
                row["outcome"]["horizons"][spec.name]["end_step"] <= phase_end &&
                (
                    spec.kind != :wall_ns ||
                    ledger === nothing ||
                    phase_end >= length(ledger) ||
                    Int128(row["decision_ts_ns"]) + spec.ns < ledger[phase_end + 1].ts_ns
                ) &&
                row["outcome"]["horizons"][spec.name]["paper_pnl_subunits"] !== nothing
        ]
        isempty(outcomes) && continue
        fallback_count = count(o -> o["end_reason"] == "session_end_fallback", outcomes)
        uncovered_count =
            count(o -> o["end_reason"] == "horizon_reached" && !o["market_covered"], outcomes)
        stale_count = count(_stale_outcome, outcomes)
        outcomes = filter(
            o ->
                o["end_reason"] == "horizon_reached" && o["market_covered"] && !_stale_outcome(o),
            outcomes,
        )
        pnls = Float64.(getindex.(outcomes, "paper_pnl_subunits"))
        maes = Float64[
            o["max_adverse_excursion_subunits"] for
            o in outcomes if o["max_adverse_excursion_subunits"] !== nothing
        ]
        mfes = Float64[
            o["max_favorable_excursion_subunits"] for
            o in outcomes if o["max_favorable_excursion_subunits"] !== nothing
        ]
        aggregates[spec.name] = Dict{String, Any}(
            "count" => length(pnls),
            "mean_window_pnl_subunits" => isempty(pnls) ? nothing : sum(pnls) / length(pnls),
            "positive_window_fraction" =>
                isempty(pnls) ? nothing : count(>(0), pnls) / length(pnls),
            "mean_adverse_excursion_subunits" =>
                isempty(maes) ? nothing : sum(maes) / length(maes),
            "mean_favorable_excursion_subunits" =>
                isempty(mfes) ? nothing : sum(mfes) / length(mfes),
            "session_end_fallbacks" => fallback_count,
            "uncovered_windows" => uncovered_count,
            "stale_mark_windows" => stale_count,
        )
    end
    return aggregates
end

"""
    run_experiment(config::ExperimentConfig; decide = nothing, signal = nothing)
        -> ExperimentResult

Run one declared experiment end to end:

1. Hash and load the replay session; `data.sha256` pins the exact bytes parsed.
2. Build the chronological train/embargo/validation/embargo/test split over event
   positions; `evaluate_on` selects where the policy may act: `test`,
   `validation_test`, or `all` — `all` lets it act on every event including train
   and embargo (an in-sample/widened diagnostic, never the default).
3. Fit the optional baseline model on **train** snapshots/labels only and the
   `RollingZScore` on train feature rows only — validation and test rows are never
   visible to either fit (CLAUDE.md rule 5).
4. Drive `simulate!` through the wrapped policy: the signal (forecast or external)
   is recorded on every call; intents are only forwarded on evaluation sequences.
5. Emit the trajectory / prediction / SNN rows and the manifest. `run_id` and
   `core_hash` cover the config, dataset and output hashes only — never wall-clock.

Full trajectory outcomes can cross phase boundaries. The compact export only
includes outcome labels that end within the row's phase and only emits action
targets for evaluated calls. Model forecasts and fitted normalization are
available only after the training split. The execution replay ends at the last
test event, so observations beyond the split do not affect fills or valuation.

`policy.name = "external"` requires `decide`; `signal` is an optional callable
`ctx -> Union{Nothing, AbstractDict}` recorded next to every call. Nested dictionaries use string or symbol keys.
Vectors and tuples become arrays. Scalar values can be strings, symbols, booleans,
integers, finite Float64-representable floats, or `nothing`. Optional `producer`
and `checkpoint` fields are recorded in the manifest. Built-in
policies do not accept `decide`/`signal`.
"""
function run_experiment(config::ExperimentConfig; decide = nothing, signal = nothing)
    started_ns = time_ns()
    config = deepcopy(config)
    bytes2hex(sha256(_canon(config.source))) == config.source_hash ||
        throw(ArgumentError("configuration source changed after validation"))
    names = [h.name for h in config.horizons]
    isempty(names) && throw(ArgumentError("outcome horizons must not be empty"))
    any(isempty, names) && throw(ArgumentError("outcome horizon names must not be empty"))
    length(unique(names)) == length(names) ||
        throw(ArgumentError("outcome horizon names must be unique"))
    if config.policy == :forecast &&
       config.order_lots <= config.limits.max_order_lots &&
       min(config.policy_max_inventory_lots, config.limits.max_inventory_lots) >
       config.limits.max_order_lots
        throw(
            ArgumentError(
                "forecast full exits require max_order_lots at least policy max_inventory_lots",
            ),
        )
    end
    raw, dataset_resolved_path, dataset_identity = _read_experiment_input(config.session_path)
    dataset_sha = bytes2hex(sha256(raw))
    if config.session_sha256 !== nothing && config.session_sha256 != dataset_sha
        throw(
            ArgumentError(
                "data.sha256 mismatch: config pins $(config.session_sha256), file hashes to $dataset_sha",
            ),
        )
    end
    # Parse the same bytes the SHA-256 pin verified; reloading by path could pick
    # up a file swapped between hashing and parsing.
    session = load_session_jsonl(
        IOBuffer(raw);
        policy = ReplayPolicy(; allow_sequence_gaps = config.allow_sequence_gaps),
    )
    events = session.events
    n = length(events)
    split = chronological_split(
        n;
        train_size = config.train_size,
        validation_size = config.validation_size,
        test_size = config.test_size,
        embargo = config.embargo,
    )
    if last(split.test) < n &&
       events[last(split.test)].exchange_ts_ns == events[last(split.test) + 1].exchange_ts_ns
        throw(ArgumentError("the test cutoff splits a venue timestamp"))
    end
    for i in 1:(last(split.test) - 1)
        if (
            i in (
                last(split.train),
                first(split.validation) - 1,
                last(split.validation),
                first(split.test) - 1,
            )
        )
            events[i].exchange_ts_ns < events[i + 1].exchange_ts_ns ||
                throw(ArgumentError("phase boundary splits a venue timestamp"))
        end
    end
    for (left, right) in ((split.train, split.validation), (split.validation, split.test))
        events[last(left)].exchange_ts_ns < events[first(right)].exchange_ts_ns ||
            throw(ArgumentError("train, validation and test must have distinct timestamps"))
    end
    phase = _phase_tags(split, n)
    phase_by_sequence =
        Dict{Int64, Symbol}(events[index].sequence => phase[index] for index in 1:last(split.test))
    eval_set = _eval_sequences(events, split, config.evaluate_on)
    phase_deadlines = Dict{Int64, Int128}()
    deadline = Int128(typemax(Int64)) + 1
    for i in last(split.test):-1:1
        if i < last(split.test) && phase[i] != phase[i + 1]
            deadline = Int128(events[i + 1].exchange_ts_ns)
        end
        phase_deadlines[events[i].sequence] = deadline
    end

    execution_session =
        last(split.test) == n ? session :
        ReplaySession(events[1:last(split.test)]; policy = session.policy)
    snapshots =
        replay!(OrderBookState(session.venue, session.instrument), execution_session; depth = 1)
    frame = microstructure_features(snapshots; allow_sequence_gaps = config.allow_sequence_gaps)
    train_lo = events[first(split.train)].sequence
    train_hi = events[last(split.train)].sequence
    train_rows = [row for row in frame if train_lo <= row.sequence <= train_hi]

    normalizer = RollingZScore()
    if !isempty(train_rows)
        fit!(normalizer, FeatureFrame(train_rows))
    end

    function capture_blas_backend()
        blas_config = BLAS.get_config()
        blas_libraries = map(blas_config.loaded_libs) do lib
            path = try
                Base.Libc.Libdl.dlpath(lib.handle)
            catch
                nothing
            end
            digest = try
                path === nothing ? nothing : bytes2hex(open(sha256, path))
            catch
                nothing
            end
            Dict{String, Any}(
                "name" => basename(lib.libname),
                "interface" => String(lib.interface),
                "sha256" => digest,
                "active_forwards" => bytes2hex(lib.active_forwards),
            )
        end
        default_forward = BLAS.lbt_get_default_func()
        attributed = all((:ilp64, :lp64)) do interface
            all(enumerate(blas_config.exported_symbols)) do (index, symbol)
                tracked = any(blas_config.loaded_libs) do lib
                    lib.interface == interface &&
                        (
                            lib.active_forwards[div(index - 1, 8) + 1] &
                            (UInt8(1) << mod(index - 1, 8))
                        ) != 0
                end
                target = BLAS.lbt_get_forward(symbol, interface)
                tracked || target == C_NULL || target == default_forward
            end
        end
        blas_backend = Dict(
            "threads" => BLAS.get_num_threads(),
            "libraries" => blas_libraries,
            "all_forwards_attributed" => attributed,
            "thread_settings_verified" =>
                length(blas_libraries) == 1 &&
                occursin("openblas", lowercase(only(blas_libraries)["name"])),
        )
        return blas_backend
    end
    blas_backend = capture_blas_backend()
    initial_extensions = _active_extensions(first(_dependency_provenance()))
    initial_packages = _loaded_package_ids(first(_dependency_provenance()))
    model = _build_model(config)
    if model !== nothing
        isempty(train_rows) && throw(
            ArgumentError(
                "no complete-book feature rows inside the train split; cannot fit $(config.model)",
            ),
        )
        train_snapshots = snapshots[first(split.train):last(split.train)]
        labels = label_event_horizon(
            train_snapshots;
            horizon_events = config.horizon_events,
            threshold_ticks = config.label_threshold_ticks,
            allow_sequence_gaps = config.allow_sequence_gaps,
        )
        fit!(model, FeatureFrame(train_rows), labels)
    end

    horizon = ForecastHorizon(config.horizon_events)
    if config.policy == :forecast
        decide === nothing ||
            throw(ArgumentError("`decide` is not accepted for the built-in forecast policy"))
        signal === nothing ||
            throw(ArgumentError("`signal` is not accepted for the built-in forecast policy"))
    elseif config.policy == :external
        decide !== nothing || throw(ArgumentError("policy `external` requires a `decide` callable"))
        Simulation._assert_label_free(decide)
        signal === nothing || Simulation._assert_label_free(signal)
    elseif config.policy == :none
        decide === nothing || throw(ArgumentError("`decide` is not accepted for policy `none`"))
        signal === nothing || throw(ArgumentError("`signal` is not accepted for policy `none`"))
    else
        throw(ArgumentError("unknown policy $(config.policy)"))
    end

    function external_signal(ctx)
        value = signal(ctx)
        value === nothing && return nothing
        value isa AbstractDict ||
            throw(ArgumentError("`signal` must return nothing or an AbstractDict"))
        return _signal_payload(value)
    end

    decide_fn = if config.policy == :forecast
        (ctx, forecast) -> begin
            forecast === nothing && return nothing
            isempty(ctx.open_orders) || return nothing
            p_down, _, p_up = forecast.probabilities
            inventory = ctx.reported_inventory_lots
            if p_up >= config.threshold &&
               inventory + config.order_lots <= config.policy_max_inventory_lots
                return OrderIntent(
                    Buy,
                    config.order_lots,
                    first(first(ctx.snapshot.asks));
                    time_in_force = :ioc,
                    tag = "forecast_up",
                )
            elseif p_down >= config.threshold && inventory > 0
                return OrderIntent(
                    Sell,
                    inventory,
                    first(first(ctx.snapshot.bids));
                    time_in_force = :ioc,
                    tag = "forecast_down",
                )
            end
            return nothing
        end
    elseif config.policy == :external
        (ctx, _) -> decide(ctx)
    else
        (ctx, _) -> nothing
    end

    calls = TrajectoryCall[]
    previous_complete_sequence = nothing
    function wrapped(ctx::DecisionContext)
        reported_orders = deepcopy(ctx.open_orders)
        observed = ctx.snapshot
        snapshot = BookSnapshot(
            observed.venue,
            observed.instrument,
            observed.exchange_ts_ns,
            observed.receive_ts_ns,
            observed.sequence,
            observed.bids[1:min(end, 1)],
            observed.asks[1:min(end, 1)],
        )
        features = ctx.features
        if features !== nothing
            if previous_complete_sequence !== nothing && (
                (previous_complete_sequence <= train_hi < ctx.info_sequence) || (
                    previous_complete_sequence <=
                    events[last(split.validation)].sequence <
                    ctx.info_sequence
                )
            )
                features = nothing
            end
            previous_complete_sequence = ctx.info_sequence
        end
        policy_context = if features !== ctx.features
            DecisionContext(
                ctx.decision_ts_ns,
                ctx.info_sequence,
                ctx.info_exchange_ts_ns,
                ctx.event,
                ctx.snapshot,
                features,
                ctx.reported_inventory_lots,
                ctx.reported_cash_subunits,
                ctx.open_orders,
            )
        else
            ctx
        end
        forecast =
            if config.policy == :forecast && features !== nothing && ctx.info_sequence > train_hi
                only(predict!(model, FeatureFrame(FeatureRow[features]), horizon))
            else
                nothing
            end
        sig = if forecast !== nothing
            _forecast_dict(forecast, String(config.model))
        elseif config.policy == :external && signal !== nothing
            external_signal(deepcopy(policy_context))
        else
            nothing
        end
        requested =
            ctx.info_sequence in eval_set &&
            ctx.decision_ts_ns < phase_deadlines[ctx.info_sequence] ?
            _normalize_intents(decide_fn(policy_context, forecast)) :
            Union{OrderIntent, CancelIntent}[]
        intents = copy(requested)
        # Classify late actions for the export; the simulator preserves pending
        # orders until the phase boundary before expiring them.
        blocked = Union{OrderIntent, CancelIntent}[]
        filter!(intents) do intent
            delay =
                intent isa OrderIntent ? config.latency.order_entry_ns : config.latency.cancel_ns
            allowed =
                phase_deadlines[ctx.info_sequence] > typemax(Int64) ||
                Int128(ctx.decision_ts_ns) + delay < phase_deadlines[ctx.info_sequence]
            allowed || push!(blocked, intent)
            allowed
        end
        push!(
            calls,
            TrajectoryCall(
                Int64(length(calls) + 1),
                ctx.decision_ts_ns,
                ctx.info_sequence,
                ctx.info_exchange_ts_ns,
                ctx.event,
                snapshot,
                features,
                ctx.reported_inventory_lots,
                ctx.reported_cash_subunits,
                sig,
                reported_orders,
                intents,
                blocked,
            ),
        )
        return requested
    end

    portfolio = PaperPortfolio(
        session.instrument,
        config.initial_cash_subunits;
        scale = config.scale,
        mode = config.portfolio_mode,
    )
    sim_config = SimulationConfig(;
        latency = config.latency,
        feed = config.feed,
        fill_model = config.fill_model,
        fees = config.fees,
        limits = config.limits,
    )
    # End the execution replay at the test boundary. Keep the full input for provenance.
    result = simulate!(
        portfolio,
        execution_session,
        wrapped;
        config = sim_config,
        action_deadline = ctx -> phase_deadlines[ctx.info_sequence],
    )
    blas_backend["endpoint_snapshots_match"] = blas_backend == capture_blas_backend()
    venue_steps = Dict(
        point.ref => index for
        (index, point) in enumerate(result.ledger) if point.kind == :venue_event
    )
    segment_ends = Dict{Int64, Int}()
    # The executed test prefix defines terminal state. Unused events cannot
    # affect observations, labels, or settlement of the replayed prefix.
    segment_end = length(result.ledger)
    for i in last(split.test):-1:1
        if i < last(split.test) && phase[i] != phase[i + 1]
            segment_end = venue_steps[events[i + 1].sequence] - 1
        end
        segment_ends[events[i].sequence] = segment_end
    end

    # The simulator increments its decision counter once per wrapped call, so call i
    # pairs with the i-th `:decision` ledger point.
    decision_steps =
        [index for (index, point) in enumerate(result.ledger) if point.kind == :decision]
    length(decision_steps) == length(calls) ||
        throw(ErrorException("decision ledger and captured calls diverged"))
    records_by_decision = Dict{Int64, Vector{DecisionRecord}}()
    blocked_submits = Dict{Int64, Vector{DecisionRecord}}()
    blocked_cancels = Dict{Int64, Vector{DecisionRecord}}()
    for record in result.decisions
        delay = record.action == :submit ? config.latency.order_entry_ns : config.latency.cancel_ns
        if phase_deadlines[record.info_sequence] <= typemax(Int64) &&
           Int128(record.decision_ts_ns) + delay >= phase_deadlines[record.info_sequence]
            blocked = record.action == :submit ? blocked_submits : blocked_cancels
            push!(get!(blocked, record.decision_id, DecisionRecord[]), record)
            continue
        end
        push!(get!(records_by_decision, record.decision_id, DecisionRecord[]), record)
    end
    realized_by_fill = Dict{String, Int64}(
        row.fill_id => row.realized_pnl_delta for row in result.audit if row.fill_id !== nothing
    )
    inventory_by_fill = Dict{String, Int64}(
        row.fill_id => row.inventory_after for row in result.audit if row.fill_id !== nothing
    )
    snapshot_by_sequence = Dict(s.sequence => s for s in snapshots)
    marks_twice = Union{Nothing, Int128}[]
    last_mid = nothing
    for point in result.ledger
        if point.kind == :venue_event
            snap = snapshot_by_sequence[point.ref]
            if !isempty(snap.bids) && !isempty(snap.asks)
                last_mid = Int128(first(first(snap.bids))) + Int128(first(first(snap.asks)))
            end
        end
        push!(marks_twice, last_mid)
    end
    view = _outcome_view(
        result.ledger,
        result.fills,
        [
            order for
            order in result.orders if phase_deadlines[order.info_sequence] > typemax(Int64) ||
                Int128(order.decision_ts_ns) + config.latency.order_entry_ns <
                phase_deadlines[order.info_sequence]
        ],
        realized_by_fill,
        inventory_by_fill,
        Dict{String, Any}(row.fill_id => row for row in result.audit if row.fill_id !== nothing),
        config.scale,
        marks_twice,
    )
    placeholder_run_id = "run-pending"
    trajectories = Dict{String, Any}[]
    predictions = Dict{String, Any}[]
    snn = Dict{String, Any}[]
    recorded_receipts =
        Dict(event.sequence => event.receive_ts_ns for event in execution_session.events)
    for (index, call) in enumerate(calls)
        step = decision_steps[index]
        records = get(records_by_decision, call.decision_id, DecisionRecord[])
        call_phase = phase_by_sequence[call.info_sequence]
        evaluated =
            call.info_sequence in eval_set &&
            call.decision_ts_ns < phase_deadlines[call.info_sequence] &&
            config.policy != :none &&
            (config.policy != :forecast || call.signal !== nothing)
        push!(
            trajectories,
            _trajectory_row(
                call,
                call_phase,
                records,
                view,
                evaluated ? config.horizons : OutcomeHorizonSpec[],
                step,
                placeholder_run_id,
                evaluated,
            ),
        )
        blocked_records = get(blocked_submits, call.decision_id, DecisionRecord[])
        blocked_rows = filter(
            row -> row["action"] == "submit",
            trajectories[end]["decision"]["phase_blocked_intents"],
        )
        for (row, record) in zip(blocked_rows, blocked_records)
            order = result.orders[record.order_id]
            row["order_id"] = record.order_id
            row["accepted"] = record.accepted
            row["submission_reason"] = record.reason
            row["venue_status"] = String(order.status)
            row["venue_terminal_reason"] = order.terminal_reason
        end
        cancel_rows = filter(
            row -> row["action"] == "cancel",
            trajectories[end]["decision"]["phase_blocked_intents"],
        )
        for (row, record) in
            zip(cancel_rows, get(blocked_cancels, call.decision_id, DecisionRecord[]))
            row["accepted"] = record.accepted
            row["cancellation_reason"] = record.reason
        end
        all_records =
            vcat(records, blocked_records, get(blocked_cancels, call.decision_id, DecisionRecord[]))
        requested_intents = vcat(call.intents, call.phase_blocked)
        if !isempty(requested_intents)
            actions =
                unique(intent isa OrderIntent ? "submit" : "cancel" for intent in requested_intents)
            trajectories[end]["decision"]["action"] = length(actions) == 1 ? only(actions) : "mixed"
        end
        if isempty(call.intents) && !isempty(all_records)
            trajectories[end]["outcome"]["status"] =
                any(record -> record.accepted, all_records) ? "no_fill" : "rejected"
        elseif trajectories[end]["outcome"]["status"] == "rejected" &&
               any(record -> record.action == :submit && record.accepted, all_records)
            trajectories[end]["outcome"]["status"] = "no_fill"
        end
        if config.feed isa FixedFeedDelay
            trajectories[end]["market"]["recorded_receive_ts_ns"] =
                recorded_receipts[call.info_sequence]
        end
        push!(
            predictions,
            _prediction_row(
                call,
                call_phase,
                records,
                placeholder_run_id,
                step <= segment_ends[call.info_sequence],
            ),
        )
        predictions[end]["accepted"] = count(record -> record.accepted, all_records)
        predictions[end]["rejected"] = count(record -> !record.accepted, all_records)
        predictions[end]["action"] = trajectories[end]["decision"]["action"]
        push!(
            snn,
            _snn_row(
                call,
                call_phase,
                records,
                view,
                config.horizons,
                step,
                normalizer,
                placeholder_run_id,
                evaluated,
                step <= segment_ends[call.info_sequence],
                segment_ends[call.info_sequence],
                call.info_sequence > train_hi,
            ),
        )
    end

    # Validation orders and account state may persist into test in continuous runs.
    if config.evaluate_on != :test
        for row in snn
            row["prior_phase_exposure"] =
                row["phase"] == "test" ||
                (config.evaluate_on == :all && row["phase"] in ("validation", "embargo")) ||
                (
                    config.evaluate_on == :validation_test &&
                    row["phase"] == "embargo" &&
                    row["sequence_id"] > events[last(split.validation)].sequence
                )
        end
        for row in trajectories
            row["prior_phase_exposure"] =
                row["phase"] == "test" ||
                (config.evaluate_on == :all && row["phase"] in ("validation", "embargo")) ||
                (
                    config.evaluate_on == :validation_test &&
                    row["phase"] == "embargo" &&
                    row["info_sequence"] > events[last(split.validation)].sequence
                )
        end
    end

    # Deterministic identifiers over the deterministic core only. run_id comes from
    # the inputs, recorded signals and the simulation result hash; the trajectory artifact hash is then
    # taken over the final stamped rows (it cannot be a core input itself).
    core_hash = bytes2hex(
        sha256(
            _canon(
                Dict{String, Any}(
                    "schema" => EXPERIMENT_CONFIG_SCHEMA,
                    "config" => config.source,
                    "outcome_horizons" => _effective_horizons(config.horizons),
                    "dataset_sha256" => dataset_sha,
                    "simulation_result_hash" => result.result_hash,
                    "trajectory_unstamped_sha256" => _jsonl_digest(trajectories),
                    "compact_unstamped_sha256" => _jsonl_digest(snn),
                    "predictions_unstamped_sha256" => _jsonl_digest(predictions),
                ),
            ),
        ),
    )
    run_id = "run-" * first(core_hash, 16)
    for row in trajectories
        row["run_id"] = run_id
    end
    for row in predictions
        row["run_id"] = run_id
    end
    for row in snn
        row["run_id"] = run_id
    end
    # Hash exactly the bytes `write_artifacts` puts in trajectory.jsonl (the JSONL
    # payload, trailing newline included) so the manifest verifies the file.
    trajectory_sha = _jsonl_digest(trajectories)

    metrics = _experiment_metrics(
        config,
        result,
        calls,
        trajectories,
        phase,
        run_id,
        [segment_ends[c.info_sequence] for c in calls],
    )
    metrics["forecast_evaluation"] = _forecast_metrics(config, snapshots, phase, calls)
    manifest = _experiment_manifest(
        config,
        session,
        split,
        eval_set,
        normalizer,
        model,
        result,
        dataset_sha,
        trajectory_sha,
        core_hash,
        run_id,
        calls,
    )
    manifest["code"]["blas_backend"] = blas_backend
    manifest["code"]["extensions_unchanged"] =
        initial_extensions == manifest["code"]["active_extensions"]
    manifest["code"]["package_endpoints_match"] =
        initial_packages == manifest["code"]["loaded_package_ids"]
    if bytes2hex(sha256(_canon(_effective_horizons(config.horizons)))) !=
       config.source_horizons_hash
        manifest["reproduction"]["command"] = nothing
        manifest["reproduction"]["horizon_override"] = "Load the original config and restore the recorded effective horizons before running."
    end
    evaluated_ranges =
        config.evaluate_on == :test ? (split.test,) :
        config.evaluate_on == :validation_test ? (split.validation, split.test) :
        (
            split.train,
            (last(split.train) + 1):(first(split.validation) - 1),
            split.validation,
            (last(split.validation) + 1):(first(split.test) - 1),
            split.test,
        )
    if config.feed isa ReceiveTimestampFeed && any(evaluated_ranges) do range
        any(i -> events[i].receive_ts_ns == events[i].exchange_ts_ns, range)
    end
        for diagnostic in (metrics["diagnostics"], manifest["diagnostics"])
            push!(diagnostic["zero_latency_components"], "recorded_feed_delay_ns")
            diagnostic["diagnostic_zero_latency"] = true
        end
    end
    for diagnostic in (metrics["diagnostics"], manifest["diagnostics"])
        diagnostic["effective_zero_cost"] =
            !isempty(result.fills) &&
            all(f -> iszero(f.fee_subunits), result.fills) &&
            iszero(result.metrics.slippage_subunits)
    end
    manifest["timing"] = Dict("elapsed_ns" => time_ns() - started_ns)
    manifest["hashes"]["environment_sha256"] = bytes2hex(
        sha256(
            _canon(
                Dict(
                    "julia_version" => manifest["code"]["julia_version"],
                    "julia_threads" => manifest["code"]["julia_threads"],
                    "julia_interactive_threads" =>
                        manifest["code"]["julia_interactive_threads"],
                    "active_extensions" => manifest["code"]["active_extensions"],
                    "extensions_unchanged" => manifest["code"]["extensions_unchanged"],
                    "loaded_package_ids" => manifest["code"]["loaded_package_ids"],
                    "package_endpoints_match" => manifest["code"]["package_endpoints_match"],
                    "os" => manifest["code"]["os"],
                    "arch" => manifest["code"]["arch"],
                    "blas_backend" => manifest["code"]["blas_backend"],
                    "git_commit" => manifest["code"]["git_commit"],
                    "source_sha256" => manifest["code"]["source_sha256"],
                    "loaded_source_sha256" => manifest["code"]["loaded_source_sha256"],
                    "loaded_project" => manifest["code"]["loaded_project"],
                    "active_project" => manifest["code"]["active_project"],
                    "loaded_manifest_sha256" => manifest["code"]["loaded_manifest_sha256"],
                    "dependencies" => manifest["code"]["dependencies"],
                    "loaded_dependencies_match" =>
                        manifest["code"]["loaded_dependencies_match"],
                    "manifest_toml_sha256" => manifest["code"]["manifest_toml_sha256"],
                ),
            ),
        ),
    )
    manifest["hashes"]["splits_sha256"] = bytes2hex(sha256(_canon(manifest["splits"])))
    manifest["hashes"]["normalization_sha256"] =
        bytes2hex(sha256(_canon(manifest["normalization"])))
    manifest["hashes"]["horizons_sha256"] =
        bytes2hex(sha256(_canon(manifest["effective_outcome_horizons"])))
    manifest["hashes"]["assumptions_sha256"] = bytes2hex(sha256(_canon(result.assumptions)))
    manifest["hashes"]["snn_trajectory_sha256"] = _jsonl_digest(snn)
    manifest["hashes"]["predictions_sha256"] = _jsonl_digest(predictions)
    manifest["hashes"]["metrics_sha256"] = bytes2hex(sha256(_canon(metrics) * "\n"))
    return ExperimentResult(
        config,
        session,
        snapshots,
        split,
        phase,
        sort!(collect(eval_set)),
        normalizer,
        model,
        result,
        calls,
        trajectories,
        predictions,
        snn,
        metrics,
        manifest,
        run_id,
        core_hash,
        dataset_sha,
        dataset_resolved_path,
        dataset_identity,
        _metadata_hash(manifest),
        bytes2hex(sha256(_canon(manifest["hashes"]))),
    )
end

_metadata_hash(manifest) = bytes2hex(
    sha256(
        _canon(
            Dict(
                key => value for (key, value) in manifest if key ∉ (
                    "hashes",
                    "effective_outcome_horizons",
                    "normalization",
                    "assumptions",
                    "artifacts",
                )
            ),
        ),
    ),
)

_effective_horizons(horizons) = [
    Dict("name" => spec.name, "kind" => String(spec.kind), "n" => spec.n, "ns" => spec.ns) for
    spec in horizons
]

"""
    compare_experiments(results; external_inference_settings_verified=false)

Compare independently run test-only policies using identical replay bytes, split,
account, latency, execution assumptions, seeds and horizon definitions. Returns
each run's test forecast scores and paper simulation metrics. External and neural
policies may participate through the external callback interface. Missing forecast
scores are represented by `nothing`.

External policies require the caller to independently verify the inference settings
throughout each run and attest this with `external_inference_settings_verified=true`.
Package IDs and BLAS settings are sampled at the run endpoints, not continuously;
effective Julia preferences are not captured by the comparison contract.
"""
function compare_experiments(
    results::AbstractVector{ExperimentResult};
    external_inference_settings_verified = false,
)
    isempty(results) && throw(ArgumentError("at least one experiment is required"))
    if any(result -> result.config.policy == :external, results) &&
       external_inference_settings_verified !== true
        throw(ArgumentError("external inference settings require independent verification"))
    end
    function comparison_contract(result)
        bytes2hex(sha256(_canon(result.manifest["hashes"]))) == result.hashes_hash ||
            throw(ArgumentError("experiment checksums changed since the run"))
        _metadata_hash(result.manifest) == result.metadata_hash ||
            throw(ArgumentError("experiment metadata changed since the run"))
        bytes2hex(sha256(_canon(result.metrics) * "\n")) ==
        result.manifest["hashes"]["metrics_sha256"] ||
            throw(ArgumentError("experiment metrics changed since the run"))
        bytes2hex(sha256(_canon(result.simulation.assumptions))) ==
        result.manifest["hashes"]["assumptions_sha256"] ||
            throw(ArgumentError("experiment assumptions changed since the run"))
        bytes2hex(sha256(_canon(result.manifest["assumptions"]))) ==
        result.manifest["hashes"]["assumptions_sha256"] ||
            throw(ArgumentError("manifest assumptions changed since the run"))
        bytes2hex(sha256(_canon(result.manifest["normalization"]))) ==
        result.manifest["hashes"]["normalization_sha256"] ||
            throw(ArgumentError("experiment normalization changed since the run"))
        bytes2hex(sha256(_canon(result.manifest["effective_outcome_horizons"]))) ==
        result.manifest["hashes"]["horizons_sha256"] ||
            throw(ArgumentError("experiment horizons changed since the run"))
        environment = Dict(
            "julia_version" => result.manifest["code"]["julia_version"],
            "julia_threads" => result.manifest["code"]["julia_threads"],
            "julia_interactive_threads" => result.manifest["code"]["julia_interactive_threads"],
            "active_extensions" => result.manifest["code"]["active_extensions"],
            "extensions_unchanged" => result.manifest["code"]["extensions_unchanged"],
            "loaded_package_ids" => result.manifest["code"]["loaded_package_ids"],
            "package_endpoints_match" => result.manifest["code"]["package_endpoints_match"],
            "os" => result.manifest["code"]["os"],
            "arch" => result.manifest["code"]["arch"],
            "blas_backend" => result.manifest["code"]["blas_backend"],
            "git_commit" => result.manifest["code"]["git_commit"],
            "source_sha256" => result.manifest["code"]["source_sha256"],
            "loaded_source_sha256" => result.manifest["code"]["loaded_source_sha256"],
            "loaded_project" => result.manifest["code"]["loaded_project"],
            "active_project" => result.manifest["code"]["active_project"],
            "loaded_manifest_sha256" => result.manifest["code"]["loaded_manifest_sha256"],
            "dependencies" => result.manifest["code"]["dependencies"],
            "loaded_dependencies_match" => result.manifest["code"]["loaded_dependencies_match"],
            "manifest_toml_sha256" => result.manifest["code"]["manifest_toml_sha256"],
        )
        environment["loaded_dependencies_match"] ||
            throw(ArgumentError("loaded dependencies differ from active manifest"))
        environment["extensions_unchanged"] ||
            throw(ArgumentError("active package extensions changed during the run"))
        environment["package_endpoints_match"] ||
            throw(ArgumentError("loaded packages differ between run endpoints"))
        environment["blas_backend"]["all_forwards_attributed"] ||
            throw(ArgumentError("BLAS contains unattributed routine targets"))
        environment["blas_backend"]["endpoint_snapshots_match"] ||
            throw(ArgumentError("BLAS endpoint configurations differ"))
        environment["blas_backend"]["thread_settings_verified"] &&
        all(lib -> lib["sha256"] !== nothing, environment["blas_backend"]["libraries"]) ||
            throw(ArgumentError("BLAS backend or thread settings cannot be verified"))
        environment["loaded_project"] == environment["active_project"] &&
        environment["loaded_manifest_sha256"] == environment["manifest_toml_sha256"] ||
            throw(ArgumentError("loaded dependency environment differs from active project"))
        environment["loaded_source_sha256"] !== nothing &&
        environment["source_sha256"] == environment["loaded_source_sha256"] ||
            throw(ArgumentError("loaded source differs from source on disk"))
        bytes2hex(sha256(_canon(environment))) == result.manifest["hashes"]["environment_sha256"] ||
            throw(ArgumentError("experiment environment changed since the run"))
        comparison_environment = deepcopy(environment)
        delete!(comparison_environment, "loaded_project")
        delete!(comparison_environment, "active_project")
        delete!(comparison_environment, "loaded_manifest_sha256")
        delete!(comparison_environment, "manifest_toml_sha256")
        dependencies = comparison_environment["dependencies"]
        if dependencies !== nothing && haskey(dependencies, "DendriteTrader")
            for entry in dependencies["DendriteTrader"]
                entry["path"] = nothing
            end
        end
        config = result.config
        return _canon(
            Dict(
                "dataset" => result.dataset_sha256,
                "environment" => comparison_environment,
                "simulation" => result.simulation.assumptions,
                "initial_cash_subunits" => result.simulation.initial_cash_subunits,
                "seed" => string(config.seed),
                "split" =>
                    [config.train_size, config.validation_size, config.test_size, config.embargo],
                "horizon_events" => config.horizon_events,
                "outcomes" => result.manifest["effective_outcome_horizons"],
            ),
        )
    end
    all(r -> r.config.evaluate_on == :test, results) ||
        throw(ArgumentError("comparisons require test-only evaluation"))
    forecast_thresholds =
        [r.config.label_threshold_ticks for r in results if r.config.policy == :forecast]
    (
        isempty(forecast_thresholds) ||
        all(t -> t == first(forecast_thresholds), forecast_thresholds)
    ) || throw(ArgumentError("experiment label thresholds must match"))
    reference = comparison_contract(first(results))
    all(r -> comparison_contract(r) == reference, results) ||
        throw(ArgumentError("experiment inputs and evaluation assumptions must match"))
    return [
        Dict(
            "run_id" => r.run_id,
            "policy" => String(r.config.policy),
            "model" => r.config.model === nothing ? nothing : String(r.config.model),
            "signal_sources" => deepcopy(r.manifest["policy"]["signal_sources"]),
            "initial_cash_subunits" => r.simulation.initial_cash_subunits,
            "simulation" => deepcopy(r.metrics["simulation"]),
            "diagnostics" => deepcopy(r.metrics["diagnostics"]),
            "forecast_evaluation" =>
                r.metrics["forecast_evaluation"] === nothing ? nothing :
                deepcopy(r.metrics["forecast_evaluation"]["test"]),
            "test_outcomes" => deepcopy(r.metrics["outcomes"]["test"]),
        ) for r in results
    ]
end

function _count_symbols(values)
    counts = Dict{String, Any}()
    for value in values
        key = String(value)
        counts[key] = get(counts, key, 0) + 1
    end
    return counts
end

# Score only forecasts whose anchors and targets both lie in the same holdout.
function _forecast_metrics(config, snapshots, phase, calls)
    config.policy == :forecast || return nothing
    config.horizon_events < length(snapshots) || return nothing
    labels = label_event_horizon(
        snapshots;
        horizon_events = config.horizon_events,
        threshold_ticks = config.label_threshold_ticks,
        allow_sequence_gaps = config.allow_sequence_gaps,
    )
    phases = Dict(snapshots[i].sequence => phase[i] for i in eachindex(snapshots))
    target_times = Dict(snapshot.sequence => snapshot.exchange_ts_ns for snapshot in snapshots)
    targets = Dict(label.anchor_sequence => label for label in labels)
    classes = ("down", "flat", "up")
    results = Dict{String, Any}()
    for selected_phase in (:validation, :test)
        confusion = zeros(Int, 3, 3)
        brier = 0.0
        count = 0
        zero_delay_anchors = 0
        for call in calls
            call.signal === nothing && continue
            label = get(targets, call.info_sequence, nothing)
            label === nothing && continue
            current_phase = get(phases, call.info_sequence, :unused)
            current_phase == selected_phase || continue
            get(phases, label.target_sequence, :unused) == current_phase || continue
            target_times[label.target_sequence] > call.decision_ts_ns || continue
            actual = Int(label.label) + 2
            probabilities = [call.signal["probabilities"][key] for key in classes]
            predicted = argmax(probabilities)
            confusion[actual, predicted] += 1
            brier += sum((probabilities[i] - (i == actual))^2 for i in 1:3)
            count += 1
            zero_delay_anchors += call.event.receive_ts_ns == call.event.exchange_ts_ns
        end
        results[String(selected_phase)] = Dict(
            "classes" => collect(classes),
            "count" => count,
            "zero_delay_anchors" => zero_delay_anchors,
            "confusion_matrix" => [collect(confusion[i, :]) for i in 1:3],
            "multiclass_brier" => count == 0 ? nothing : brier / count,
            "false_positive_rates" => [
                count == sum(confusion[i, :]) ? nothing :
                sum(confusion[j, i] for j in 1:3 if j != i) / (count - sum(confusion[i, :])) for i in 1:3
            ],
            "false_negative_rates" => [
                sum(confusion[i, :]) == 0 ? nothing :
                sum(confusion[i, j] for j in 1:3 if j != i) / sum(confusion[i, :]) for
                i in 1:3
            ],
        )
    end
    return results
end

function _outcomes_by_phase(trajectories, horizons, phase_ends, ledger = nothing)
    return Dict(
        phase_name => _outcome_aggregates(
            trajectories[findall(row -> row["phase"] == phase_name, trajectories)],
            horizons,
            phase_ends[findall(row -> row["phase"] == phase_name, trajectories)],
            ledger,
        ) for phase_name in ("validation", "test")
    )
end

function _experiment_zero_latency_components(config)
    components = zero_latency_components(config.latency)
    config.feed isa FixedFeedDelay &&
        config.feed.delay_ns == 0 &&
        push!(components, "feed_delay_ns")
    return components
end

function _experiment_metrics(config, result, calls, trajectories, phase, run_id, phase_ends)
    statuses = _count_symbols(Symbol(row["outcome"]["status"]) for row in trajectories)
    components = _experiment_zero_latency_components(config)
    diagnostics = Dict{String, Any}(
        "diagnostic_zero_latency" => !isempty(components),
        "zero_latency_components" => components,
        "diagnostic_zero_cost" => _zero_cost(config.fees, config.fill_model),
    )
    return Dict{String, Any}(
        "schema" => "dendritetrader.experiment_metrics.v1",
        "paper_only" => true,
        "test_evaluation_exposure" =>
            config.evaluate_on == :test ? "test_only_no_prior_policy_actions" :
            "continuous_prior_phase_orders_and_account",
        "run_id" => run_id,
        "name" => config.name,
        "events" => length(phase),
        "phases" => _count_symbols(phase),
        "decision_calls" => length(calls),
        "evaluated_calls" => count(row -> row["decision"]["evaluated"], trajectories),
        "decision_statuses" => statuses,
        "simulation" => merge(
            Simulation._metrics_dict(result.metrics),
            Dict("drawdown_sampling" => "ledger_steps"),
        ),
        "outcomes" => _outcomes_by_phase(trajectories, config.horizons, phase_ends, result.ledger),
        "reconciliation_errors" => reconciliation_errors(result),
        "diagnostics" => diagnostics,
    )
end

function _experiment_manifest(
    config,
    session,
    split,
    eval_set,
    normalizer,
    model,
    result,
    dataset_sha,
    trajectory_sha,
    core_hash,
    run_id,
    calls,
)
    signal_sources = Dict{String, Any}[]
    for call in calls
        call.signal === nothing && continue
        source = Dict(
            key => call.signal[key] for
            key in ("producer", "checkpoint") if haskey(call.signal, key)
        )
        isempty(source) || push!(signal_sources, source)
    end
    unique!(signal_sources)
    events = session.events
    range_dict(range) = Dict{String, Any}(
        "indices" => [first(range), last(range)],
        "sequences" => [events[first(range)].sequence, events[last(range)].sequence],
        "exchange_ts_ns" =>
            [events[first(range)].exchange_ts_ns, events[last(range)].exchange_ts_ns],
        "size" => length(range),
    )
    normalization = if normalizer.fitted
        params = normalization_parameters(normalizer)
        params["fitted"] = true
        params["fit"] = "train split feature rows only"
        params
    else
        Dict{String, Any}(
            "fitted" => false,
            "reason" => "no complete-book feature rows inside the train split",
        )
    end
    model_dict =
        model === nothing ? nothing :
        Dict{String, Any}(
            "name" => String(config.model),
            "fitted" => model.fitted,
            "fitted_through_sequence" => model.fitted_through_sequence,
            "horizon_events" => model.horizon === nothing ? nothing : model.horizon.events,
            "fit_scope" => "train split only",
        )
    zero_latency = _experiment_zero_latency_components(config)
    return Dict{String, Any}(
        "schema" => "dendritetrader.experiment_manifest.v1",
        "paper_only" => true,
        "test_evaluation_exposure" =>
            config.evaluate_on == :test ? "test_only_no_prior_policy_actions" :
            "continuous_prior_phase_orders_and_account",
        "run_id" => run_id,
        "name" => config.name,
        "generated_utc" =>
            Dates.format(Dates.now(Dates.UTC), Dates.dateformat"yyyy-mm-ddTHH:MM:SSZ"),
        "code" => _code_provenance(),
        "config" => deepcopy(config.source),
        "config_path" => config.source_path,
        "initial_cash_subunits" => result.initial_cash_subunits,
        "dataset" => Dict{String, Any}(
            "path" => config.session_path,
            "sha256" => dataset_sha,
            "pinned_sha256" => config.session_sha256,
            "pin_verified" =>
                config.session_sha256 === nothing ? nothing : config.session_sha256 == dataset_sha,
            "venue" => String(session.venue),
            "instrument" => session.instrument,
            "n_events" => length(events),
            "first_exchange_ts_ns" => first(events).exchange_ts_ns,
            "last_exchange_ts_ns" => last(events).exchange_ts_ns,
            "allow_sequence_gaps" => config.allow_sequence_gaps,
        ),
        "seeds" => Dict{String, Any}(
            "experiment" => string(config.seed),
            "fill_model" => string(config.fill_model.seed),
        ),
        "splits" => Dict{String, Any}(
            "train" => range_dict(split.train),
            "validation" => range_dict(split.validation),
            "test" => range_dict(split.test),
            "embargo" => split.embargo,
            "evaluate_on" => String(config.evaluate_on),
            "eval_sequences" => sort!(collect(eval_set)),
            "note" => "indices are event positions; evaluate_on = \"all\" lets the policy act on train, embargo and validation rows as an in-sample diagnostic, and events past the test range are excluded from execution",
        ),
        "normalization" => normalization,
        "model" => model_dict,
        "policy" => merge(
            Dict{String, Any}("name" => String(config.policy), "signal_sources" => signal_sources),
            config.policy == :forecast ?
            Dict{String, Any}(
                "threshold" => config.threshold,
                "order_lots" => config.order_lots,
                "max_inventory_lots" => config.policy_max_inventory_lots,
            ) : Dict{String, Any}(),
        ),
        "outcome_horizons" => [
            Dict{String, Any}(
                "name" => spec.name,
                "kind" => String(spec.kind),
                "n" => spec.n,
                "ns" => spec.ns,
            ) for spec in config.horizons
        ],
        "assumptions" => deepcopy(result.assumptions),
        "diagnostics" => Dict{String, Any}(
            "diagnostic_zero_latency" => !isempty(zero_latency),
            "zero_latency_components" => zero_latency,
            "diagnostic_zero_cost" => _zero_cost(config.fees, config.fill_model),
        ),
        "reconciliation_errors" => reconciliation_errors(result),
        "hashes" => Dict{String, Any}(
            "core" => core_hash,
            "dataset_sha256" => dataset_sha,
            "simulation_result" => result.result_hash,
            "trajectory_sha256" => trajectory_sha,
        ),
        "effective_outcome_horizons" => _effective_horizons(config.horizons),
        "artifacts" => Dict{String, Any}(),
        "reproduction" => Dict{String, Any}(
            "command" =>
                config.policy == :external ? nothing :
                "julia --project=. scripts/run_experiment.jl <config.toml> <outdir>",
            "external_policy" =>
                config.policy == :external ?
                "Use run_experiment with the original decide and optional signal callbacks." :
                nothing,
            "determinism" => "core_hash covers the config document, dataset hash, effective outcome horizons, recorded signals, phase-blocked requests, unstamped exports and simulation result hash; trajectory_sha256 covers the stamped rows, and generated_utc is outside both",
        ),
        "disclaimer" => "Experimental research output on replayed data. Fills are L2 approximations. Not a production HFT runtime, profit claim or financial advice.",
    )
end
