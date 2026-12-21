# SPDX-License-Identifier: MIT OR Apache-2.0

# Artifact writer for `run_experiment` output (Task 6 / issue #76). Every artifact
# is canonical JSON (or canonical-JSON lines), written atomically via a temp file
# then a no-clobber hard link. The manifest is written last and records the SHA-256 of every other
# artifact, so a result set verifies end to end.

const ARTIFACT_FILES = (
    "manifest.json",
    "metrics.json",
    "predictions.jsonl",
    "trajectory.jsonl",
    "snn_trajectory.jsonl",
    "normalization.json",
    "summary.md",
)

function _write_atomic(path::AbstractString, contents::AbstractString)
    mktemp(dirname(abspath(path))) do temporary, io
        write(io, contents) == ncodeunits(contents) || error("short artifact write")
        close(io)
        bytes2hex(open(sha256, temporary)) == bytes2hex(sha256(contents)) ||
            throw(ArgumentError("artifact contents changed while publishing"))
        # Linking publishes atomically and fails if any destination already exists,
        # including if the output path was redirected after preflight.
        Base.Filesystem.hardlink(temporary, path)
    end
    return nothing
end

function _write_jsonl_atomic(path, rows, expected)
    mktemp(dirname(abspath(path))) do temporary, io
        for row in rows
            bytes = codeunits(_canon(row))
            write(io, bytes) == length(bytes) || error("short artifact write")
            write(io, UInt8(0x0a))
        end
        close(io)
        bytes2hex(open(sha256, temporary)) == expected ||
            throw(ArgumentError("JSONL changed while publishing"))
        Base.Filesystem.hardlink(temporary, path)
    end
    return nothing
end

_jsonl(rows) = isempty(rows) ? "" : join((_canon(row) for row in rows), "\n") * "\n"

function _normalization_doc(result::ExperimentResult)
    snapshot = result.manifest["normalization"]
    snapshot["fitted"] || return Dict{String, Any}(
        "schema" => "dendritetrader.experiment_normalization.v1",
        "paper_only" => true,
        "run_id" => result.run_id,
        "fitted" => false,
        "reason" => "no complete-book feature rows inside the train split",
    )
    params = Dict(key => deepcopy(value) for (key, value) in snapshot if key ∉ ("fitted", "fit"))
    return Dict{String, Any}(
        "schema" => "dendritetrader.experiment_normalization.v1",
        "paper_only" => true,
        "run_id" => result.run_id,
        "fitted" => true,
        "fit_scope" => "train split feature rows only; never validation or test",
        "parameters" => params,
    )
end

function _summary_md(result::ExperimentResult)
    config = result.config
    metrics = result.simulation.metrics
    diagnostics = result.manifest["diagnostics"]
    lines = String[
        "# Experiment summary: $(config.name)",
        "",
        "- Run: `$(result.run_id)`",
        "- Core hash: `$(result.core_hash)`",
        "- Dataset: `$(config.session_path)` (sha256 `$(result.dataset_sha256)`)",
        "- Events: $(result.metrics["events"]); decisions: $(result.metrics["decision_calls"])",
        "- Split: train $(first(result.split.train)):$(last(result.split.train)), " * "validation $(first(result.split.validation)):$(last(result.split.validation)), " * "test $(first(result.split.test)):$(last(result.split.test)) " * "(event positions, embargo $(result.split.embargo)); evaluate_on `$(config.evaluate_on)`",
    ]
    if result.manifest["model"] !== nothing
        push!(
            lines,
            "- Model: `$(config.model)` fitted through sequence " *
            "$(result.manifest["model"]["fitted_through_sequence"]) (train split only)",
        )
    end
    push!(
        lines,
        "- Normalization: " * (
            result.manifest["normalization"]["fitted"] ?
            "RollingZScore fitted on train feature rows" : "not fitted (no train feature rows)"
        ),
    )
    append!(
        lines,
        [
            "",
            "## Diagnostics",
            "",
            "- Zero-latency components: " *
            (
                isempty(diagnostics["zero_latency_components"]) ? "none" :
                join(diagnostics["zero_latency_components"], ", ")
            ) *
            (diagnostics["diagnostic_zero_latency"] ? " — diagnostic run, not evidence" : ""),
            "- Zero-cost run (no fees or slippage): $(diagnostics["diagnostic_zero_cost"])" * (
                diagnostics["diagnostic_zero_cost"] ?
                " — diagnostic run, not a profitability claim" : ""
            ),
            "- All simulated fills cost-free: $(diagnostics["effective_zero_cost"])",
            "- Reconciliation errors: $(length(result.manifest["reconciliation_errors"]))",
        ],
    )
    append!(
        lines,
        [
            "",
            "## Simulation metrics",
            "",
            "- Orders submitted: $(metrics.orders_submitted) " *
            "(accepted $(metrics.orders_accepted), rejected $(metrics.orders_rejected), " *
            "cancelled $(metrics.orders_cancelled), expired $(metrics.orders_expired))",
            "- Fills: $(metrics.fills) ($(metrics.maker_fills) maker / $(metrics.taker_fills) taker), " *
            "fill rate $(round(metrics.fill_rate; digits = 4))",
            "- Turnover: $(metrics.turnover_subunits) subunits; fees: $(metrics.fees_subunits); " *
            "slippage: $(metrics.slippage_subunits)",
            "- Realized PnL: $(metrics.realized_pnl_subunits) subunits; " *
            "final equity: $(metrics.final_equity_subunits === nothing ? "unknown (no mark)" : metrics.final_equity_subunits); " *
            "ledger-step max drawdown: $(metrics.max_drawdown_subunits)",
        ],
    )
    push!(lines, "- Test evaluation exposure: `$(result.metrics["test_evaluation_exposure"])`")
    outcomes = result.metrics["outcomes"]
    if any(!isempty, values(outcomes))
        push!(
            lines,
            "",
            "## Overlapping outcome windows",
            "",
            "| phase | horizon | count | mean window PnL (subunits) | positive window fraction |",
            "|---|---|---|---|---|",
        )
        for phase in ("validation", "test"), name in sort!(collect(keys(outcomes[phase])))
            aggregate = outcomes[phase][name]
            escaped_name = replace(name, "|" => "\\|", '\n' => ' ', '\r' => ' ')
            push!(
                lines,
                "| $phase | $escaped_name | $(aggregate["count"]) | " *
                "$(aggregate["mean_window_pnl_subunits"] === nothing ? "n/a" : round(aggregate["mean_window_pnl_subunits"]; digits = 2)) | " *
                "$(aggregate["positive_window_fraction"] === nothing ? "n/a" : round(aggregate["positive_window_fraction"]; digits = 4)) |",
            )
        end
    end
    append!(
        lines,
        [
            "",
            "---",
            "",
            "Experimental research output on replayed data. Fills are L2 approximations. " *
            "Not a production HFT runtime, profit claim or financial advice.",
        ],
    )
    return join(lines, "\n") * "\n"
end

"""
    write_artifacts(result::ExperimentResult, dir) -> Vector{String}

Write the Task 6 artifact set under `dir` (created if needed): `manifest.json`,
`metrics.json`, `predictions.jsonl`, `trajectory.jsonl`, `snn_trajectory.jsonl`,
`normalization.json` and `summary.md`. Each file write is atomic (unique temp file
then no-clobber hard link) and `manifest.json` — which records the SHA-256 of every other
artifact under `"artifacts"` — is written last, so a manifest whose hashes match
the files on disk marks a complete set. Returns the written paths. If a process
is killed during publication, retry into a fresh output directory. The CLI accepts
an explicit output directory as its second argument.
"""
function write_artifacts(result::ExperimentResult, dir::AbstractString)
    mkpath(dir)
    output = realpath(dir)
    lock_path = joinpath(output, ".dendritetrader-write-lock")
    inputs = (
        (result.config.source_resolved_path, result.config.source_identity),
        (result.dataset_resolved_path, result.dataset_identity),
    )
    for name in (ARTIFACT_FILES..., basename(lock_path))
        destination = joinpath(output, name)
        (ispath(destination) || islink(destination)) &&
            name != basename(lock_path) &&
            throw(ArgumentError("artifact destination already exists: $(destination)"))
        candidate = ispath(destination) ? realpath(destination) : destination
        for (input, identity) in inputs
            same_path =
                Sys.iswindows() ? lowercase(candidate) == lowercase(input) : candidate == input
            aliases_input = if ispath(destination)
                info = stat(destination)
                (UInt64(info.device), UInt64(info.inode)) == identity
            else
                false
            end
            (same_path || aliases_input) && throw(
                ArgumentError("artifact destination overlaps experiment input: $(destination)"),
            )
        end
    end
    # Avoid racing a concurrent publisher during automatic stale-lock removal.
    return mkpidlock(lock_path; wait = false) do
        _publish_artifacts(result, output)
    end
end

function _snapshot_manifest(result::ExperimentResult)
    return ExperimentResult(
        (
            name in (:manifest, :metrics) ? deepcopy(getfield(result, name)) :
            getfield(result, name) for name in fieldnames(ExperimentResult)
        )...,
    )
end

function _publish_artifacts(result, output)
    result = _snapshot_manifest(result)
    bytes2hex(sha256(_canon(result.manifest["hashes"]))) == result.hashes_hash ||
        throw(ArgumentError("experiment checksums changed since the run; refusing to publish"))
    _metadata_hash(result.manifest) == result.metadata_hash ||
        throw(ArgumentError("experiment metadata changed since the run; refusing to publish"))
    hashes = result.manifest["hashes"]
    hashes["core"] == result.core_hash &&
    hashes["dataset_sha256"] == result.dataset_sha256 &&
    hashes["simulation_result"] == result.simulation.result_hash ||
        throw(ArgumentError("manifest identity hashes differ from the run"))
    written = Dict{String, String}()
    payloads = Dict{String, String}(
        "metrics.json" => _canon(result.metrics) * "\n",
        "normalization.json" => _canon(_normalization_doc(result)) * "\n",
        "summary.md" => _summary_md(result),
    )
    bytes2hex(sha256(_canon(result.manifest["assumptions"]))) ==
    result.manifest["hashes"]["assumptions_sha256"] ||
        throw(ArgumentError("manifest assumptions changed since the run; refusing to publish"))
    bytes2hex(sha256(_canon(result.manifest["effective_outcome_horizons"]))) ==
    result.manifest["hashes"]["horizons_sha256"] ||
        throw(ArgumentError("manifest horizons changed since the run; refusing to publish"))
    bytes2hex(sha256(_canon(result.manifest["normalization"]))) ==
    result.manifest["hashes"]["normalization_sha256"] ||
        throw(ArgumentError("normalization changed since the run; refusing to publish"))
    environment = Dict(
        key => result.manifest["code"][key] for key in (
            "julia_version",
            "julia_threads",
            "julia_interactive_threads",
            "active_extensions",
            "extensions_unchanged",
            "loaded_package_ids",
            "package_endpoints_match",
            "os",
            "arch",
            "blas_backend",
            "git_commit",
            "source_sha256",
            "loaded_source_sha256",
            "loaded_project",
            "active_project",
            "loaded_manifest_sha256",
            "dependencies",
            "loaded_dependencies_match",
            "manifest_toml_sha256",
        )
    )
    bytes2hex(sha256(_canon(environment))) == result.manifest["hashes"]["environment_sha256"] ||
        throw(ArgumentError("manifest environment changed since the run; refusing to publish"))
    bytes2hex(sha256(_canon(result.manifest["splits"]))) ==
    result.manifest["hashes"]["splits_sha256"] ||
        throw(ArgumentError("manifest splits changed since the run; refusing to publish"))
    result.manifest["diagnostics"] == result.metrics["diagnostics"] ||
        throw(ArgumentError("manifest diagnostics differ from run metrics; refusing to publish"))
    streams = (
        ("trajectory.jsonl", result.trajectories, "trajectory_sha256"),
        ("snn_trajectory.jsonl", result.snn, "snn_trajectory_sha256"),
        ("predictions.jsonl", result.predictions, "predictions_sha256"),
    )
    bytes2hex(sha256(payloads["metrics.json"])) == hashes["metrics_sha256"] ||
        throw(ArgumentError("metrics changed since the run; refusing to publish"))
    for (name, rows, key) in streams
        _jsonl_digest(rows) == hashes[key] ||
            throw(ArgumentError("$name changed since the run; refusing to publish"))
    end
    artifact_hashes = Dict{String, Any}()
    for (name, payload) in payloads
        path = joinpath(output, name)
        _write_atomic(path, payload)
        written[name] = path
        artifact_hashes[name] = bytes2hex(sha256(payload))
    end
    for (name, rows, key) in streams
        path = joinpath(output, name)
        _write_jsonl_atomic(path, rows, hashes[key])
        written[name] = path
        artifact_hashes[name] = hashes[key]
    end
    # Write a copy so repeated calls recompute hashes instead of mutating the
    # result the caller may still hold.
    manifest = copy(result.manifest)
    manifest["artifacts"] = artifact_hashes
    manifest_path = joinpath(output, "manifest.json")
    _write_atomic(manifest_path, _canon(manifest) * "\n")
    written["manifest.json"] = manifest_path
    return [written[name] for name in ARTIFACT_FILES]
end
