# SPDX-License-Identifier: MIT OR Apache-2.0

using Test
using JSON
using LinearAlgebra
using SHA
using TOML
using DendriteTrader

const _EXP_VENUE = :SIM
const _EXP_INSTRUMENT = "XYZ"

_exp_bd(seq, ts, side, price, size; recv = ts + 10) =
    BookDelta(_EXP_VENUE, _EXP_INSTRUMENT, ts, recv, seq, side, price, size)
_exp_tp(seq, ts, aggressor, price, size; recv = ts + 10) =
    TradePrint(_EXP_VENUE, _EXP_INSTRUMENT, ts, recv, seq, aggressor, price, size)

# Same 24-event session as experiments/data/tiny_session.jsonl: two-sided book
# throughout, trades on both sides, no crossing or level depletion below zero.
# Events are 50ns apart so an order decided on observation (recv = ts + 10) can
# activate (order_entry 5ns) while later venue events still remain.
function _exp_events()
    return MarketEvent[
        _exp_bd(1, 1000, Bid, 100, 10),
        _exp_bd(2, 1050, Ask, 102, 10),
        _exp_bd(3, 1100, Bid, 101, 5),
        _exp_tp(4, 1150, Buy, 102, 3),
        _exp_bd(5, 1200, Ask, 103, 8),
        _exp_bd(6, 1250, Bid, 100, -3),
        _exp_bd(7, 1300, Ask, 102, 4),
        _exp_tp(8, 1350, Buy, 103, 2),
        _exp_bd(9, 1400, Bid, 101, 6),
        _exp_bd(10, 1450, Ask, 104, 6),
        _exp_tp(11, 1500, Buy, 104, 4),
        _exp_bd(12, 1550, Bid, 100, 8),
        _exp_bd(13, 1600, Ask, 105, 5),
        _exp_tp(14, 1650, Sell, 103, 5),
        _exp_bd(15, 1700, Ask, 104, 3),
        _exp_bd(16, 1750, Bid, 101, -2),
        _exp_tp(17, 1800, Sell, 102, 4),
        _exp_bd(18, 1850, Bid, 101, 9),
        _exp_bd(19, 1900, Ask, 103, 7),
        _exp_bd(20, 1950, Bid, 100, -4),
        _exp_tp(21, 2000, Buy, 103, 6),
        _exp_bd(22, 2050, Ask, 104, 4),
        _exp_bd(23, 2100, Bid, 99, 6),
        _exp_bd(24, 2150, Ask, 105, 5),
    ]
end

function _exp_event_json(event::BookDelta)
    return """{"type":"book_delta","venue":"SIM","instrument":"XYZ","exchange_ts_ns":$(event.exchange_ts_ns),"receive_ts_ns":$(event.receive_ts_ns),"sequence":$(event.sequence),"side":"$(event.side == Bid ? "BID" : "ASK")","price_ticks":$(event.price_ticks),"size_delta":$(event.size_delta)}"""
end
function _exp_event_json(event::TradePrint)
    return """{"type":"trade_print","venue":"SIM","instrument":"XYZ","exchange_ts_ns":$(event.exchange_ts_ns),"receive_ts_ns":$(event.receive_ts_ns),"sequence":$(event.sequence),"aggressor_side":"$(event.aggressor_side == Buy ? "BUY" : "SELL")","price_ticks":$(event.price_ticks),"size":$(event.size)}"""
end

const _EXP_POLICY = """
name = "forecast"
model = "imbalance"
horizon_events = 2
threshold = 0.5
imbalance_threshold = 0.0
order_lots = 2
max_inventory_lots = 4
label_threshold_ticks = 0
"""

const _EXP_SPLITS = """
train_size = 10
validation_size = 4
test_size = 6
embargo = 2
evaluate_on = "test"
"""

const _EXP_OUTCOMES = """
[[outcomes.horizons]]
kind = "events"
n = 3

[[outcomes.horizons]]
kind = "close"

[[outcomes.horizons]]
kind = "session_end"
"""

function _exp_config(
    dir;
    policy = _EXP_POLICY,
    splits = _EXP_SPLITS,
    outcomes = _EXP_OUTCOMES,
    risk = "",
    extra = "",
    header = "schema = \"dendritetrader.experiment.v1\"\nname = \"test_experiment\"\nseed = 7",
)
    session_path = joinpath(dir, "session.jsonl")
    write(session_path, join(_exp_event_json.(_exp_events()), "\n") * "\n")
    config_path = joinpath(dir, "experiment.toml")
    write(
        config_path,
        """
        $(header)

        [data]
        session = "session.jsonl"
        allow_sequence_gaps = false

        [account]
        initial_cash_subunits = 1000000
        mode = "long_flat"
        price_scale = 100
        qty_scale = 1

        [latency]
        order_entry_ns = 5
        cancel_ns = 5
        report_ns = 5

        [fees]
        maker_fee_ppm = 10
        taker_fee_ppm = 10

        [policy]
        $(policy)

        [risk]
        $(risk)

        [splits]
        $(splits)

        [outcomes]
        $(outcomes)
        $(extra)
        """,
    )
    return config_path
end

@testset "chronological_split" begin
    split =
        chronological_split(24; train_size = 10, validation_size = 4, test_size = 6, embargo = 2)
    @test split.train == 1:10
    @test split.validation == 13:16
    @test split.test == 19:24
    @test split.embargo == 2
    @test isempty(intersect(collect(split.train), collect(split.validation)))
    @test isempty(intersect(collect(split.train), collect(split.test)))
    @test isempty(intersect(collect(split.validation), collect(split.test)))
    @test_throws ArgumentError chronological_split(
        24;
        train_size = 0,
        validation_size = 4,
        test_size = 6,
        embargo = 2,
    )
    @test_throws ArgumentError chronological_split(
        24;
        train_size = 12,
        validation_size = 4,
        test_size = 6,
        embargo = 2,
    )
    @test_throws ArgumentError chronological_split(
        24;
        train_size = 10,
        validation_size = 4,
        test_size = 6,
        embargo = -1,
    )
end

@testset "experiment config validation" begin
    mktempdir() do dir
        config = load_experiment_config(_exp_config(dir))
        @test config.name == "test_experiment"
        @test config.seed == UInt64(7)
        @test config.horizon_events == 2
        @test config.embargo == 2
        @test config.evaluate_on == :test
        @test length(config.horizons) == 3
        @test config.horizons[1].kind == :events
        @test config.horizons[1].n == 3
        @test config.horizons[2].kind == :close
        @test config.horizons[3].kind == :session_end
        invalid_external = _exp_config(
            joinpath(mktempdir(dir));
            policy = "name = \"external\"\nmax_inventory_lots = 1",
        )
        @test_throws ArgumentError load_experiment_config(invalid_external)

        bad_dir = joinpath(dir, "bad")
        mkpath(bad_dir)

        # Unknown top-level key.
        path = _exp_config(
            bad_dir;
            extra = "",
            header = "schema = \"dendritetrader.experiment.v1\"\nname = \"x\"\nseed = 1\nbogus = 1",
        )
        @test_throws ArgumentError load_experiment_config(path)

        # Missing seed.
        path =
            _exp_config(bad_dir; header = "schema = \"dendritetrader.experiment.v1\"\nname = \"x\"")
        @test_throws ArgumentError load_experiment_config(path)

        # Embargo below the label horizon.
        path = _exp_config(
            bad_dir;
            splits = "train_size = 10\nvalidation_size = 4\ntest_size = 6\nembargo = 1",
        )
        @test_throws ArgumentError load_experiment_config(path)

        # Wrong type.
        path = _exp_config(
            bad_dir;
            splits = "train_size = \"ten\"\nvalidation_size = 4\ntest_size = 6\nembargo = 2",
        )
        @test_throws ArgumentError load_experiment_config(path)

        # Forecast policy without a model.
        path = _exp_config(bad_dir; policy = "name = \"forecast\"\nhorizon_events = 2")
        @test_throws ArgumentError load_experiment_config(path)

        # Unknown horizon kind.
        path = _exp_config(bad_dir; outcomes = "[[outcomes.horizons]]\nkind = \"random_split\"\n")
        @test_throws ArgumentError load_experiment_config(path)

        # Non-TOML file.
        path = joinpath(bad_dir, "experiment.yaml")
        write(path, "schema: x\n")
        @test_throws ArgumentError load_experiment_config(path)
    end
end

@testset "run_experiment deterministic trajectory export" begin
    mktempdir() do dir
        config_path = _exp_config(dir)
        config = load_experiment_config(config_path)
        result = run_experiment(config)
        again = run_experiment(load_experiment_config(config_path))

        @test result.run_id == again.run_id
        @test result.core_hash == again.core_hash
        @test result.dataset_sha256 == bytes2hex(sha256(read(config.session_path)))
        @test result.trajectories == again.trajectories
        @test result.predictions == again.predictions
        @test result.snn == again.snn
        @test result.metrics == again.metrics

        # One row per decision call (one per event).
        @test length(result.calls) == 24
        @test length(result.trajectories) == 24
        @test length(result.snn) == 24

        for row in result.trajectories
            @test row["record_type"] == "paper_trajectory_step"
            @test row["schema_version"] == 1
            @test row["paper_only"] === true
            @test row["run_id"] == result.run_id
            @test haskey(row, "market") &&
                  haskey(row, "signal") &&
                  haskey(row, "decision") &&
                  haskey(row, "paper_account") &&
                  haskey(row, "outcome")
            @test row["phase"] in ("train", "embargo", "validation", "test", "unused")
        end

        # With evaluate_on="test", every non-test row is a no-action observation.
        for row in result.trajectories
            row["phase"] == "test" && continue
            @test row["decision"]["action"] == "none"
            @test isempty(row["decision"]["intents"])
        end
        @test all(row -> row["signal"] === nothing, result.trajectories[1:10])
        @test all(
            row -> row["decision_target"] === nothing && isempty(row["outcome"]),
            result.snn[1:18],
        )
        test_rows = [row for row in result.trajectories if row["phase"] == "test"]
        @test length(test_rows) == 6
        @test all(row -> row["info_sequence"] in 19:24, test_rows)

        # The imbalance policy acts on some test rows; every acted row carries a
        # recorded signal and an outcome over each declared horizon.
        acted = [row for row in test_rows if row["decision"]["action"] != "none"]
        @test !isempty(acted)
        for row in acted
            @test row["signal"] !== nothing
            @test row["signal"]["producer"] == "imbalance"
            @test row["signal"]["horizon_events"] == 2
            for outcome in values(row["outcome"]["horizons"])
                @test outcome["decision_fills"] > 0
            end
        end
    end
end

@testset "trajectory outcome attaches to the correct decision" begin
    mktempdir() do dir
        result = run_experiment(load_experiment_config(_exp_config(dir)))
        fills = result.simulation.fills
        @test !isempty(fills)
        for row in result.trajectories
            expected = [f for f in fills if f.decision_id == row["decision_id"]]
            @test Set(f["fill_id"] for f in row["fills"]) == Set(f.fill_id for f in expected)
        end
        for row in result.trajectories
            horizons = row["outcome"]["horizons"]
            isempty(horizons) && continue
            haskey(horizons, "session_end") || continue
            session_end = horizons["session_end"]
            decision_fills = [f for f in fills if f.decision_id == row["decision_id"]]
            @test session_end["decision_fills"] == length(decision_fills)
            @test session_end["decision_turnover_lots"] ==
                  sum(f.qty_lots for f in decision_fills; init = Int64(0))
            @test session_end["decision_fees_subunits"] ==
                  sum(f.fee_subunits for f in decision_fills; init = Int64(0))
            @test session_end["decision_net_lots"] == sum(
                f.qty_lots * (f.side == Buy ? 1 : -1) for f in decision_fills;
                init = Int64(0),
            )
        end
        # Rejected decisions carry no fabricated outcome: the risk limit refuses
        # every 2-lot order, so each submit is recorded with accepted=false.
        result_rejected = run_experiment(
            load_experiment_config(
                _exp_config(dir; risk = "max_order_lots = 1", policy = """
                                                              name = "forecast"
                                                              model = "imbalance"
                                                              horizon_events = 2
                                                              threshold = 1.0
                                                              imbalance_threshold = 0.0
                                                              order_lots = 2
                                                              max_inventory_lots = 4
                                                              """),
            ),
        )
        rejected =
            [row for row in result_rejected.trajectories if row["outcome"]["status"] == "rejected"]
        @test !isempty(rejected)
        for row in rejected
            @test isempty(row["outcome"]["horizons"])
            @test !isempty(row["decision"]["intents"])
            @test all(intent -> intent["accepted"] == false, row["decision"]["intents"])
        end
    end
end

@testset "fit sees train rows only" begin
    mktempdir() do dir
        result = run_experiment(load_experiment_config(_exp_config(dir)))
        events = result.session.events
        train_hi = events[last(result.split.train)].sequence
        @test result.model !== nothing
        @test result.model.fitted
        @test result.model.fitted_through_sequence == train_hi
        @test result.normalizer.fitted
        @test result.normalizer.fitted_through_sequence == train_hi
        # Split phases: indices 1:10 train, 11:12 embargo, 13:16 validation,
        # 17:18 embargo, 19:24 test.
        @test result.phase[1:10] == fill(:train, 10)
        @test result.phase[11:12] == fill(:embargo, 2)
        @test result.phase[13:16] == fill(:validation, 4)
        @test result.phase[17:18] == fill(:embargo, 2)
        @test result.phase[19:24] == fill(:test, 6)
        @test sort(result.eval_sequences) == Int64[19, 20, 21, 22, 23, 24]
    end
end

@testset "experiment manifest and artifacts" begin
    mktempdir() do dir
        result = run_experiment(load_experiment_config(_exp_config(dir)))
        manifest = result.manifest
        evaluation = result.metrics["forecast_evaluation"]["test"]
        @test evaluation["count"] == 4
        @test result.metrics["forecast_evaluation"]["validation"]["count"] == 2
        @test sum(sum, evaluation["confusion_matrix"]) == evaluation["count"]
        @test 0 <= evaluation["multiclass_brier"] <= 2
        trade_row = only(filter(row -> row["info_sequence"] == 4, result.trajectories))
        @test trade_row["market"]["event"] == Dict(
            "kind" => "trade_print",
            "aggressor_side" => "buy",
            "price_ticks" => 102,
            "size" => 3,
        )
        book_row = only(filter(row -> row["info_sequence"] == 1, result.trajectories))
        @test book_row["market"]["event"] == Dict(
            "kind" => "book_delta",
            "side" => "bid",
            "price_ticks" => 100,
            "size_delta" => 10,
        )
        @test manifest["schema"] == "dendritetrader.experiment_manifest.v1"
        @test manifest["paper_only"] === true
        @test manifest["timing"]["elapsed_ns"] >= 0
        @test manifest["initial_cash_subunits"] == result.simulation.initial_cash_subunits
        @test manifest["run_id"] == result.run_id
        @test manifest["code"]["julia_version"] == string(VERSION)
        @test manifest["dataset"]["sha256"] == result.dataset_sha256
        @test manifest["dataset"]["n_events"] == 24
        @test manifest["splits"]["train"]["indices"] == [1, 10]
        @test manifest["splits"]["test"]["indices"] == [19, 24]
        @test manifest["splits"]["embargo"] == 2
        @test manifest["seeds"]["experiment"] == "7"
        @test manifest["normalization"]["fitted"] === true
        @test manifest["model"]["name"] == "imbalance"
        @test manifest["hashes"]["simulation_result"] == result.simulation.result_hash
        @test manifest["hashes"]["core"] == result.core_hash
        @test haskey(manifest["assumptions"], "latency")
        @test manifest["diagnostics"]["diagnostic_zero_latency"] === false
        @test manifest["diagnostics"]["diagnostic_zero_cost"] === false
        @test isempty(manifest["reconciliation_errors"])

        outdir = joinpath(dir, "artifacts")
        paths = write_artifacts(result, outdir)
        @test length(paths) == 7
        for name in (
            "manifest.json",
            "metrics.json",
            "predictions.jsonl",
            "trajectory.jsonl",
            "snn_trajectory.jsonl",
            "normalization.json",
            "summary.md",
        )
            @test isfile(joinpath(outdir, name))
        end
        written = JSON.parsefile(joinpath(outdir, "manifest.json"))
        @test Set(keys(written["artifacts"])) == Set([
            "metrics.json",
            "predictions.jsonl",
            "trajectory.jsonl",
            "snn_trajectory.jsonl",
            "normalization.json",
            "summary.md",
        ])
        for (name, hash) in written["artifacts"]
            @test bytes2hex(sha256(read(joinpath(outdir, name)))) == hash
        end
        # The manifest's trajectory hash covers the exact file bytes, and the
        # result object is not mutated by the write.
        @test DendriteTrader.Experiments._jsonl_digest(result.trajectories) ==
              bytes2hex(sha256(DendriteTrader.Experiments._jsonl(result.trajectories)))
        @test written["hashes"]["trajectory_sha256"] ==
              bytes2hex(sha256(read(joinpath(outdir, "trajectory.jsonl"))))
        # Golden digests pin the canonical tiny fixture output, independent of the
        # manifest's self-reported hashes and its timestamp/path-dependent files.
        @test bytes2hex(sha256(read(joinpath(outdir, "trajectory.jsonl")))) ==
              "49c0d3e3845699815268b4fcbccf2189e8d09314e450190a3645d29ef6c83fbe"
        @test bytes2hex(sha256(read(joinpath(outdir, "snn_trajectory.jsonl")))) ==
              "eff39c8d32f13fb5c98e90544e5d72e3648e8841dd84268a32fa03349ffa503a"
        @test isempty(result.manifest["artifacts"])
        normalization = JSON.parsefile(joinpath(outdir, "normalization.json"))
        @test haskey(normalization["parameters"], "mean_corrections")
        metrics = JSON.parsefile(joinpath(outdir, "metrics.json"))
        @test metrics["run_id"] == result.run_id
        @test metrics["decision_calls"] == 24
        @test metrics["evaluated_calls"] == 6
        @test metrics["phases"]["test"] == 6
        @test metrics["phases"]["embargo"] == 4
        @test metrics["simulation"]["decisions"] == 24
        @test isempty(metrics["reconciliation_errors"])

        trajectory_rows = [
            JSON.parse(line) for
            line in split(strip(read(joinpath(outdir, "trajectory.jsonl"), String)), "\n")
        ]
        @test length(trajectory_rows) == 24
        snn_rows = [
            JSON.parse(line) for
            line in split(strip(read(joinpath(outdir, "snn_trajectory.jsonl"), String)), "\n")
        ]
        @test length(snn_rows) == 24
        for row in snn_rows
            @test row["record_type"] == "snn_trajectory_step"
            @test haskey(row, "features") &&
                  haskey(row, "signal") &&
                  haskey(row, "decision_target") &&
                  haskey(row, "outcome")
            @test row["decision_target"] in
                  (nothing, "buy", "sell", "hold", "rejected", "mixed", "cancel")
        end
        summary = read(joinpath(outdir, "summary.md"), String)
        @test occursin(result.run_id, summary)
        @test occursin("Experiment summary", summary)

        # Artifacts carry no credentials.
        for path in paths
            contents = read(path, String)
            for marker in ("api_key", "apikey", "secret", "token", "password")
                @test !occursin(marker, lowercase(contents))
            end
        end

        # A second run reproduces the deterministic artifacts byte-for-byte
        # (the manifest's generated_utc is the only allowed difference).
        other = joinpath(dir, "artifacts2")
        write_artifacts(result, other)
        for name in (
            "metrics.json",
            "predictions.jsonl",
            "trajectory.jsonl",
            "snn_trajectory.jsonl",
            "normalization.json",
            "summary.md",
        )
            @test read(joinpath(outdir, name)) == read(joinpath(other, name))
        end
    end
end

@testset "zero-latency and external policy labelling" begin
    mktempdir() do dir
        # Zero order-entry latency is legal but must be labelled a diagnostic.
        config_path = _exp_config(dir; extra = "", splits = _EXP_SPLITS)
        toml = read(config_path, String)
        toml = replace(toml, "order_entry_ns = 5" => "order_entry_ns = 0")
        write(config_path, toml)
        result = run_experiment(load_experiment_config(config_path))
        @test result.manifest["diagnostics"]["diagnostic_zero_latency"] === true
        @test "order_entry_ns" in result.manifest["diagnostics"]["zero_latency_components"]

        # External policy: a user-supplied decide callable acts only on eval rows.
        config_path = _exp_config(dir; policy = "name = \"external\"\nhorizon_events = 2")
        calls = Int[]
        result = run_experiment(
            load_experiment_config(config_path);
            decide = ctx -> begin
                push!(calls, ctx.info_sequence)
                first_intent = first(first(ctx.snapshot.asks))
                empty!(ctx.snapshot.asks)
                OrderIntent(Buy, 1, first_intent; time_in_force = :ioc, tag = "t")
            end,
            signal = ctx -> Dict("probe" => ctx.info_sequence, "scores" => (0.2, 0.8)),
        )
        @test calls == [19, 20, 21, 22, 23, 24]
        for row in result.trajectories
            if row["phase"] == "test"
                @test row["decision"]["action"] == "submit"
                @test row["signal"]["probe"] == row["info_sequence"]
                @test row["signal"]["scores"] == [0.2, 0.8]
                @test row["market"]["best_ask_ticks"] !== nothing
            else
                @test row["decision"]["action"] == "none"
            end
        end

        # External policy without decide is rejected.
        @test_throws ArgumentError run_experiment(load_experiment_config(config_path))
    end
end

@testset "outcome labeling edge cases" begin
    # A close horizon must wait for an entry: from flat, a decision's order
    # activates and fills later, so zero inventory before the fill is not a close.
    lp(step, inventory; equity = nothing, mark = nothing) = LedgerPoint(
        Int64(step),
        Int64(step * 10),
        :venue_event,
        Int64(step),
        Int64(0),
        Int64(inventory),
        Int64(0),
        Int64(0),
        Int64(0),
        mark,
        :missing,
        nothing,
        equity,
        Int64(0),
        Int64(0),
        0,
    )
    ex = DendriteTrader.Experiments
    outcome_view(points) = ex._outcome_view(points, Fill[], PaperOrder[], Dict{String, Int64}())
    close_spec = OutcomeHorizonSpec("close", :close; n = nothing, ns = nothing)
    ledger = [lp(1, 0), lp(2, 0), lp(3, 2), lp(4, 0)]
    @test DendriteTrader.Experiments._horizon_end_step(outcome_view(ledger), close_spec, 1) == 4
    # Already holding at the decision: the next flat step is the close.
    ledger_holding = [lp(1, 2), lp(2, 0), lp(3, 1), lp(4, 0)]
    @test DendriteTrader.Experiments._horizon_end_step(
        outcome_view(ledger_holding),
        close_spec,
        1,
    ) == 2
    # Reversing from long to short closes the old position even without a flat step.
    reversed = [lp(1, 0), lp(2, 1), lp(3, -1), lp(4, -1)]
    @test ex._horizon_end_step(outcome_view(reversed), close_spec, 1) == 3
    @test ex._horizon_end_step(outcome_view(reversed), close_spec, 2) == 3
    @test ex._horizon_end_step(outcome_view(reversed), close_spec, 3) === nothing
    # Never leaves flat: falls back to session end.
    ledger_flat = [lp(1, 0), lp(2, 0)]
    @test DendriteTrader.Experiments._horizon_end_step(outcome_view(ledger_flat), close_spec, 1) ===
          nothing

    @test_throws ArgumentError OutcomeHorizonSpec("events", :events; n = 0)
    @test_throws ArgumentError OutcomeHorizonSpec("wall", :wall_ns)
    @test_throws ArgumentError OutcomeHorizonSpec("unknown", :unknown)
    @test_throws ArgumentError OutcomeHorizonSpec("close", :close; ns = 1)
    far_wall = OutcomeHorizonSpec("far", :wall_ns; ns = typemax(Int64))
    short_wall = OutcomeHorizonSpec("short", :wall_ns; ns = 11)
    @test ex._horizon_end_step(outcome_view(ledger), far_wall, 1) === nothing
    @test ex._horizon_end_step(outcome_view(ledger), short_wall, 1) == 2
    tied = [lp(1, 0), lp(2, 0), lp(2, 0), lp(3, 0)]
    @test ex._horizon_end_step(
        outcome_view(tied),
        OutcomeHorizonSpec("tie", :wall_ns; ns = 10),
        1,
    ) == 3

    wide_equity = outcome_view([
        lp(i, 0; equity = e) for
        (i, e) in enumerate(Int64[1000, -7000000000000000000, 3500000000000000000])
    ])
    @test ex._window_extremes(wide_equity, 1, 3)[3] == 7000000000000001000
    @test wide_equity.suffix_window_drawdown[1] == 7000000000000001000
    equity = outcome_view([lp(i, 0; equity = e) for (i, e) in enumerate([250, 120, 100, 140, 90])])
    @test ex._window_extremes(equity, 2, 4) == (100, 140, 20, 3)
    @test ex._window_extremes(equity, 2, 5) == (90, 140, 50, 4)
    for a in 1:5, b in a:5
        prices = [250, 120, 100, 140, 90][a:b]
        dd = maximum(
            [0; [prices[i] - prices[j] for i in eachindex(prices) for j in i:length(prices)]],
        )
        @test ex._window_extremes(equity, a, b) ==
              (minimum(prices), maximum(prices), dd, length(prices))
    end

    # A pending order fills after an unrelated close, then stays open.
    intent = OrderIntent(Buy, 1, 100)
    order = PaperOrder(7, 1, intent, 1, 10, 10, 20, :filled, 0, 1, 0, 0, 1, false, 30, "filled")
    entry_fill = Fill("fill-7", 7, 1, Buy, 100, 1, :maker, 0, 0, 30, 30, 20, 10, 10, 1, :trade, 3)
    pending = [
        lp(1, 2; equity = 100),
        lp(2, 0; equity = 100),
        lp(3, 1; equity = 100),
        lp(4, 1; equity = 100),
    ]
    v = ex._outcome_view(pending, [entry_fill], [order], Dict{String, Int64}())
    @test ex._horizon_outcome(v, close_spec, 1, Int64(1))["end_reason"] == "session_end_fallback"
    shared_step = [
        lp(1, 1; equity = 100),
        lp(2, 1; equity = 100),
        lp(3, -1; equity = 100),
        lp(4, -1; equity = 100),
    ]
    shared_view = ex._outcome_view(
        shared_step,
        [entry_fill],
        [order],
        Dict{String, Int64}(),
        Dict(entry_fill.fill_id => Int64(0)),
    )
    @test ex._horizon_outcome(shared_view, close_spec, 1, Int64(1))["end_step"] == 3
    @test ex._horizon_outcome(shared_view, close_spec, 1, Int64(1))["end_reason"] ==
          "horizon_reached"
    second_fill = Fill("fill-8", 8, 2, Buy, 100, 1, :maker, 0, 0, 30, 30, 20, 10, 10, 1, :trade, 3)
    flat_step = [
        lp(1, -2; equity = 100),
        lp(2, -2; equity = 100),
        lp(3, 0; equity = 100),
        lp(4, 0; equity = 100),
    ]
    vflat = ex._outcome_view(
        flat_step,
        [entry_fill, second_fill],
        [order],
        Dict{String, Int64}(),
        Dict(entry_fill.fill_id => Int64(-1), second_fill.fill_id => Int64(0)),
    )
    @test ex._horizon_outcome(vflat, close_spec, 1, Int64(1))["end_step"] == 3
    @test ex._horizon_outcome(vflat, close_spec, 1, Int64(2))["end_step"] == 3
    first_close =
        Fill("first-close", 7, 1, Buy, 100, 1, :maker, 2, 0, 30, 30, 20, 10, 10, 1, :trade, 3)
    later_open =
        Fill("later-open", 8, 1, Buy, 100, 1, :maker, 2, 0, 30, 30, 20, 10, 10, 1, :trade, 3)
    endpoint_ledger = [
        lp(1, -1; equity = 100),
        lp(2, -1; equity = 100),
        lp(3, 1; equity = 96),
        lp(4, 1; equity = 96),
    ]
    audit = Dict{String, Any}(
        first_close.fill_id => (cash_after = Int64(98), inventory_after = Int64(0)),
        later_open.fill_id => (cash_after = Int64(-4), inventory_after = Int64(1)),
    )
    vendpoint = ex._outcome_view(
        endpoint_ledger,
        [first_close, later_open],
        [order],
        Dict{String, Int64}(),
        Dict(first_close.fill_id => Int64(0), later_open.fill_id => Int64(1)),
        audit,
    )
    endpoint = ex._horizon_outcome(vendpoint, close_spec, 1, Int64(1))
    @test endpoint["paper_pnl_subunits"] == -2
    @test endpoint["decision_fills"] == 1
    @test endpoint["decision_fees_subunits"] == 2
    @test endpoint["decision_net_lots"] == 1
    later_ledger = [
        lp(1, -1; equity = 100),
        lp(2, -1; equity = 100),
        lp(3, 1; equity = 96),
        lp(4, 1; equity = 96),
    ]
    vlater = ex._outcome_view(
        later_ledger,
        [first_close, later_open],
        PaperOrder[],
        Dict{String, Int64}(),
        Dict(first_close.fill_id => Int64(0), later_open.fill_id => Int64(1)),
        audit,
    )
    later = ex._horizon_outcome(vlater, close_spec, 1, Int64(99))
    @test later["paper_pnl_subunits"] == -2
    @test later["end_step"] == 3
    prefix_fills = [
        Fill("prefix-$i", i, i, Sell, 100, 1, :maker, 0, 0, 30, 30, 20, 10, 10, 1, :trade, 3)
        for i in 1:3
    ]
    marked_value = DendriteTrader.Simulation._signed_mark_value(ParityScale(), 100, 1)
    prefix_audit = Dict{String, Any}(
        "prefix-1" => (cash_after = Int64(198 - marked_value), inventory_after = Int64(1)),
        "prefix-2" => (cash_after = Int64(200), inventory_after = Int64(0)),
        "prefix-3" => (cash_after = Int64(204 + marked_value), inventory_after = Int64(-1)),
    )
    prefix_ledger = [
        lp(1, 2; equity = 200, mark = 100),
        lp(2, 2; equity = 200, mark = 100),
        lp(3, -1; equity = 204, mark = 100),
    ]
    vp = ex._outcome_view(
        prefix_ledger,
        prefix_fills,
        PaperOrder[],
        Dict{String, Int64}(),
        Dict("prefix-1" => Int64(1), "prefix-2" => Int64(0), "prefix-3" => Int64(-1)),
        prefix_audit,
    )
    prefix_result = ex._horizon_outcome(vp, close_spec, 1, Int64(99))
    @test prefix_result["paper_pnl_subunits"] == 0
    @test prefix_result["max_drawdown_subunits"] == 2
    @test prefix_result["max_adverse_excursion_subunits"] == -2
    flat_ledger = [prefix_ledger[1], prefix_ledger[2], lp(3, 0; equity = 200, mark = 100)]
    vf = ex._outcome_view(
        flat_ledger,
        prefix_fills[1:2],
        PaperOrder[],
        Dict{String, Int64}(),
        Dict("prefix-1" => Int64(1), "prefix-2" => Int64(0)),
        prefix_audit,
    )
    flat_result = ex._horizon_outcome(vf, close_spec, 1, Int64(99))
    @test flat_result["max_drawdown_subunits"] == 2
    @test flat_result["max_adverse_excursion_subunits"] == -2
    half_ledger = [prefix_ledger[1], prefix_ledger[2], lp(3, -1; equity = 204, mark = 101)]
    vh = ex._outcome_view(
        half_ledger,
        prefix_fills,
        PaperOrder[],
        Dict{String, Int64}(),
        Dict("prefix-1" => Int64(1), "prefix-2" => Int64(0), "prefix-3" => Int64(-1)),
        prefix_audit,
        ParityScale(),
        Union{Nothing, Int128}[201, 201, 201],
    )
    half_result = ex._horizon_outcome(vh, close_spec, 1, Int64(99))
    @test half_result["max_drawdown_subunits"] == 2
    @test half_result["max_adverse_excursion_subunits"] == -2
    final_fill = Fill("final", 3, 3, Sell, 100, 1, :maker, 0, 0, 40, 40, 20, 10, 10, 1, :trade, 4)
    earlier_audit = Dict{String, Any}(
        "prefix-1" => (cash_after = Int64(298 - 2 * marked_value), inventory_after = Int64(2)),
        "prefix-2" => (cash_after = Int64(300 - marked_value), inventory_after = Int64(1)),
        "final" => (cash_after = Int64(300), inventory_after = Int64(0)),
    )
    earlier_ledger = [
        lp(1, 3; equity = 300, mark = 100),
        lp(2, 3; equity = 300, mark = 100),
        lp(3, 1; equity = 300, mark = 100),
        lp(4, 0; equity = 300, mark = 100),
    ]
    ve = ex._outcome_view(
        earlier_ledger,
        [prefix_fills[1:2]; final_fill],
        PaperOrder[],
        Dict{String, Int64}(),
        Dict("prefix-1" => Int64(2), "prefix-2" => Int64(1), "final" => Int64(0)),
        earlier_audit,
    )
    earlier_result = ex._horizon_outcome(ve, close_spec, 1, Int64(99))
    @test earlier_result["max_drawdown_subunits"] == 2
    @test earlier_result["max_adverse_excursion_subunits"] == -2
    event_result =
        ex._horizon_outcome(ve, OutcomeHorizonSpec("three", :events; n = 3), 1, Int64(99))
    @test event_result["end_step"] == earlier_result["end_step"]
    @test event_result["max_drawdown_subunits"] == earlier_result["max_drawdown_subunits"]
    @test event_result["max_adverse_excursion_subunits"] ==
          earlier_result["max_adverse_excursion_subunits"]
    reverse_fill =
        Fill("reverse-fill", 7, 1, Sell, 100, 2, :maker, 0, 0, 30, 30, 20, 10, 10, 1, :trade, 3)
    vreversed = ex._outcome_view(
        shared_step,
        [reverse_fill],
        [order],
        Dict{String, Int64}(),
        Dict(reverse_fill.fill_id => Int64(-1)),
    )
    @test ex._horizon_outcome(vreversed, close_spec, 1, Int64(1))["end_step"] == 3
    @test ex._horizon_outcome(vreversed, close_spec, 1, Int64(1))["end_reason"] == "horizon_reached"
    closed = [pending; lp(5, 0; equity = 100)]
    v2 = ex._outcome_view(closed, [entry_fill], [order], Dict{String, Int64}())
    @test ex._horizon_outcome(v2, close_spec, 1, Int64(1))["end_step"] == 5
    @test ex._horizon_outcome(v2, close_spec, 1, Int64(1))["end_reason"] == "horizon_reached"
    event = _exp_bd(1, 10, Bid, 100, 1)
    book = BookSnapshot(:SIM, "XYZ", 10, 10, 1, [Int64(100) => Int64(1)], [Int64(102) => Int64(1)])
    call = TrajectoryCall(
        1,
        10,
        1,
        10,
        event,
        book,
        nothing,
        2,
        1000,
        nothing,
        Union{OrderIntent, CancelIntent}[intent],
    )
    record =
        DecisionRecord(1, 10, 10, 1, :submit, 7, Buy, 1, 100, :gtc, false, "", true, nothing, 20, 2)
    compact(view, end_step) = ex._snn_row(
        call,
        :test,
        [record],
        view,
        [close_spec],
        1,
        RollingZScore(),
        "test",
        true,
        true,
        end_step,
        true,
    )
    @test !haskey(compact(v, 4)["outcome"], "close")
    @test haskey(compact(v2, 5)["outcome"], "close")

    # Split sizes that do not cover the session leave an "unused" tail rather
    # than mislabeled embargo events.
    split =
        chronological_split(26; train_size = 10, validation_size = 4, test_size = 6, embargo = 2)
    phase = DendriteTrader.Experiments._phase_tags(split, 26)
    @test phase[1:10] == fill(:train, 10)
    @test phase[11:12] == fill(:embargo, 2)
    @test phase[13:16] == fill(:validation, 4)
    @test phase[17:18] == fill(:embargo, 2)
    @test phase[19:24] == fill(:test, 6)
    @test phase[25:26] == fill(:unused, 2)
end

@testset "dependency manifest provenance" begin
    mktempdir() do dir
        project = joinpath(dir, "Project.toml")
        provenance = DendriteTrader.Experiments._dependency_provenance
        @test provenance(project) == (nothing, nothing)
        write(project, "manifest = \"Custom.toml\"\n")
        write(joinpath(dir, "Manifest.toml"), "")
        manifest = joinpath(dir, "Custom.toml")
        write(manifest, "[[deps.Example]]\nversion = \"1.2.3\"\n")
        @test provenance(project) == (
            Dict(
                "Example" => [
                    Dict(
                        "uuid" => nothing,
                        "version" => "1.2.3",
                        "path" => nothing,
                        "git_tree_sha1" => nothing,
                    ),
                ],
            ),
            bytes2hex(sha256(read(manifest))),
        )
        write(manifest, "[[Example]]\nversion = \"2.0.0\"\n")
        @test provenance(project) == (
            Dict(
                "Example" => [
                    Dict(
                        "uuid" => nothing,
                        "version" => "2.0.0",
                        "path" => nothing,
                        "git_tree_sha1" => nothing,
                    ),
                ],
            ),
            bytes2hex(sha256(read(manifest))),
        )
        write(
            manifest,
            "[[deps.Example]]\nuuid = \"a\"\nversion = \"1\"\n[[deps.Example]]\nuuid = \"b\"\nversion = \"2\"\n",
        )
        deps, _ = provenance(project)
        @test deps["Example"] == [
            Dict("uuid" => "a", "version" => "1", "path" => nothing, "git_tree_sha1" => nothing),
            Dict("uuid" => "b", "version" => "2", "path" => nothing, "git_tree_sha1" => nothing),
        ]
    end
end

@testset "artifact publication preserves directories" begin
    mktempdir() do dir
        destination = mkdir(joinpath(dir, "metrics.json"))
        sentinel = joinpath(destination, "keep.txt")
        write(sentinel, "keep")
        @test_throws Base.IOError DendriteTrader.Experiments._write_atomic(destination, "{}")
        @test read(sentinel, String) == "keep"
        @test readdir(dir) == ["metrics.json"]
    end
end

@testset "summary uses recorded counts" begin
    mktempdir() do dir
        result = run_experiment(load_experiment_config(_exp_config(dir)))
        events = result.metrics["events"]
        decisions = result.metrics["decision_calls"]
        empty!(result.calls)
        empty!(result.session.events)
        outdir = joinpath(dir, "summary-out")
        write_artifacts(result, outdir)
        @test occursin(
            "- Events: $events; decisions: $decisions",
            read(joinpath(outdir, "summary.md"), String),
        )
    end
end

@testset "wall horizons require market coverage" begin
    mktempdir() do dir
        horizons =
            "[[outcomes.horizons]]\nname = \"covered\"\nkind = \"wall_ns\"\nns = 40\n" *
            "[[outcomes.horizons]]\nname = \"uncovered\"\nkind = \"wall_ns\"\nns = 45\n"
        path = _exp_config(
            dir;
            policy = "name = \"external\"\nhorizon_events = 2",
            outcomes = horizons,
        )
        result = run_experiment(load_experiment_config(path); decide = _ -> nothing)
        audit =
            only(filter(row -> row["info_sequence"] == 23, result.trajectories))["outcome"]["horizons"]
        @test audit["covered"]["market_covered"]
        @test !audit["uncovered"]["market_covered"]
        compact = only(filter(row -> row["sequence_id"] == 23, result.snn))["outcome"]
        @test haskey(compact, "covered")
        @test !haskey(compact, "uncovered")
        @test result.metrics["outcomes"]["test"]["uncovered"]["uncovered_windows"] == 1
    end
end

@testset "covered unchanged windows have zero excursion" begin
    mktempdir() do dir
        horizons = "[[outcomes.horizons]]\nname = \"wall\"\nkind = \"wall_ns\"\nns = 15\n"
        path = _exp_config(
            dir;
            policy = "name = \"external\"\nhorizon_events = 2",
            outcomes = horizons,
        )
        result = run_experiment(
            load_experiment_config(path);
            decide = ctx ->
                ctx.info_sequence == 19 ? OrderIntent(Buy, 1, 102; time_in_force = :ioc) : nothing,
        )
        row = only(filter(row -> row["info_sequence"] == 20, result.trajectories))
        outcome = row["outcome"]["horizons"]["wall"]
        @test outcome["paper_pnl_subunits"] == 0
        @test outcome["max_adverse_excursion_subunits"] == 0
        @test outcome["max_favorable_excursion_subunits"] == 0
    end
end

@testset "wall deadline includes tied activations" begin
    mktempdir() do dir
        horizons = "[[outcomes.horizons]]\nname = \"wall\"\nkind = \"wall_ns\"\nns = 40\n"
        path = _exp_config(
            dir;
            policy = "name = \"external\"\nhorizon_events = 2",
            outcomes = horizons,
        )
        write(path, replace(read(path, String), "order_entry_ns = 5" => "order_entry_ns = 40"))
        decide =
            ctx ->
                ctx.info_sequence == 19 ? OrderIntent(Buy, 1, 10000; time_in_force = :ioc) : nothing
        result = run_experiment(load_experiment_config(path); decide)
        row = only(filter(row -> row["sequence_id"] == 19, result.snn))
        @test length(result.simulation.fills) == 1
        @test haskey(row["outcome"], "wall")
        @test row["outcome_end_ts_ns"]["wall"] == 1950
    end
end

@testset "wall deadline within validation retains reward" begin
    mktempdir() do dir
        splits =
            replace(_EXP_SPLITS, "evaluate_on = \"test\"" => "evaluate_on = \"validation_test\"")
        horizons = "[[outcomes.horizons]]\nname = \"wall\"\nkind = \"wall_ns\"\nns = 15\n"
        path = _exp_config(
            dir;
            splits,
            policy = "name = \"external\"\nhorizon_events = 2",
            outcomes = horizons,
        )
        decide =
            ctx ->
                ctx.info_sequence == 16 ? OrderIntent(Buy, 1, 10000; time_in_force = :ioc) : nothing
        result = run_experiment(load_experiment_config(path); decide)
        row = only(filter(row -> row["sequence_id"] == 16, result.snn))
        @test haskey(row["outcome"], "wall")
        @test row["outcome_end_ts_ns"]["wall"] == 1765
        @test row["outcome_complete_ts_ns"]["wall"] == 1775
        @test result.metrics["outcomes"]["validation"]["wall"]["count"] > 0
    end
end

@testset "summary escapes horizon names" begin
    mktempdir() do dir
        horizons = "[[outcomes.horizons]]\nname = \"buy|sell\"\nkind = \"events\"\nn = 1\n"
        path = _exp_config(
            dir;
            policy = "name = \"external\"\nhorizon_events = 2",
            outcomes = horizons,
        )
        result = run_experiment(load_experiment_config(path); decide = _ -> nothing)
        @test occursin("buy\\|sell", DendriteTrader.Experiments._summary_md(result))
        @test haskey(result.metrics["outcomes"]["test"], "buy|sell")
    end
end

@testset "unused data cannot fill a last-test order" begin
    mktempdir() do dir
        splits = replace(_EXP_SPLITS, "test_size = 6" => "test_size = 4")
        path = _exp_config(dir; policy = "name = \"external\"\nhorizon_events = 2", splits)
        config = load_experiment_config(path)
        decide =
            ctx ->
                ctx.info_sequence == 22 ? OrderIntent(Buy, 1, 10_000; time_in_force = :ioc) :
                nothing
        run1 = run_experiment(
            config;
            decide,
            signal = ctx -> Dict("marker" => 1, "producer" => "test", "checkpoint" => "v1"),
        )
        run2 = run_experiment(config; decide, signal = ctx -> Dict("marker" => 2))
        @test run1.core_hash != run2.core_hash
        @test !haskey(run1.manifest["policy"], "max_inventory_lots")
        @test !haskey(run1.manifest["policy"], "order_lots")
        @test length(run1.calls) == 22
        @test run1.phase[(end - 1):end] == [:unused, :unused]
        @test isempty(run1.simulation.fills)
        @test run1.manifest["reproduction"]["command"] === nothing
        @test length(write_artifacts(run1, joinpath(dir, "external-out"))) == 7
        @test first(run1.snn)["signal"]["marker"] == 1
        busy_dir = mkdir(joinpath(dir, "busy"))
        pidfile =
            DendriteTrader.Experiments.mkpidlock(joinpath(busy_dir, ".dendritetrader-write-lock"))
        try
            @test_throws Exception write_artifacts(run1, busy_dir)
            @test readdir(busy_dir) == [".dendritetrader-write-lock"]
        finally
            close(pidfile)
        end
        @test !haskey(last(run1.snn)["outcome"], "events_3")
        @test_throws ArgumentError run_experiment(
            config;
            decide,
            signal = ctx -> Dict("overflow" => BigFloat("1e400")),
        )
        input = joinpath(dir, "trajectory.jsonl")
        mv(config.session_path, input)
        write(path, replace(read(path, String), basename(config.session_path) => basename(input)))
        input_bytes = read(input)
        run = run_experiment(load_experiment_config(path); decide)
        @test_throws ArgumentError write_artifacts(run, dir)
        @test read(input) == input_bytes
        @test !isfile(joinpath(dir, "metrics.json"))
        alias_dir = mkdir(joinpath(dir, "alias"))
        hardlink(input, joinpath(alias_dir, "trajectory.jsonl"))
        @test_throws ArgumentError write_artifacts(run, alias_dir)
        @test readdir(alias_dir) == ["trajectory.jsonl"]
        @test read(input) == input_bytes
        @test run1.simulation.result_hash == run2.simulation.result_hash
        @test run1.run_id != run2.run_id
        @test run1.manifest["policy"]["signal_sources"] ==
              [Dict("producer" => "test", "checkpoint" => "v1")]
    end
end

@testset "forecast labels stop at the test boundary" begin
    mktempdir() do dir
        splits = replace(_EXP_SPLITS, "test_size = 6" => "test_size = 4")
        result = run_experiment(load_experiment_config(_exp_config(dir; splits)))
        evaluation = result.metrics["forecast_evaluation"]["test"]
        @test evaluation["count"] == 2
        @test sum(sum, evaluation["confusion_matrix"]) == 2
    end
end

@testset "input identities and bounded session-end rewards" begin
    mktempdir() do dir
        splits = replace(_EXP_SPLITS, "test_size = 6" => "test_size = 4")
        config_path = _exp_config(
            dir;
            policy = "name = \"external\"\nhorizon_events = 2",
            splits,
            outcomes = "",
        )
        config = load_experiment_config(config_path)
        buy_once =
            ctx ->
                ctx.info_sequence == 19 ?
                OrderIntent(Buy, 1, first(first(ctx.snapshot.asks)); time_in_force = :ioc) : nothing
        result = run_experiment(config; decide = buy_once)
        @test length(result.simulation.fills) > 0
        row = only(filter(row -> row["sequence_id"] == 19, result.snn))
        @test haskey(row["outcome"], "session_end")
        @test row["outcome"]["session_end"] !== nothing
        @test last(result.simulation.ledger).ts_ns > result.session.events[22].exchange_ts_ns
        @test last(result.simulation.ledger).ts_ns < result.session.events[23].exchange_ts_ns

        # Both names were actually read. Hardlinks exercise file identity without
        # requiring symlink privileges on Windows.
        output = mkdir(joinpath(dir, "out"))
        hardlink(config_path, joinpath(output, "metrics.json"))
        before = read(config_path)
        @test_throws ArgumentError write_artifacts(result, output)
        @test read(config_path) == before
        @test readdir(output) == ["metrics.json"]

        # Capture remains tied to the original inode when the source name rotates.
        rm(joinpath(output, "metrics.json"))
        hardlink(config.session_path, joinpath(output, "trajectory.jsonl"))
        old_data = read(config.session_path)
        mv(config.session_path, joinpath(dir, "old-session.jsonl"))
        write(config.session_path, old_data)
        @test_throws ArgumentError write_artifacts(result, output)
        @test read(joinpath(output, "trajectory.jsonl")) == old_data
        @test readdir(output) == ["trajectory.jsonl"]
    end
end

@testset "effective horizons belong to the run identity" begin
    mktempdir() do dir
        config = load_experiment_config(_exp_config(dir))
        first_run = run_experiment(config)
        push!(config.horizons, OutcomeHorizonSpec("later", :events; n = 4))
        second_run = run_experiment(config)
        @test first_run.run_id != second_run.run_id
        @test first_run.manifest["reproduction"]["command"] !== nothing
        @test second_run.manifest["reproduction"]["command"] === nothing
        @test haskey(second_run.manifest["reproduction"], "horizon_override")
        @test !any(h -> h["name"] == "later", first_run.manifest["effective_outcome_horizons"])
        @test any(h -> h["name"] == "later", second_run.manifest["effective_outcome_horizons"])
        @test length(first_run.config.horizons) + 1 == length(second_run.config.horizons)
        @test_throws ArgumentError compare_experiments([first_run, second_run])
        push!(first_run.config.horizons, OutcomeHorizonSpec("later", :events; n = 4))
        @test_throws ArgumentError compare_experiments([first_run, second_run])
        push!(config.horizons, OutcomeHorizonSpec("later", :events; n = 1))
        @test_throws ArgumentError run_experiment(config)
    end
end

@testset "held-out experiment comparison" begin
    mktempdir() do dir
        config = load_experiment_config(_exp_config(dir))
        baseline = run_experiment(config)
        stationary_config = load_experiment_config(
            _exp_config(
                dir;
                policy = replace(_EXP_POLICY, "model = \"imbalance\"" => "model = \"stationary\""),
            ),
        )
        stationary = run_experiment(stationary_config)
        table = compare_experiments([baseline, stationary])
        @test length(table) == 2
        @test table[1]["initial_cash_subunits"] == baseline.simulation.initial_cash_subunits
        @test table[1]["signal_sources"] !== baseline.manifest["policy"]["signal_sources"]
        push!(table[1]["signal_sources"], Dict("test_mutation" => true))
        @test table[1]["signal_sources"] != baseline.manifest["policy"]["signal_sources"]
        @test table[1]["forecast_evaluation"]["count"] > 0
        @test table[2]["forecast_evaluation"]["count"] > 0
        @test table[1]["diagnostics"] == baseline.metrics["diagnostics"]
        @test haskey(table[1]["diagnostics"], "diagnostic_zero_cost")
        @test table[1]["test_outcomes"] == baseline.metrics["outcomes"]["test"]
        @test haskey(baseline.metrics["outcomes"], "validation")
        @test [entry["model"] for entry in table] == ["imbalance", "stationary"]
        default_policy = replace(_EXP_POLICY, "label_threshold_ticks = 0\n" => "")
        default_run =
            run_experiment(load_experiment_config(_exp_config(dir; policy = default_policy)))
        @test length(compare_experiments([baseline, default_run])) == 2
        negative_zero_policy =
            replace(_EXP_POLICY, "label_threshold_ticks = 0" => "label_threshold_ticks = -0.0")
        negative_zero =
            run_experiment(load_experiment_config(_exp_config(dir; policy = negative_zero_policy)))
        @test length(compare_experiments([baseline, negative_zero])) == 2
        large1 = replace(
            _EXP_POLICY,
            "label_threshold_ticks = 0" => "label_threshold_ticks = 9007199254740992",
        )
        large2 = replace(
            _EXP_POLICY,
            "label_threshold_ticks = 0" => "label_threshold_ticks = 9007199254740993",
        )
        run1 = run_experiment(load_experiment_config(_exp_config(dir; policy = large1)))
        run2 = run_experiment(load_experiment_config(_exp_config(dir; policy = large2)))
        @test_throws ArgumentError compare_experiments([run1, run2])
        external_config = load_experiment_config(
            _exp_config(dir; policy = "name = \"external\"\nhorizon_events = 2"),
        )
        external = run_experiment(external_config; decide = _ -> nothing)
        @test_throws ArgumentError compare_experiments([run1, external])
        @test length(
            compare_experiments([run1, external]; external_inference_settings_verified = true),
        ) == 2
        path = _exp_config(dir)
        digest = bytes2hex(sha256(read(joinpath(dir, "session.jsonl"))))
        write(path, replace(read(path, String), "[data]" => "[data]\nsha256 = \"$digest\""))
        pinned = run_experiment(load_experiment_config(path))
        @test length(compare_experiments([baseline, pinned])) == 2
        explicit = _exp_config(dir)
        write(explicit, replace(read(explicit, String), "[fees]" => "[fill]\nseed = 7\n[fees]"))
        @test length(
            compare_experiments([baseline, run_experiment(load_experiment_config(explicit))]),
        ) == 2
        write(explicit, replace(read(explicit, String), "seed = 7\n[fees]" => "seed = 8\n[fees]"))
        @test_throws ArgumentError compare_experiments([
            baseline,
            run_experiment(load_experiment_config(explicit)),
        ])
        @test_throws ArgumentError compare_experiments(ExperimentResult[])
        different = load_experiment_config(
            _exp_config(dir; splits = replace(_EXP_SPLITS, "test_size = 6" => "test_size = 4")),
        )
        @test_throws ArgumentError compare_experiments([baseline, run_experiment(different)])
    end
end

@testset "unused tail cannot change compact supervision" begin
    mktempdir() do dir
        splits = replace(_EXP_SPLITS, "test_size = 6" => "test_size = 4")
        path = _exp_config(dir; splits, outcomes = "")
        data = joinpath(dir, "session.jsonl")
        original = readlines(data)
        full = run_experiment(load_experiment_config(path))
        nearby = copy(original)
        nearby[23] = replace(nearby[23], "\"exchange_ts_ns\":2100" => "\"exchange_ts_ns\":2055")
        write(data, join(nearby, "\n") * "\n")
        adjacent = run_experiment(load_experiment_config(path))
        write(data, join(original[1:22], "\n") * "\n")
        truncated = run_experiment(load_experiment_config(path))
        unstamp(rows) = [Dict(k => v for (k, v) in row if k != "run_id") for row in rows]
        @test unstamp(full.snn) == unstamp(adjacent.snn) == unstamp(truncated.snn)
    end
end

@testset "forecast full exits respect risk limits" begin
    mktempdir() do dir
        config = load_experiment_config(_exp_config(dir; risk = "max_order_lots = 2"))
        @test_throws ArgumentError run_experiment(config)
        capped = load_experiment_config(
            _exp_config(dir; risk = "max_order_lots = 2\nmax_inventory_lots = 2"),
        )
        @test run_experiment(capped) isa ExperimentResult
    end
end

@testset "completed horizon averages exclude fallbacks" begin
    spec = OutcomeHorizonSpec("events", :events; n = 3)
    row(reason, pnl) = Dict(
        "phase" => "test",
        "decision" => Dict{String, Any}("evaluated" => true),
        "outcome" => Dict(
            "horizons" => Dict(
                "events" => Dict(
                    "paper_pnl_subunits" => pnl,
                    "max_adverse_excursion_subunits" => nothing,
                    "max_favorable_excursion_subunits" => nothing,
                    "end_reason" => reason,
                    "end_step" => 3,
                    "decision_fills" => 1,
                    "market_covered" => true,
                ),
            ),
        ),
    )
    aggregate = DendriteTrader.Experiments._outcome_aggregates(
        [row("horizon_reached", 10), row("session_end_fallback", -100)],
        [spec],
    )["events"]
    @test aggregate["count"] == 1
    @test aggregate["mean_window_pnl_subunits"] == 10
    @test aggregate["session_end_fallbacks"] == 1
    validation = row("horizon_reached", 10)
    validation["phase"] = "validation"
    test = row("horizon_reached", 20)
    grouped = DendriteTrader.Experiments._outcomes_by_phase([validation, test], [spec], [3, 3])
    test["outcome"]["horizons"]["events"]["paper_pnl_subunits"] = -200
    changed = DendriteTrader.Experiments._outcomes_by_phase([validation, test], [spec], [3, 3])
    @test grouped["validation"] == changed["validation"]
    @test grouped["test"] != changed["test"]
    validation["decision"]["phase_blocked_intents"] = [Dict("reason" => "phase_deadline")]
    @test isempty(
        DendriteTrader.Experiments._outcomes_by_phase([validation], [spec], [3])["validation"],
    )
    validation["decision"]["intents"] = [Dict("action" => "submit")]
    @test DendriteTrader.Experiments._outcomes_by_phase([validation], [spec], [3])["validation"]["events"]["count"] ==
          1
    validation["decision"]["intents"] = [Dict("action" => "cancel")]
    @test isempty(
        DendriteTrader.Experiments._outcomes_by_phase([validation], [spec], [3])["validation"],
    )
    validation["decision"]["intents"] = [Dict("action" => "submit")]
    validation["outcome"]["horizons"]["events"]["decision_fills"] = 0
    @test isempty(
        DendriteTrader.Experiments._outcomes_by_phase([validation], [spec], [3])["validation"],
    )
    @test isempty(
        DendriteTrader.Experiments._outcome_aggregates([row("horizon_reached", 10)], [spec], [2]),
    )
    only_fallback =
        DendriteTrader.Experiments._outcome_aggregates([row("session_end_fallback", -100)], [spec])["events"]
    @test only_fallback["mean_window_pnl_subunits"] === nothing
end

@testset "unused invalid book data is never replayed" begin
    mktempdir() do dir
        splits = replace(_EXP_SPLITS, "test_size = 6" => "test_size = 4")
        path = _exp_config(dir; splits)
        data = joinpath(dir, "session.jsonl")
        lines = readlines(data)
        lines[23] = _exp_event_json(_exp_bd(23, 2100, Bid, 1, -1))
        write(data, join(lines, "\n") * "\n")
        @test run_experiment(load_experiment_config(path)) isa ExperimentResult
    end
end

@testset "publication rejects changed trajectory before writing" begin
    mktempdir() do dir
        result = run_experiment(load_experiment_config(_exp_config(dir)))
        result.trajectories[1]["signal"] = Dict("modified" => true)
        target = joinpath(dir, "out")
        @test_throws ArgumentError write_artifacts(result, target)
        @test isempty(readdir(target))
    end
end

@testset "training rewards remain inside the training phase" begin
    mktempdir() do dir
        splits = replace(_EXP_SPLITS, "evaluate_on = \"test\"" => "evaluate_on = \"all\"")
        outcomes =
            "[[outcomes.horizons]]\nname = \"short\"\nkind = \"events\"\nn = 1\n" *
            "[[outcomes.horizons]]\nname = \"long\"\nkind = \"events\"\nn = 3\n" *
            "[[outcomes.horizons]]\nkind = \"session_end\""
        path =
            _exp_config(dir; splits, outcomes, policy = "name = \"external\"\nhorizon_events = 2")
        decide =
            ctx ->
                ctx.info_sequence == 8 ?
                OrderIntent(Buy, 1, first(first(ctx.snapshot.asks)); time_in_force = :ioc) : nothing
        result = run_experiment(load_experiment_config(path); decide)
        compact = only(filter(row -> row["sequence_id"] == 8, result.snn))
        audit = only(filter(row -> row["info_sequence"] == 8, result.trajectories))
        @test compact["decision_target"] == "buy"
        @test haskey(compact["outcome"], "short")
        @test !haskey(compact["outcome"], "long")
        @test !haskey(compact["outcome"], "session_end")
        @test haskey(audit["outcome"]["horizons"], "long")
        @test haskey(audit["outcome"]["horizons"], "session_end")
    end
end

@testset "publication uses the original normalization snapshot" begin
    mktempdir() do dir
        result = run_experiment(load_experiment_config(_exp_config(dir)))
        original = deepcopy(result.manifest["normalization"])
        result.normalizer.fitted = false
        original_threshold = result.manifest["config"]["policy"]["threshold"]
        result.config.source["policy"]["threshold"] = 0.99
        @test result.manifest["config"]["policy"]["threshold"] == original_threshold
        out = joinpath(dir, "out")
        write_artifacts(result, out)
        doc = JSON.parsefile(joinpath(out, "normalization.json"))
        @test doc["fitted"] === true
        @test doc["parameters"]["means"] == original["means"]
        @test occursin("RollingZScore fitted on train", read(joinpath(out, "summary.md"), String))
        snapshot = DendriteTrader.Experiments._snapshot_manifest(result)
        result.manifest["normalization"]["means"][1] += 1
        original_events = snapshot.metrics["events"]
        result.metrics["events"] += 1
        snapshot_out = joinpath(dir, "snapshot")
        write_artifacts(snapshot, snapshot_out)
        published = JSON.parsefile(joinpath(snapshot_out, "manifest.json"))
        normalization = JSON.parsefile(joinpath(snapshot_out, "normalization.json"))
        @test published["normalization"]["means"] == original["means"]
        @test normalization["parameters"]["means"] == published["normalization"]["means"]
        @test JSON.parsefile(joinpath(snapshot_out, "metrics.json"))["events"] == original_events
        @test occursin(
            "Events: $(original_events);",
            read(joinpath(snapshot_out, "summary.md"), String),
        )
    end
end

@testset "publication checks directory collisions before payload writes" begin
    mktempdir() do dir
        result = run_experiment(load_experiment_config(_exp_config(dir)))
        out = mkdir(joinpath(dir, "out"))
        payload = joinpath(out, "metrics.json")
        write(payload, "original")
        mkdir(joinpath(out, "manifest.json"))
        @test_throws ArgumentError write_artifacts(result, out)
        @test read(payload, String) == "original"
        @test sort(readdir(out)) == ["manifest.json", "metrics.json"]
    end
end

@testset "late validation observations cannot place orders" begin
    mktempdir() do dir
        splits =
            replace(_EXP_SPLITS, "evaluate_on = \"test\"" => "evaluate_on = \"validation_test\"")
        path = _exp_config(dir; splits, policy = "name = \"external\"\nhorizon_events = 2")
        write(
            path,
            replace(
                read(path, String),
                "[fees]" => "[feed]\nmodel = \"fixed_exchange_delay\"\ndelay_ns = 140\n[fees]",
            ),
        )
        called = Int[]
        decide =
            ctx -> begin
                push!(called, ctx.info_sequence)
                ctx.info_sequence == 16 ? OrderIntent(Buy, 1, 10_000; time_in_force = :ioc) :
                nothing
            end
        result =
            run_experiment(load_experiment_config(path); decide, signal = _ -> Dict("probe" => 1))
        @test !(16 in called)
        @test isempty(result.simulation.orders)
        row = only(filter(row -> row["info_sequence"] == 16, result.trajectories))
        @test row["decision"]["evaluated"] == false
        compact = only(filter(row -> row["sequence_id"] == 16, result.snn))
        @test all(
            isnothing(compact[key]) for
            key in ("features", "raw_features", "offline_train_normalized_features")
        )
        prediction = only(filter(row -> row["sequence"] == 16, result.predictions))
        @test only(filter(call -> call.info_sequence == 16, result.calls)).signal !== nothing
        @test prediction["features"] === nothing
        @test prediction["forecast"] === nothing
    end
end

@testset "validation intents cannot activate in a later phase" begin
    mktempdir() do dir
        splits =
            replace(_EXP_SPLITS, "evaluate_on = \"test\"" => "evaluate_on = \"validation_test\"")
        path = _exp_config(dir; splits, policy = "name = \"external\"\nhorizon_events = 2")
        text = replace(read(path, String), "order_entry_ns = 5" => "order_entry_ns = 120")
        write(
            path,
            replace(
                text,
                "[fees]" => "[feed]\nmodel = \"fixed_exchange_delay\"\ndelay_ns = 35\n[fees]",
            ),
        )
        decide =
            ctx ->
                ctx.info_sequence == 16 ? OrderIntent(Buy, 1, 10_000; time_in_force = :ioc) :
                nothing
        result = run_experiment(load_experiment_config(path); decide)
        @test only(result.simulation.orders).terminal_reason == "phase_deadline"
        @test any(point -> point.kind == :phase_expiry && point.ref == 1, result.simulation.ledger)
        @test !any(point -> point.kind == :activation && point.ref == 1, result.simulation.ledger)
        @test isempty(result.simulation.fills)
        audit = only(filter(row -> row["info_sequence"] == 16, result.trajectories))
        @test only(audit["decision"]["phase_blocked_intents"])["side"] == "buy"
        @test isempty(audit["outcome"]["horizons"])
        compact = only(filter(row -> row["sequence_id"] == 16, result.snn))
        @test compact["decision_target"] === nothing
        @test isempty(compact["outcome"])
        hold = run_experiment(load_experiment_config(path); decide = _ -> nothing)
        @test result.core_hash != hold.core_hash
        @test result.run_id != hold.run_id
        rejected = run_experiment(
            load_experiment_config(path);
            decide = ctx -> ctx.info_sequence == 16 ? OrderIntent(Buy, 101, 102) : nothing,
        )
        rejected_row = only(filter(row -> row["info_sequence"] == 16, rejected.trajectories))
        rejected_intent = only(rejected_row["decision"]["phase_blocked_intents"])
        @test rejected_intent["accepted"] === false
        @test rejected_intent["submission_reason"] == "order_size_limit"
        @test rejected_intent["venue_status"] == "rejected"
        @test rejected_intent["order_id"] == 1
        @test rejected_row["outcome"]["status"] == "rejected"
        rejected_prediction = only(filter(row -> row["sequence"] == 16, rejected.predictions))
        @test rejected_prediction["rejected"] == 1
        @test rejected_prediction["action"] == "submit"
        mixed = run_experiment(
            load_experiment_config(path);
            decide = ctx ->
                ctx.info_sequence == 16 ?
                [OrderIntent(Buy, 1, 102), OrderIntent(Buy, 101, 102)] : nothing,
        )
        mixed_row = only(filter(row -> row["info_sequence"] == 16, mixed.trajectories))
        mixed_prediction = only(filter(row -> row["sequence"] == 16, mixed.predictions))
        @test mixed_row["outcome"]["status"] == "no_fill"
        @test mixed_prediction["accepted"] == 1
        @test mixed_prediction["rejected"] == 1
        write(
            path,
            replace(
                read(path, String),
                "order_entry_ns = 120" => "order_entry_ns = 9223372036854775807",
            ),
        )
        huge = run_experiment(load_experiment_config(path); decide)
        @test only(huge.simulation.orders).terminal_reason == "phase_deadline"
        @test isempty(huge.simulation.fills)
    end
end

@testset "terminal phase accepts activation beyond the replay clock" begin
    mktempdir() do dir
        path = _exp_config(dir; policy = "name = \"external\"\nhorizon_events = 2")
        write(
            path,
            replace(
                read(path, String),
                "order_entry_ns = 5" => "order_entry_ns = 9223372036854775807",
            ),
        )
        result = run_experiment(
            load_experiment_config(path);
            decide = ctx -> ctx.info_sequence == 19 ? OrderIntent(Buy, 1, 102) : nothing,
        )
        order = only(result.simulation.orders)
        @test order.activation_ts_ns > typemax(Int64)
        @test order.terminal_reason == "session_end_unfilled"
        @test isempty(result.simulation.fills)
        row = only(filter(row -> row["info_sequence"] == 19, result.trajectories))
        @test isempty(row["decision"]["phase_blocked_intents"])
        @test only(row["decision"]["intents"])["accepted"]
        write(
            path,
            replace(
                read(path, String),
                "order_entry_ns = 9223372036854775807" => "order_entry_ns = 9223372036854773897",
            ),
        )
        edge = run_experiment(
            load_experiment_config(path);
            decide = ctx -> ctx.info_sequence == 19 ? OrderIntent(Buy, 1, 102) : nothing,
        )
        @test only(edge.simulation.orders).terminal_reason == "activation_after_session_end"
        write(
            path,
            replace(
                read(path, String),
                "order_entry_ns = 9223372036854773897" => "order_entry_ns = 9223372036854775807",
            ),
        )
        write(path, replace(read(path, String), "report_ns = 5\n" => ""))
        default_report = run_experiment(
            load_experiment_config(path);
            decide = ctx -> ctx.info_sequence == 19 ? OrderIntent(Buy, 1, 102) : nothing,
        )
        @test only(default_report.simulation.orders).terminal_reason == "session_end_unfilled"
        write(
            path,
            replace(
                read(path, String),
                "order_entry_ns = 9223372036854775807" => "order_entry_ns = 5\nreport_ns = 9223372036854773807",
            ),
        )
        empty_result = run_experiment(load_experiment_config(path); decide = _ -> nothing)
        @test isempty(empty_result.simulation.fills)
        filled = run_experiment(
            load_experiment_config(path);
            decide = ctx ->
                ctx.info_sequence == 19 ? OrderIntent(Buy, 1, 102; time_in_force = :ioc) : nothing,
        )
        @test length(filled.simulation.fills) == 1
        @test_throws ArgumentError run_experiment(
            load_experiment_config(path);
            decide = ctx ->
                ctx.info_sequence == 21 ? OrderIntent(Buy, 1, 102; time_in_force = :ioc) : nothing,
        )
    end
end

@testset "pending order visibility is causal across phase boundaries" begin
    mktempdir() do root
        pending = Int[]
        for boundary_ts in (1500, 1470)
            dir = mktempdir(root)
            splits = replace(_EXP_SPLITS, "evaluate_on = \"test\"" => "evaluate_on = \"all\"")
            path = _exp_config(dir; splits, policy = "name = \"external\"\nhorizon_events = 2")
            write(path, replace(read(path, String), "order_entry_ns = 5" => "order_entry_ns = 120"))
            events = _exp_events()
            if boundary_ts != 1500
                events[11] = _exp_tp(11, boundary_ts, Buy, 104, 4)
            end
            write(joinpath(dir, "session.jsonl"), join(_exp_event_json.(events), "\n") * "\n")
            decide =
                ctx ->
                    ctx.info_sequence == 8 ? OrderIntent(Buy, 1, 102; time_in_force = :ioc) :
                    ctx.info_sequence == 9 && boundary_ts == 1470 ?
                    CancelIntent(only(ctx.open_orders).order_id) : nothing
            signal = ctx -> Dict("pending" => length(ctx.open_orders))
            result = run_experiment(load_experiment_config(path); decide, signal)
            row = only(filter(row -> row["info_sequence"] == 9, result.trajectories))
            push!(pending, row["signal"]["pending"])
            if boundary_ts == 1470
                @test only(result.simulation.orders).status == :cancelled
                @test isempty(result.simulation.fills)
                submitted = only(filter(row -> row["info_sequence"] == 8, result.trajectories))
                blocked = only(submitted["decision"]["phase_blocked_intents"])
                @test blocked["order_id"] == 1
                @test blocked["accepted"] === true
                @test blocked["venue_status"] == "cancelled"
            end
        end
        @test pending == [1, 1]
    end
end

@testset "blocked cancellation preserves rejection reason" begin
    mktempdir() do dir
        splits =
            replace(_EXP_SPLITS, "evaluate_on = \"test\"" => "evaluate_on = \"validation_test\"")
        path = _exp_config(dir; splits, policy = "name = \"external\"\nhorizon_events = 2")
        write(path, replace(read(path, String), "cancel_ns = 5" => "cancel_ns = 120"))
        result = run_experiment(
            load_experiment_config(path);
            decide = ctx -> ctx.info_sequence == 16 ? CancelIntent(999) : nothing,
        )
        row = only(filter(row -> row["info_sequence"] == 16, result.trajectories))
        blocked = only(row["decision"]["phase_blocked_intents"])
        @test blocked["order_id"] == 999
        @test blocked["accepted"] === false
        @test blocked["cancellation_reason"] == "cancel_unknown_or_terminal"
        @test only(filter(record -> record.action == :cancel, result.simulation.decisions)).reason ==
              blocked["cancellation_reason"]
        mixed = run_experiment(
            load_experiment_config(path);
            decide = ctx ->
                ctx.info_sequence == 16 ? [OrderIntent(Buy, 1, 102), CancelIntent(999)] : nothing,
        )
        mixed_row = only(filter(row -> row["info_sequence"] == 16, mixed.trajectories))
        prediction = only(filter(row -> row["sequence"] == 16, mixed.predictions))
        @test mixed_row["decision"]["action"] == "mixed"
        @test prediction["action"] == "mixed"
        @test prediction["accepted"] == 1
        @test prediction["rejected"] == 1
        write(
            path,
            replace(
                replace(read(path, String), "order_entry_ns = 5" => "order_entry_ns = 120"),
                "cancel_ns = 120" => "cancel_ns = 5",
            ),
        )
        reversed = run_experiment(
            load_experiment_config(path);
            decide = ctx ->
                ctx.info_sequence == 16 ? [OrderIntent(Buy, 1, 102), CancelIntent(999)] : nothing,
        )
        reversed_row = only(filter(row -> row["info_sequence"] == 16, reversed.trajectories))
        reversed_prediction = only(filter(row -> row["sequence"] == 16, reversed.predictions))
        @test reversed_row["outcome"]["status"] == "no_fill"
        @test isempty(reversed_row["outcome"]["horizons"])
        @test reversed_prediction["accepted"] == 1
        @test reversed_prediction["rejected"] == 1
    end
end

@testset "validation orders can remain exposed in continuous test" begin
    mktempdir() do dir
        splits =
            replace(_EXP_SPLITS, "evaluate_on = \"test\"" => "evaluate_on = \"validation_test\"")
        path = _exp_config(dir; splits, policy = "name = \"external\"\nhorizon_events = 2")
        session = joinpath(dir, "session.jsonl")
        data = read(session, String)
        data = replace(
            data,
            _exp_event_json(_exp_events()[20]) =>
                _exp_event_json(_exp_tp(20, 1950, Sell, 101, 100)),
        )
        write(session, data)
        decide = ctx -> ctx.info_sequence == 16 ? OrderIntent(Buy, 1, 101) : nothing
        result = run_experiment(load_experiment_config(path); decide)
        @test any(fill -> fill.exchange_ts_ns == 1950, result.simulation.fills)
        @test only(filter(row -> row["sequence_id"] == 17, result.snn))["prior_phase_exposure"] ===
              true
        @test only(filter(row -> row["info_sequence"] == 17, result.trajectories))["prior_phase_exposure"] ===
              true
        @test only(filter(row -> row["info_sequence"] == 11, result.trajectories))["prior_phase_exposure"] ===
              false
        row = only(filter(row -> row["info_sequence"] == 19, result.trajectories))
        @test only(row["paper_account"]["reported_open_orders"])["side"] == "buy"
        @test result.metrics["test_evaluation_exposure"] ==
              "continuous_prior_phase_orders_and_account"
        @test all(
            row -> row["prior_phase_exposure"],
            filter(row -> row["phase"] == "test", result.snn),
        )
        @test_throws ArgumentError compare_experiments([result])
    end
end

@testset "all-mode validation discloses prior exposure" begin
    mktempdir() do dir
        splits = replace(_EXP_SPLITS, "evaluate_on = \"test\"" => "evaluate_on = \"all\"")
        path = _exp_config(dir; splits, policy = "name = \"external\"\nhorizon_events = 2")
        session = joinpath(dir, "session.jsonl")
        data = replace(
            read(session, String),
            _exp_event_json(_exp_events()[14]) =>
                _exp_event_json(_exp_tp(14, 1650, Sell, 101, 100)),
        )
        write(session, data)
        decide = ctx -> ctx.info_sequence == 10 ? OrderIntent(Buy, 1, 101) : nothing
        result = run_experiment(load_experiment_config(path); decide)
        @test any(fill -> fill.exchange_ts_ns == 1650, result.simulation.fills)
        @test all(
            row -> row["prior_phase_exposure"],
            filter(row -> row["phase"] == "validation", result.snn),
        )
        @test all(
            row -> row["prior_phase_exposure"],
            filter(row -> row["phase"] == "validation", result.trajectories),
        )
        @test all(
            row -> row["prior_phase_exposure"],
            filter(row -> row["phase"] == "embargo", result.snn),
        )
        @test all(
            row -> row["prior_phase_exposure"],
            filter(row -> row["phase"] == "embargo", result.trajectories),
        )
    end
end

@testset "experiment retains top of book but callback sees full depth" begin
    mktempdir() do dir
        path = _exp_config(dir; policy = "name = \"external\"\nhorizon_events = 2")
        max_depth = Ref(0)
        decide =
            ctx -> begin
                max_depth[] = max(max_depth[], length(ctx.snapshot.bids), length(ctx.snapshot.asks))
                empty!(ctx.snapshot.bids)
                nothing
            end
        result = run_experiment(load_experiment_config(path); decide)
        @test max_depth[] > 1
        @test all(s -> length(s.bids) <= 1 && length(s.asks) <= 1, result.snapshots)
        @test all(c -> length(c.snapshot.bids) <= 1 && length(c.snapshot.asks) <= 1, result.calls)
        reconstructed = replay!(OrderBookState(:SIM, "XYZ"), result.session)
        @test maximum(length(s.bids) for s in reconstructed) > 1
        @test only(filter(row -> row["info_sequence"] == 19, result.trajectories))["market"]["best_bid_ticks"] !==
              nothing
    end
end

@testset "review regressions: inputs, seeds, and bounded snapshots" begin
    mktempdir() do dir
        path = _exp_config(dir)
        text = read(path, String)
        text = replace(text, "seed = 7" => "seed = 0x8000000000000000")
        text =
            replace(text, "label_threshold_ticks = 0" => "label_threshold_ticks = 9007199254740993")
        write(path, text)
        config = load_experiment_config(path)
        @test config.seed == UInt64(0x8000000000000000)
        @test config.fill_model.seed == config.seed
        @test config.label_threshold_ticks === Int64(9007199254740993)
        write(path, replace(text, "[fees]" => "[fill]\nseed = 0xffffffffffffffff\n[fees]"))
        @test load_experiment_config(path).fill_model.seed == typemax(UInt64)
        target = joinpath(dir, "existing")
        write(target, "original")
        @test_throws Exception DendriteTrader.Experiments._write_atomic(target, "changed")
        @test read(target, String) == "original"
        book = OrderBookState(:SIM, "XYZ")
        for i in 1:1000
            book.bids[i] = 1
            book.asks[2000 + i] = 1
        end
        top = snapshot(book; depth = 1)
        @test Base.summarysize(top.bids) < 200
        @test Base.summarysize(top.asks) < 200
    end
end

@testset "unused duplicate sequences cannot relabel test" begin
    mktempdir() do dir
        splits = replace(_EXP_SPLITS, "test_size = 6" => "test_size = 4")
        path = _exp_config(dir; splits)
        session = joinpath(dir, "session.jsonl")
        data = read(session, String)
        old = _exp_event_json(_exp_events()[23])
        write(session, replace(data, old => replace(old, "\"sequence\":23" => "\"sequence\":19")))
        result = run_experiment(load_experiment_config(path))
        @test only(filter(row -> row["info_sequence"] == 19, result.trajectories))["phase"] ==
              "test"
    end
end

@testset "session path follows the resolved config directory" begin
    if !Sys.iswindows()
        mktempdir() do dir
            archive = mkdir(joinpath(dir, "archive"))
            mkdir(joinpath(archive, "sub"))
            _exp_config(archive)
            symlink(joinpath(archive, "sub"), joinpath(dir, "link"))
            path = joinpath(dir, "link", "..", "experiment.toml")
            config = load_experiment_config(path)
            @test realpath(config.session_path) == realpath(joinpath(archive, "session.jsonl"))
        end
    end
end

@testset "phase boundaries reject timestamp ties" begin
    mktempdir() do dir
        path = _exp_config(dir)
        session = joinpath(dir, "session.jsonl")
        data = read(session, String)
        old = _exp_event_json(_exp_events()[17])
        replacement = _exp_event_json(_exp_tp(17, 1750, Sell, 102, 4))
        write(session, replace(data, old => replacement))
        @test_throws ArgumentError run_experiment(load_experiment_config(path))
    end
end

@testset "unvalued outcomes are absent from compact rewards" begin
    mktempdir() do dir
        horizons = "[[outcomes.horizons]]\nname = \"one\"\nkind = \"events\"\nn = 1"
        path = _exp_config(
            dir;
            policy = "name = \"external\"\nhorizon_events = 2",
            outcomes = horizons,
        )
        session = joinpath(dir, "session.jsonl")
        events = _exp_events()
        for i in eachindex(events)
            event = events[i]
            if event isa BookDelta && event.side == Bid
                events[i] = _exp_tp(event.sequence, event.exchange_ts_ns, Buy, 102, 1)
            end
        end
        write(session, join(_exp_event_json.(events), "\n") * "\n")
        decide =
            ctx ->
                ctx.info_sequence == 19 ? OrderIntent(Buy, 1, 10000; time_in_force = :ioc) : nothing
        result = run_experiment(load_experiment_config(path); decide)
        @test !isempty(result.simulation.fills)
        audit = only(filter(row -> row["info_sequence"] == 19, result.trajectories))
        compact = only(filter(row -> row["sequence_id"] == 19, result.snn))
        @test audit["outcome"]["horizons"]["one"]["paper_pnl_subunits"] === nothing
        @test !haskey(compact["outcome"], "one")
        @test !haskey(compact["outcome_end_ts_ns"], "one")
        hold = only(filter(row -> row["info_sequence"] == 20, result.trajectories))
        @test hold["outcome"]["horizons"]["one"]["max_drawdown_subunits"] === nothing
    end
end

@testset "stale endpoint marks are not compact rewards" begin
    mktempdir() do dir
        horizons = "[[outcomes.horizons]]\nname = \"one\"\nkind = \"events\"\nn = 1"
        path = _exp_config(
            dir;
            policy = "name = \"external\"\nhorizon_events = 2",
            outcomes = horizons,
        )
        events = _exp_events()
        for i in eachindex(events)
            event = events[i]
            if event.sequence == 20
                events[i] = _exp_bd(20, event.exchange_ts_ns, Bid, 100, -10)
            elseif event.sequence == 21
                events[i] = _exp_bd(21, event.exchange_ts_ns, Bid, 90, 10)
            elseif event isa BookDelta && event.side == Bid && event.sequence != 1
                events[i] = _exp_tp(event.sequence, event.exchange_ts_ns, Buy, 102, 1)
            end
        end
        write(joinpath(dir, "session.jsonl"), join(_exp_event_json.(events), "\n") * "\n")
        decide =
            ctx ->
                ctx.info_sequence == 19 ? OrderIntent(Buy, 1, 10000; time_in_force = :ioc) : nothing
        result = run_experiment(load_experiment_config(path); decide)
        row =
            only(filter(row -> row["info_sequence"] == 19, result.trajectories))["outcome"]["horizons"]["one"]
        @test row["end_mark_status"] == "stale"
        @test row["paper_pnl_subunits"] !== nothing
        compact = only(filter(row -> row["sequence_id"] == 19, result.snn))
        @test !haskey(compact["outcome"], "one")
        @test result.metrics["outcomes"]["test"]["one"]["stale_mark_windows"] > 0
        stale_start =
            only(filter(row -> row["info_sequence"] == 20, result.trajectories))["outcome"]["horizons"]["one"]
        @test stale_start["start_mark_status"] == "stale"
        @test stale_start["end_mark_status"] == "fresh"
        @test !haskey(only(filter(row -> row["sequence_id"] == 20, result.snn))["outcome"], "one")
    end
end

@testset "mixed phase-blocked batch retains executed reward" begin
    mktempdir() do dir
        splits =
            replace(_EXP_SPLITS, "evaluate_on = \"test\"" => "evaluate_on = \"validation_test\"")
        horizons = "[[outcomes.horizons]]\nname = \"one\"\nkind = \"events\"\nn = 1"
        path = _exp_config(
            dir;
            splits,
            outcomes = horizons,
            policy = "name = \"external\"\nhorizon_events = 2",
        )
        write(path, replace(read(path, String), "cancel_ns = 5" => "cancel_ns = 120"))
        decide =
            ctx -> begin
                if ctx.info_sequence == 13
                    OrderIntent(Buy, 1, 100)
                elseif ctx.info_sequence == 15
                    [
                        OrderIntent(Buy, 1, 104; time_in_force = :ioc),
                        CancelIntent(only(ctx.open_orders).order_id),
                    ]
                else
                    nothing
                end
            end
        result = run_experiment(load_experiment_config(path); decide)
        row = only(filter(x -> x["sequence_id"] == 15, result.snn))
        @test row["decision_target"] == "buy"
        @test haskey(row["outcome"], "one")
    end
end

@testset "forecast training split must exceed label horizon" begin
    mktempdir() do dir
        splits = replace(_EXP_SPLITS, "train_size = 10" => "train_size = 2")
        @test_throws ArgumentError load_experiment_config(_exp_config(dir; splits))
        too_short = replace(_EXP_SPLITS, "train_size = 10" => "train_size = 3")
        @test_throws ArgumentError load_experiment_config(_exp_config(dir; splits = too_short))
        @test load_experiment_config(
            _exp_config(dir; splits, policy = "name = \"external\"\nhorizon_events = 2"),
        ).train_size == 2
    end
end

@testset "zero cost diagnostics are published" begin
    mktempdir() do dir
        path = _exp_config(dir)
        write(
            path,
            replace(
                read(path, String),
                "maker_fee_ppm = 10" => "maker_fee_ppm = 0",
                "taker_fee_ppm = 10" => "taker_fee_ppm = 0",
            ),
        )
        result = run_experiment(load_experiment_config(path))
        @test result.manifest["diagnostics"]["diagnostic_zero_cost"] === true
        @test result.manifest["diagnostics"]["diagnostic_zero_latency"] === false
        out = joinpath(dir, "out")
        write_artifacts(result, out)
        @test JSON.parsefile(joinpath(out, "manifest.json"))["diagnostics"]["diagnostic_zero_cost"] ===
              true
        @test occursin(
            "diagnostic run, not a profitability claim",
            read(joinpath(out, "summary.md"), String),
        )
    end
end

@testset "effective zero cost identifies cost-free fills" begin
    mktempdir() do dir
        path = _exp_config(dir; policy = "name = \"external\"\nhorizon_events = 2")
        write(path, replace(read(path, String), "taker_fee_ppm = 10" => "taker_fee_ppm = 0"))
        decide =
            ctx ->
                ctx.info_sequence == 19 ? OrderIntent(Buy, 1, 10000; time_in_force = :ioc) : nothing
        result = run_experiment(load_experiment_config(path); decide)
        @test !isempty(result.simulation.fills)
        @test result.metrics["diagnostics"]["effective_zero_cost"]
        @test !result.metrics["diagnostics"]["diagnostic_zero_cost"]
        @test result.metrics["simulation"]["drawdown_sampling"] == "ledger_steps"
    end
end

@testset "dangling artifact links fail before publication" begin
    if !Sys.iswindows()
        mktempdir() do dir
            result = run_experiment(load_experiment_config(_exp_config(dir)))
            out = mkdir(joinpath(dir, "out"))
            symlink(joinpath(dir, "missing"), joinpath(out, "manifest.json"))
            @test_throws ArgumentError write_artifacts(result, out)
            @test readdir(out) == ["manifest.json"]
            @test islink(joinpath(out, "manifest.json"))
        end
    end
end

@testset "publication rejects mutated compact trajectory" begin
    mktempdir() do dir
        result = run_experiment(load_experiment_config(_exp_config(dir)))
        result.snn[1]["decision_target"] = "buy"
        out = joinpath(dir, "out")
        @test_throws ArgumentError write_artifacts(result, out)
        @test isempty(readdir(out))
    end
end

@testset "publication and comparison reject mutated metrics" begin
    mktempdir() do dir
        result = run_experiment(load_experiment_config(_exp_config(dir)))
        result.metrics["simulation"]["fills"] = -1
        out = joinpath(dir, "out")
        @test_throws ArgumentError write_artifacts(result, out)
        @test isempty(readdir(out))
        @test_throws ArgumentError compare_experiments([result])
    end
end

@testset "zero feed delay is diagnostic" begin
    mktempdir() do dir
        path = _exp_config(dir)
        write(
            path,
            replace(
                read(path, String),
                "[fees]" => "[feed]\nmodel = \"fixed_exchange_delay\"\ndelay_ns = 0\n[fees]",
            ),
        )
        result = run_experiment(load_experiment_config(path))
        @test result.metrics["diagnostics"]["diagnostic_zero_latency"] === true
        @test result.manifest["diagnostics"]["diagnostic_zero_latency"] === true
        @test "feed_delay_ns" in result.manifest["diagnostics"]["zero_latency_components"]
        for phase in ("validation", "test")
            @test result.metrics["forecast_evaluation"][phase]["zero_delay_anchors"] ==
                  result.metrics["forecast_evaluation"][phase]["count"]
        end
        @test compare_experiments([result])[1]["diagnostics"]["diagnostic_zero_latency"] === true
    end
end

@testset "zero-delay recorded feed is diagnostic" begin
    mktempdir() do dir
        path = _exp_config(dir)
        events = _exp_events()
        lines = [
            replace(
                _exp_event_json(e),
                "\"receive_ts_ns\":$(e.receive_ts_ns)" => "\"receive_ts_ns\":$(e.exchange_ts_ns)",
            ) for e in events
        ]
        write(joinpath(dir, "session.jsonl"), join(lines, "\n") * "\n")
        result = run_experiment(load_experiment_config(path))
        @test result.metrics["diagnostics"]["diagnostic_zero_latency"] === true
        @test "recorded_feed_delay_ns" in result.manifest["diagnostics"]["zero_latency_components"]
        @test compare_experiments([result])[1]["diagnostics"]["diagnostic_zero_latency"] === true
    end
end

@testset "mixed recorded feed delay is diagnostic" begin
    mktempdir() do dir
        path = _exp_config(dir)
        events = _exp_events()
        lines = [
            i == 19 ?
            replace(_exp_event_json(e), "\"receive_ts_ns\":1910" => "\"receive_ts_ns\":1900") :
            _exp_event_json(e) for (i, e) in enumerate(events)
        ]
        write(joinpath(dir, "session.jsonl"), join(lines, "\n") * "\n")
        result = run_experiment(load_experiment_config(path))
        @test "recorded_feed_delay_ns" in result.metrics["diagnostics"]["zero_latency_components"]
        @test result.manifest["diagnostics"]["diagnostic_zero_latency"] === true
    end
end

@testset "instantaneous validation forecasts are diagnostic" begin
    mktempdir() do dir
        path = _exp_config(dir)
        lines = [
            13 <= i <= 16 ?
            replace(
                _exp_event_json(e),
                "\"receive_ts_ns\":$(e.receive_ts_ns)" => "\"receive_ts_ns\":$(e.exchange_ts_ns)",
            ) : _exp_event_json(e) for (i, e) in enumerate(_exp_events())
        ]
        write(joinpath(dir, "session.jsonl"), join(lines, "\n") * "\n")
        result = run_experiment(load_experiment_config(path))
        @test result.metrics["forecast_evaluation"]["validation"]["count"] > 0
        @test result.metrics["forecast_evaluation"]["validation"]["zero_delay_anchors"] > 0
        @test !(
            "recorded_feed_delay_ns" in result.metrics["diagnostics"]["zero_latency_components"]
        )
        lines = [
            i == 16 ?
            replace(
                _exp_event_json(e),
                "\"receive_ts_ns\":$(e.receive_ts_ns)" => "\"receive_ts_ns\":$(e.exchange_ts_ns)",
            ) : _exp_event_json(e) for (i, e) in enumerate(_exp_events())
        ]
        write(joinpath(dir, "session.jsonl"), join(lines, "\n") * "\n")
        targets_only = run_experiment(load_experiment_config(path))
        @test targets_only.metrics["forecast_evaluation"]["validation"]["zero_delay_anchors"] == 0
    end
end

@testset "comparison detects changed execution assumptions" begin
    mktempdir() do dir
        result = run_experiment(load_experiment_config(_exp_config(dir)))
        @test result.manifest["assumptions"] !== result.simulation.assumptions
        result.manifest["assumptions"]["fees"]["taker_fee_ppm"] = 123
        @test result.simulation.assumptions["fees"]["taker_fee_ppm"] != 123
        @test_throws ArgumentError write_artifacts(result, joinpath(dir, "out"))
        result.simulation.assumptions["fees"]["taker_fee_ppm"] = 123
        @test_throws ArgumentError compare_experiments([result])
    end
end

@testset "comparison rejects modified horizon definitions" begin
    mktempdir() do dir
        result = run_experiment(load_experiment_config(_exp_config(dir)))
        result.manifest["effective_outcome_horizons"][1]["n"] = 99
        @test_throws ArgumentError compare_experiments([result])
        @test_throws ArgumentError write_artifacts(result, joinpath(dir, "out"))
    end
end

@testset "publication rejects modified normalization metadata" begin
    mktempdir() do dir
        result = run_experiment(load_experiment_config(_exp_config(dir)))
        sort!(result.manifest["normalization"]["feature_names"])
        out = joinpath(dir, "out")
        @test_throws ArgumentError write_artifacts(result, out)
        @test isempty(readdir(out))
    end
end

@testset "comparison rejects modified manifest assumptions and normalization" begin
    mktempdir() do dir
        for key in ("assumptions", "normalization")
            result = run_experiment(load_experiment_config(_exp_config(dir)))
            result.manifest[key]["changed"] = true
            @test_throws ArgumentError compare_experiments([result])
        end
    end
end

@testset "comparison verifies execution environment" begin
    mktempdir() do dir
        result = run_experiment(load_experiment_config(_exp_config(dir)))
        @test length(result.manifest["code"]["source_sha256"]) == 64
        result.manifest["code"]["source_sha256"] = "different"
        @test_throws ArgumentError compare_experiments([result])
        result.manifest["code"]["manifest_toml_sha256"] = "different"
        @test_throws ArgumentError compare_experiments([result])
        result.manifest["code"]["julia_version"] = "0.0.0"
        @test_throws ArgumentError compare_experiments([result])
    end
end

@testset "comparison rejects changed loaded source" begin
    mktempdir() do dir
        ref = DendriteTrader.Experiments._LOADED_SOURCE_SHA
        original = ref[]
        try
            ref[] = "old-loaded-source"
            result = run_experiment(load_experiment_config(_exp_config(dir)))
            @test_throws ArgumentError compare_experiments([result])
        finally
            ref[] = original
        end
    end
end

@testset "publication rejects modified environment metadata" begin
    mktempdir() do dir
        for key in (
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
            "dependencies",
            "loaded_dependencies_match",
            "manifest_toml_sha256",
        )
            result = run_experiment(load_experiment_config(_exp_config(dir)))
            result.manifest["code"][key] = "altered"
            out = joinpath(dir, "out-" * key)
            @test_throws ArgumentError write_artifacts(result, out)
            @test isempty(readdir(out))
        end
    end
end

@testset "comparison rejects switched dependency environment" begin
    mktempdir() do dir
        ref = DendriteTrader.Experiments._LOADED_PROJECT
        original = ref[]
        try
            ref[] = joinpath(dir, "other-project.toml")
            result = run_experiment(load_experiment_config(_exp_config(dir)))
            @test_throws ArgumentError compare_experiments([result])
        finally
            ref[] = original
        end
    end
end

@testset "comparison rejects different BLAS thread counts" begin
    original = BLAS.get_num_threads()
    try
        mktempdir() do dir
            config = load_experiment_config(_exp_config(dir))
            BLAS.set_num_threads(1)
            first_run = run_experiment(config)
            BLAS.set_num_threads(2)
            second_run = run_experiment(config)
            @test_throws ArgumentError compare_experiments([first_run, second_run])
            BLAS.set_num_threads(1)
            external = load_experiment_config(
                _exp_config(dir; policy = "name = \"external\"\nhorizon_events = 2"),
            )
            changed = run_experiment(external; decide = _ -> (BLAS.set_num_threads(2); nothing))
            @test !changed.manifest["code"]["blas_backend"]["endpoint_snapshots_match"]
            @test_throws ArgumentError compare_experiments(
                [changed];
                external_inference_settings_verified = true,
            )
        end
    finally
        BLAS.set_num_threads(original)
    end
end

@testset "comparison ignores equivalent checkout paths" begin
    mktempdir() do dir
        first_run = run_experiment(load_experiment_config(_exp_config(dir)))
        second_run = run_experiment(load_experiment_config(_exp_config(dir)))
        code = second_run.manifest["code"]
        code["active_project"] = joinpath(dir, "other", "Project.toml")
        code["loaded_project"] = code["active_project"]
        keys = (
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
        for (run, path, digest) in
            ((first_run, "checkout-a", "manifest-a"), (second_run, "checkout-b", "manifest-b"))
            c = run.manifest["code"]
            c["dependencies"]["DendriteTrader"] = [
                Dict(
                    "uuid" => "package",
                    "version" => "1",
                    "path" => path,
                    "git_tree_sha1" => nothing,
                ),
            ]
            c["manifest_toml_sha256"] = digest
            c["loaded_manifest_sha256"] = digest
            run.manifest["hashes"]["environment_sha256"] = bytes2hex(
                sha256(DendriteTrader.Experiments._canon(Dict(key => c[key] for key in keys))),
            )
        end
        reseal(run) = ExperimentResult(
            (
                name == :hashes_hash ?
                bytes2hex(sha256(DendriteTrader.Experiments._canon(run.manifest["hashes"]))) :
                name == :metadata_hash ?
                DendriteTrader.Experiments._metadata_hash(run.manifest) : getfield(run, name)
                for name in fieldnames(ExperimentResult)
            )...,
        )
        first_run = reseal(first_run)
        second_run = reseal(second_run)
        @test length(compare_experiments([first_run, second_run])) == 2
        for key in (
            "os",
            "arch",
            "julia_threads",
            "julia_interactive_threads",
            "active_extensions",
            "loaded_package_ids",
            "blas_backend",
        )
            original = code[key]
            code[key] =
                key == "blas_backend" ? merge(original, Dict("threads" => -1)) :
                key in ("julia_threads", "julia_interactive_threads") ? -1 :
                key in ("active_extensions", "loaded_package_ids") ? ["different"] : "different"
            second_run.manifest["hashes"]["environment_sha256"] = bytes2hex(
                sha256(DendriteTrader.Experiments._canon(Dict(key => code[key] for key in keys))),
            )
            @test_throws ArgumentError compare_experiments([first_run, reseal(second_run)])
            code[key] = original
        end
        for field in ("thread_settings_verified", "all_forwards_attributed")
            code["blas_backend"][field] = false
            second_run.manifest["hashes"]["environment_sha256"] = bytes2hex(
                sha256(DendriteTrader.Experiments._canon(Dict(key => code[key] for key in keys))),
            )
            @test_throws ArgumentError compare_experiments([reseal(second_run)])
            code["blas_backend"][field] = true
        end
        code["extensions_unchanged"] = false
        second_run.manifest["hashes"]["environment_sha256"] = bytes2hex(
            sha256(DendriteTrader.Experiments._canon(Dict(key => code[key] for key in keys))),
        )
        @test_throws ArgumentError compare_experiments([reseal(second_run)])
        code["extensions_unchanged"] = true
        code["package_endpoints_match"] = false
        second_run.manifest["hashes"]["environment_sha256"] = bytes2hex(
            sha256(DendriteTrader.Experiments._canon(Dict(key => code[key] for key in keys))),
        )
        @test_throws ArgumentError compare_experiments([reseal(second_run)])
        code["package_endpoints_match"] = true
        library = first(code["blas_backend"]["libraries"])
        digest = library["sha256"]
        library["sha256"] = nothing
        second_run.manifest["hashes"]["environment_sha256"] = bytes2hex(
            sha256(DendriteTrader.Experiments._canon(Dict(key => code[key] for key in keys))),
        )
        @test_throws ArgumentError compare_experiments([reseal(second_run)])
        library["sha256"] = digest
        code["dependencies"]["JSON"][1]["git_tree_sha1"] = "different-tree"
        second_run.manifest["hashes"]["environment_sha256"] = bytes2hex(
            sha256(DendriteTrader.Experiments._canon(Dict(key => code[key] for key in keys))),
        )
        second_run = reseal(second_run)
        @test_throws ArgumentError compare_experiments([first_run, second_run])
    end
end

@testset "config source changes are rejected" begin
    mktempdir() do dir
        config = load_experiment_config(_exp_config(dir))
        config.source["splits"]["evaluate_on"] = "validation_test"
        @test_throws ArgumentError run_experiment(config)
    end
end
@testset "instantaneous held-out feed is diagnostic" begin
    mktempdir() do dir
        path = _exp_config(dir)
        events = _exp_events()
        lines = [
            i >= 19 ?
            replace(
                _exp_event_json(e),
                "\"receive_ts_ns\":$(e.receive_ts_ns)" => "\"receive_ts_ns\":$(e.exchange_ts_ns)",
            ) : _exp_event_json(e) for (i, e) in enumerate(events)
        ]
        write(joinpath(dir, "session.jsonl"), join(lines, "\n") * "\n")
        result = run_experiment(load_experiment_config(path))
        @test result.metrics["diagnostics"]["diagnostic_zero_latency"] === true
    end
end

@testset "loaded dependency versions must match manifest" begin
    ex = DendriteTrader.Experiments
    @test ex._package_root() == pkgdir(DendriteTrader)
    @test ex._is_stdlib_module(Base.PkgId(Test), Test)
    @test !ex._is_stdlib_module(Base.PkgId(JSON), JSON)
    deps, _ = ex._dependency_provenance()
    @test ex._loaded_dependencies_match(deps)
    extension = Base.get_extension(JSON, :JSONSerializationExt)
    if extension !== nothing
        @test ex._verified_extension(
            Base.PkgId(extension),
            extension,
            collect(Base.loaded_modules),
            deps,
        )
    end
    altered = deepcopy(deps)
    altered["JSON"][1]["version"] = "0.0.0"
    @test !ex._loaded_dependencies_match(altered)
    altered_tree = deepcopy(deps)
    altered_tree["JSON"][1]["git_tree_sha1"] = repeat("0", 40)
    @test !ex._loaded_dependencies_match(altered_tree)
    missing = deepcopy(deps)
    delete!(missing, "JSON")
    @test !ex._loaded_dependencies_match(missing)
    missing_transitive = deepcopy(deps)
    delete!(missing_transitive, "Parsers")
    @test !ex._loaded_dependencies_match(missing_transitive)
    path_dep = deepcopy(deps)
    path_dep["JSON"][1]["path"] = "../JSON"
    @test !ex._loaded_dependencies_match(path_dep)
end

@testset "publication rejects changed split metadata" begin
    mktempdir() do dir
        result = run_experiment(load_experiment_config(_exp_config(dir)))
        result.manifest["splits"]["train"]["indices"][2] = last(result.split.test)
        out = joinpath(dir, "out")
        @test_throws ArgumentError write_artifacts(result, out)
        @test isempty(readdir(out))
    end
end

@testset "instantaneous embargo feed is diagnostic in all mode" begin
    mktempdir() do dir
        splits = replace(_EXP_SPLITS, "evaluate_on = \"test\"" => "evaluate_on = \"all\"")
        path = _exp_config(dir; splits, policy = "name = \"external\"\nhorizon_events = 2")
        lines = [
            i in (11, 12, 17, 18) ?
            replace(
                _exp_event_json(e),
                "\"receive_ts_ns\":$(e.receive_ts_ns)" => "\"receive_ts_ns\":$(e.exchange_ts_ns)",
            ) : _exp_event_json(e) for (i, e) in enumerate(_exp_events())
        ]
        write(joinpath(dir, "session.jsonl"), join(lines, "\n") * "\n")
        result = run_experiment(load_experiment_config(path); decide = _ -> nothing)
        @test result.metrics["diagnostics"]["diagnostic_zero_latency"] === true
    end
end

@testset "unevaluated observations have no outcome labels" begin
    mktempdir() do dir
        result = run_experiment(load_experiment_config(_exp_config(dir)))
        @test all(
            row -> isempty(row["outcome"]["horizons"]),
            filter(row -> !row["decision"]["evaluated"], result.trajectories),
        )
    end
end
@testset "publication rejects changed diagnostic labels" begin
    mktempdir() do dir
        result = run_experiment(load_experiment_config(_exp_config(dir)))
        result.manifest["diagnostics"]["diagnostic_zero_latency"] = true
        out = joinpath(dir, "out")
        @test_throws ArgumentError write_artifacts(result, out)
        @test isempty(readdir(out))
    end
end

@testset "publication and comparison reject changed run metadata" begin
    mktempdir() do dir
        result = run_experiment(load_experiment_config(_exp_config(dir)))
        result.manifest["dataset"]["sha256"] = "altered"
        out = joinpath(dir, "out")
        @test_throws ArgumentError write_artifacts(result, out)
        @test isempty(readdir(out))
        @test_throws ArgumentError compare_experiments([result])
    end
end

@testset "publication rejects modified run id" begin
    mktempdir() do dir
        result = run_experiment(load_experiment_config(_exp_config(dir)))
        result.manifest["run_id"] = "run-other"
        out = joinpath(dir, "out")
        @test_throws ArgumentError write_artifacts(result, out)
        @test isempty(readdir(out))
    end
end

@testset "fixed feed hides recorded future receipt" begin
    mktempdir() do dir
        path = _exp_config(dir; policy = "name = \"external\"\nhorizon_events = 2")
        write(
            path,
            replace(
                read(path, String),
                "[fees]" => "[feed]\nmodel = \"fixed_exchange_delay\"\ndelay_ns = 5\n[fees]",
            ),
        )
        seen = Tuple{Int64, Int64, Int64}[]
        signal =
            ctx -> begin
                push!(seen, (ctx.decision_ts_ns, ctx.event.receive_ts_ns, ctx.snapshot.receive_ts_ns))
                nothing
            end
        result = run_experiment(load_experiment_config(path); decide = _ -> nothing, signal)
        audit = only(filter(row -> row["info_sequence"] == 19, result.trajectories))
        @test audit["market"]["receive_ts_ns"] == 1905
        @test audit["market"]["recorded_receive_ts_ns"] == 1910
        @test !isempty(seen)
        @test all(t -> t[1] == t[2] == t[3], seen)
    end
end
@testset "publication rejects altered identity hashes" begin
    mktempdir() do dir
        for key in ("core", "dataset_sha256", "simulation_result")
            result = run_experiment(load_experiment_config(_exp_config(dir)))
            result.manifest["hashes"][key] = "altered"
            out = joinpath(dir, "out-" * key)
            @test_throws ArgumentError write_artifacts(result, out)
            @test isempty(readdir(out))
        end
    end
end

@testset "publication rejects changed checksum and payload" begin
    mktempdir() do dir
        result = run_experiment(load_experiment_config(_exp_config(dir)))
        result.snn[1]["decision_target"] = "buy"
        result.manifest["hashes"]["snn_trajectory_sha256"] =
            bytes2hex(sha256(DendriteTrader.Experiments._jsonl(result.snn)))
        out = joinpath(dir, "out")
        @test_throws ArgumentError write_artifacts(result, out)
        @test isempty(readdir(out))
    end
end

@testset "flat hold does not inherit a later close" begin
    mktempdir() do dir
        path = _exp_config(dir; policy = "name = \"external\"\nhorizon_events = 2")
        decide =
            ctx ->
                ctx.info_sequence == 20 ? OrderIntent(Buy, 1, 10000; time_in_force = :ioc) :
                ctx.info_sequence == 21 ? OrderIntent(Sell, 1, 1; time_in_force = :ioc) : nothing
        result = run_experiment(load_experiment_config(path); decide)
        @test length(result.simulation.fills) == 2
        row = only(filter(row -> row["sequence_id"] == 19, result.snn))
        @test row["decision_target"] == "hold"
        @test !haskey(row["outcome"], "close")
        audit = only(filter(row -> row["info_sequence"] == 19, result.trajectories))
        @test audit["outcome"]["horizons"]["close"]["end_reason"] == "session_end_fallback"
    end
end

@testset "publication rejects changed timing and code metadata" begin
    mktempdir() do dir
        for section in ("timing", "code")
            result = run_experiment(load_experiment_config(_exp_config(dir)))
            if section == "timing"
                result.manifest["timing"]["elapsed_ns"] = 1
            else
                result.manifest["code"]["git_dirty"] =
                    !(result.manifest["code"]["git_dirty"] === true)
            end
            out = joinpath(dir, section)
            @test_throws ArgumentError write_artifacts(result, out)
            @test isempty(readdir(out))
        end
    end
end

@testset "accepted cancel cannot label rejected submission" begin
    mktempdir() do dir
        splits = replace(_EXP_SPLITS, "evaluate_on = \"test\"" => "evaluate_on = \"all\"")
        path = _exp_config(dir; splits, policy = "name = \"external\"\nhorizon_events = 2")
        decide =
            ctx -> begin
                if ctx.info_sequence == 13
                    OrderIntent(Buy, 1, 10000; time_in_force = :ioc)
                elseif ctx.info_sequence == 14
                    OrderIntent(Buy, 1, 99)
                elseif ctx.info_sequence == 15
                    [CancelIntent(only(ctx.open_orders).order_id), OrderIntent(Buy, 101, 10000)]
                else
                    nothing
                end
            end
        result = run_experiment(load_experiment_config(path); decide)
        row = only(filter(row -> row["info_sequence"] == 15, result.trajectories))
        @test any(i -> i["action"] == "cancel" && i["accepted"], row["decision"]["intents"])
        @test any(i -> i["action"] == "submit" && !i["accepted"], row["decision"]["intents"])
        @test isempty(row["outcome"]["horizons"])
        decide_post =
            ctx -> begin
                if ctx.info_sequence == 13
                    OrderIntent(Buy, 1, 10000; time_in_force = :ioc)
                elseif ctx.info_sequence == 14
                    OrderIntent(Buy, 1, 99)
                elseif ctx.info_sequence == 15
                    [
                        CancelIntent(only(ctx.open_orders).order_id),
                        OrderIntent(Buy, 1, 10000; post_only = true),
                    ]
                else
                    nothing
                end
            end
        post = run_experiment(load_experiment_config(path); decide = decide_post)
        post_row = only(filter(row -> row["info_sequence"] == 15, post.trajectories))
        @test any(i -> i["action"] == "cancel" && i["accepted"], post_row["decision"]["intents"])
        @test any(
            i -> i["action"] == "submit" && i["venue_status"] == "rejected",
            post_row["decision"]["intents"],
        )
        @test isempty(post_row["outcome"]["horizons"])
    end
end

@testset "phase-blocked replacement cannot inherit later PnL" begin
    mktempdir() do dir
        splits =
            replace(_EXP_SPLITS, "evaluate_on = \"test\"" => "evaluate_on = \"validation_test\"")
        path = _exp_config(dir; splits, policy = "name = \"external\"\nhorizon_events = 2")
        write(path, replace(read(path, String), "order_entry_ns = 5" => "order_entry_ns = 20"))
        events = _exp_events()
        events[17] = _exp_tp(17, 1770, Sell, 102, 4)
        write(joinpath(dir, "session.jsonl"), join(_exp_event_json.(events), "\n") * "\n")
        decide =
            ctx -> if ctx.info_sequence == 13
                OrderIntent(Buy, 1, 99)
            elseif ctx.info_sequence == 16
                [CancelIntent(only(ctx.open_orders).order_id), OrderIntent(Buy, 101, 102)]
            elseif ctx.info_sequence == 19
                OrderIntent(Buy, 1, 102; time_in_force = :ioc)
            else
                nothing
            end
        result = run_experiment(load_experiment_config(path); decide)
        row = only(filter(row -> row["info_sequence"] == 16, result.trajectories))
        @test only(row["decision"]["intents"])["accepted"] === true
        @test only(row["decision"]["phase_blocked_intents"])["submission_reason"] ==
              "order_size_limit"
        @test isempty(row["outcome"]["horizons"])
        @test length(result.simulation.fills) == 1
    end
end

@testset "unfilled submissions have no trade outcomes" begin
    mktempdir() do dir
        path = _exp_config(dir; policy = "name = \"external\"\nhorizon_events = 2")
        decide =
            ctx ->
                ctx.info_sequence == 19 ? OrderIntent(Buy, 1, 10000; time_in_force = :ioc) :
                ctx.info_sequence == 20 ? OrderIntent(Buy, 1, 1) : nothing
        result = run_experiment(load_experiment_config(path); decide)
        row = only(filter(row -> row["info_sequence"] == 20, result.trajectories))
        @test row["decision"]["action"] == "submit"
        @test row["outcome"]["status"] == "no_fill"
        @test isempty(row["outcome"]["horizons"])
    end
end
