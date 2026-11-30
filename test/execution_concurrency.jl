# SPDX-License-Identifier: MIT OR Apache-2.0

using Test
using DendriteTrader

# Instrument only a test-owned copy: the real package's clock and methods stay intact.
# Sampling publishes an atomic acknowledgement before execute_signal! takes state_lock.
module ExecutionTimingFixture
include(joinpath(@__DIR__, "..", "src", "DendriteTrader.jl"))
const sampled = Threads.Atomic{Bool}(false)
function DendriteTrader.latency_ns(signal::DendriteTrader.TradeSignal)::Int64
    latency = DendriteTrader.latency_ns(signal, 1_750)
    sampled[] = true
    return latency
end
end

# Use distinct worker threads and hold the lock until the contender has reached
# the call. This also fails if the operation stops taking the required lock.
function check_lock_contention(held_lock, contender, owner = () -> nothing)
    Threads.nthreads() >= 2 || error("Run execution tests with julia --threads=2 (or more)")
    locked = Threads.Atomic{Bool}(false)
    attempting = Threads.Atomic{Bool}(false)
    completed = Threads.Atomic{Bool}(false)
    thread_ids = zeros(Int, 2)
    result = Ref{Any}(nothing)
    Threads.@threads :static for worker in 1:Threads.nthreads()
        if worker == 1
            thread_ids[1] = Threads.threadid()
            lock(held_lock) do
                locked[] = true
                @test timedwait(() -> attempting[], 10.0) == :ok
                @test timedwait(() -> completed[], 0.1) == :timed_out
                owner()
            end
        elseif worker == 2
            thread_ids[2] = Threads.threadid()
            timedwait(() -> locked[], 10.0) == :ok || error("Lock owner did not start")
            acquired = trylock(held_lock)
            acquired && unlock(held_lock)
            @test !acquired
            attempting[] = true
            try
                result[] = contender()
            finally
                completed[] = true
            end
        end
    end
    @test thread_ids[1] != thread_ids[2]
    @test completed[]
    return result[]
end

@testset "ExecutionEngine — portfolio exposure cap" begin
    sig(ticker, price, side) = TradeSignal(
        Dict(
            "ticker" => ticker,
            "side" => side,
            "price" => price,
            "quantity" => 1.0,
            "confidence" => 0.90,
            "timestamp_ns" => 0,
        ),
    )

    # Kelly-sized units above max_position_size are now rejected rather than capped,
    # so these cases pin the fill quantity with `position_units_override = 10.0`
    # (notional = 10 × price) to keep the exposure arithmetic exact.
    sig10(engine, ticker, price, side) =
        execute_signal!(engine, sig(ticker, price, side), 10_000.0; position_units_override = 10.0)
    engine = ExecutionEngine(max_position_size = 10.0, max_portfolio_exposure = 1_500.0)
    dec_a = sig10(engine, "MARKET-A", 100.0, "BUY")
    @test dec_a.executed
    @test portfolio_risk(engine) ≈ 1_000.0

    # Second asset: 10 × 50 = 500 → total 1_500, exactly at the cap: accepted.
    dec_b = sig10(engine, "MARKET-B", 50.0, "BUY")
    @test dec_b.executed
    @test portfolio_risk(engine) ≈ 1_500.0

    # A third asset would exceed the cap: rejected, positions unchanged.
    dec_c = sig10(engine, "MARKET-C", 100.0, "BUY")
    @test !dec_c.executed
    @test occursin("portfolio exposure", dec_c.reason)
    @test haskey(engine.positions, "MARKET-C") == false
    @test portfolio_risk(engine) ≈ 1_500.0
    @test engine.events[end].event_type == "portfolio_reject"

    # Reducing an existing position never violates the cap.
    dec_sell = sig10(engine, "MARKET-A", 100.0, "SELL")
    @test dec_sell.executed
    @test portfolio_risk(engine) ≈ 500.0

    # A price rise on a held position is valued at its recorded price when
    # projecting: 10 units @ 100 held, cap 3_500, buying 10 @ 200 projects
    # 1_000 - 1_000 + 4_000 = 4_000 → rejected (the old position stays
    # marked at 100 during projection, not revalued at 200).
    rising = ExecutionEngine(max_position_size = 10.0, max_portfolio_exposure = 3_500.0)
    @test sig10(rising, "MARKET-A", 100.0, "BUY").executed
    dec_rise = sig10(rising, "MARKET-A", 200.0, "BUY")
    @test !dec_rise.executed
    @test occursin("portfolio exposure", dec_rise.reason)

    # A falling price cannot free phantom headroom either: 10 units @ 100
    # held, buying 10 @ 50 projects 1_000 - 1_000 + 1_000 = 1_000, which is
    # accepted, and the book then marks everything at 50.
    falling = ExecutionEngine(max_position_size = 10.0, max_portfolio_exposure = 1_200.0)
    @test sig10(falling, "MARKET-A", 100.0, "BUY").executed
    dec_fall = sig10(falling, "MARKET-A", 50.0, "BUY")
    @test dec_fall.executed
    @test portfolio_risk(falling) ≈ 1_000.0

    # #111: a reduction at a risen price must not be rejected. Cap 1_500;
    # buy 10 @ 100 (exposure 1_000); a sell of 3 @ 300 projects
    # 1_000 - 1_000 + 7×300 = 2_100 > 1_500, but |position| falls 10 → 7 and
    # the side does not flip, so the order is exempt and the book can sit
    # above the cap — rejecting it would trap the position.
    risen = ExecutionEngine(max_position_size = 10.0, max_portfolio_exposure = 1_500.0)
    @test sig10(risen, "MARKET-A", 100.0, "BUY").executed
    dec_reduce = execute_signal!(
        risen,
        sig("MARKET-A", 300.0, "SELL"),
        10_000.0;
        position_units_override = 3.0,
    )
    @test dec_reduce.executed
    @test risen.positions["MARKET-A"] ≈ 7.0
    @test portfolio_risk(risen) ≈ 2_100.0

    # A sell past flat flips the side and is still checked: 10 long @ 100,
    # sell 20 @ 300 leaves |-10| × 300 = 3_000 > 1_500 → portfolio_reject.
    # max_position_size stays Inf so the 20-unit override reaches the cap.
    flip = ExecutionEngine(max_portfolio_exposure = 1_500.0)
    @test sig10(flip, "MARKET-A", 100.0, "BUY").executed
    dec_flip = execute_signal!(
        flip,
        sig("MARKET-A", 300.0, "SELL"),
        10_000.0;
        position_units_override = 20.0,
    )
    @test !dec_flip.executed
    @test occursin("portfolio exposure", dec_flip.reason)
    @test flip.events[end].event_type == "portfolio_reject"
    @test flip.positions["MARKET-A"] ≈ 10.0

    # A flip that stays under the cap still executes: sell 12 @ 300 leaves
    # |-2| × 300 = 600 ≤ 1_500 → executed, position -2 marked at 300.
    dec_flip_ok = execute_signal!(
        flip,
        sig("MARKET-A", 300.0, "SELL"),
        10_000.0;
        position_units_override = 12.0,
    )
    @test dec_flip_ok.executed
    @test flip.positions["MARKET-A"] ≈ -2.0
    @test portfolio_risk(flip) ≈ 600.0

    # Constructor rejects NaN and non-positive caps but allows Inf.
    @test_throws ArgumentError ExecutionEngine(max_portfolio_exposure = NaN)
    @test_throws ArgumentError ExecutionEngine(max_portfolio_exposure = -1.0)
    @test ExecutionEngine(max_portfolio_exposure = Inf).max_portfolio_exposure == Inf

    # Unlimited by default.
    default_engine = ExecutionEngine()
    for i in 1:5
        @test sig10(default_engine, "MARKET-$i", 100.0, "BUY").executed
    end
    @test portfolio_risk(default_engine) ≈ 5_000.0

    # Config-file support.
    mktempdir() do dir
        path = joinpath(dir, "engine.toml")
        write(path, "max_portfolio_exposure = 2500\n")
        cfg = load_config(path)
        @test cfg.max_portfolio_exposure == 2_500.0

        bad = joinpath(dir, "bad.toml")
        write(bad, "max_portfolio_exposure = 0\n")
        @test_throws ArgumentError load_config(bad)
    end
end

@testset "ExecutionEngine — concurrent execute_signal!" begin
    sig(ticker, price, side) = TradeSignal(
        Dict(
            "ticker" => ticker,
            "side" => side,
            "price" => price,
            "quantity" => 1.0,
            "confidence" => 0.90,
            "timestamp_ns" => 0,
        ),
    )
    submit_fill!(engine, ticker, price, side, units) =
        execute_signal!(engine, sig(ticker, price, side), 10_000.0; position_units_override = units)

    # Two tickers, each 10 x 100 = 1_000 notional, cap 1_500: at most one
    # can execute. The check and the position update are one critical
    # section, so both cannot sneak in through a stale exposure read.
    engine = ExecutionEngine(max_portfolio_exposure = 1_500.0)
    decisions = Vector{Union{ExecutionDecision, Nothing}}(nothing, 2)
    check_lock_contention(
        engine.state_lock,
        () -> decisions[2] = submit_fill!(engine, "MARKET-B", 100.0, "BUY", 10.0),
        () -> decisions[1] = submit_fill!(engine, "MARKET-A", 100.0, "BUY", 10.0),
    )
    @test all(d -> d isa ExecutionDecision, decisions)
    @test count(d -> d.executed, decisions) == 1
    @test count(d -> !d.executed && occursin("portfolio exposure", d.reason), decisions) == 1
    @test portfolio_risk(engine) <= 1_500.0 + 1e-9
    @test engine.total_signals == 2
    @test engine.executed_signals + engine.rejected_signals == engine.total_signals
    @test length(events(engine)) == engine.total_signals

    # The owner releases state_lock only after the instrumented clock samples.
    # The gated case deliberately prevents sampling until the owner is waiting;
    # scheduling delays before execute_signal! cannot cause a false timing failure.
    timing = ExecutionTimingFixture.DendriteTrader
    for delayed in (false, true)
        timed = timing.ExecutionEngine()
        signal = timing.TradeSignal("TIMING", timing.Buy, 100.0, 1.0, 0.9f0, 1_000)
        allow_sampling = Channel{Nothing}(1)
        ExecutionTimingFixture.sampled[] = false
        decision = check_lock_contention(
            timed.state_lock,
            () -> begin
                delayed && take!(allow_sampling)
                timing.execute_signal!(timed, signal; position_units_override = 1.0)
            end,
            () -> begin
                if delayed
                    @test !ExecutionTimingFixture.sampled[]
                    put!(allow_sampling, nothing)
                end
                # A timeout fails the test but still releases the lock, so a
                # regression that samples inside state_lock does not deadlock.
                @test timedwait(() -> ExecutionTimingFixture.sampled[], 10.0) == :ok
            end,
        )
        @test decision.latency_ns == 750
        @test only(timing.events(timed)).latency_ns == decision.latency_ns
        ExecutionTimingFixture.sampled[] = false
        replay = timing.execute_signal!(
            timed,
            signal;
            observed_ns = 1_900,
            position_units_override = 1.0,
        )
        @test replay.latency_ns == 900
        @test timing.events(timed)[end].latency_ns == 900
        @test !ExecutionTimingFixture.sampled[]
    end

    # Concurrent executors and readers (exposure, fill rate, event snapshot)
    # plus a log flush must not corrupt counters, positions, or the log.
    mktempdir() do dir
        path = joinpath(dir, "events.jsonl")
        busy = ExecutionEngine(max_portfolio_exposure = 5_000.0, log_file = path)
        n = 12
        execs = Vector{Union{ExecutionDecision, Nothing}}(nothing, n)
        @sync begin
            for i in 1:n
                ticker = "MARKET-$(mod1(i, 4))"
                Threads.@spawn execs[i] = submit_fill!(busy, ticker, 100.0, "BUY", 5.0)
            end
            for _ in 1:n
                Threads.@spawn begin
                    portfolio_risk(busy)
                    fill_rate(busy)
                    events(busy)
                end
            end
            Threads.@spawn DendriteTrader.flush_log!(busy)
        end
        @test all(d -> d isa ExecutionDecision, execs)
        @test busy.total_signals == n
        @test busy.executed_signals + busy.rejected_signals == n
        @test length(events(busy)) == n
        @test portfolio_risk(busy) <= 5_000.0 + 1e-9
        @test 0.0 <= fill_rate(busy) <= 1.0
        DendriteTrader.close_log!(busy)
        history = load_history(path)
        @test length(history) == n
        @test DendriteTrader._event_to_dict.(history) ==
              DendriteTrader._event_to_dict.(events(busy))
    end

    # Even an absent/closed handle must be read under log_lock. In particular,
    # the old unlocked early return makes this contention assertion fail.
    unlogged = ExecutionEngine()
    decision = check_lock_contention(
        unlogged.log_lock,
        () -> submit_fill!(unlogged, "MARKET-A", 100.0, "BUY", 1.0),
    )
    @test decision.executed

    mktempdir() do dir
        path = joinpath(dir, "close.jsonl")
        closing = ExecutionEngine(log_file = path)
        try
            @test submit_fill!(closing, "BEFORE-CLOSE", 100.0, "BUY", 1.0).executed
            decision = check_lock_contention(
                closing.log_lock,
                () -> submit_fill!(closing, "DURING-CLOSE", 100.0, "BUY", 1.0),
                () -> close_log!(closing),
            )
            @test decision.executed
            @test length(events(closing)) == 2
            # Closing disables persistence; already written records survive.
            @test length(load_history(path)) == 1
            @test DendriteTrader._event_to_dict(load_history(path)[1]) ==
                  DendriteTrader._event_to_dict(events(closing)[1])
        finally
            close_log!(closing)
        end
    end
end
