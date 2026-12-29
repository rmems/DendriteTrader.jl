# SPDX-License-Identifier: MIT OR Apache-2.0

using Test
using DendriteTrader

@testset "Legacy backtest decision summary (RM-2291)" begin
    config = BacktestConfig(
        payoff_ratio = 1.0,
        max_position_size = 40.0,
        max_position_fraction = 0.4,
        slippage_pct = 1.0,
        commission_pct = 1.0,
    )
    signal(ticker, side, price, confidence, ts) =
        TradeSignal(ticker, side, price, 1.0, confidence, ts)
    signals = [
        signal("GATE", Buy, 100.0, 0.5f0, 1),
        signal("INVALID", Buy, 0.0, 0.875f0, 2),
        signal("ABSOLUTE", Buy, 50.0, 0.875f0, 3),
        signal("RELATIVE", Buy, 200.0, 0.9375f0, 4),
        signal("TRADE", Buy, 100.0, 0.875f0, 5),
        signal("TRADE", Buy, 110.0, 0.875f0, 6),
        signal("TRADE", Sell, 120.0, 0.875f0, 7),
    ]

    mktempdir() do dir
        path = joinpath(dir, "events.jsonl")
        result = run_backtest(config, signals; log_file = path)
        summary = result.decision_summary
        @test summary.rejection_counts == (
            gate_reject = 1,
            neutral_reject = 0,
            sizing_reject = 1,
            absolute_cap_reject = 1,
            relative_cap_reject = 1,
            zero_reject = 0,
            portfolio_reject = 0,
            other_reject = 0,
        )
        @test summary.rejected == sum(summary.rejection_counts) == 4
        @test summary.executed == 2
        @test summary.skipped_same_side == 1
        @test summary.executed + summary.rejected + summary.skipped_same_side == length(signals)

        logged = load_history(path)
        fields(event) =
            (event.event_type, event.ticker, event.reason, event.executed, event.position_units)
        @test fields.(logged) == fields.(result.events)
        @test length(logged) == summary.executed + summary.rejected
        @test [event.event_type for event in logged] == [
            "gate_reject",
            "sizing_reject",
            "max_position_reject",
            "max_position_reject",
            "executed",
            "executed",
        ]
        @test startswith(logged[3].reason, "exceeds_max_position:")
        @test startswith(logged[4].reason, "exceeds_max_position_fraction:")
        @test all(event -> !event.executed && iszero(event.position_units), logged[1:4])
        @test all(event -> event.executed && event.position_units == 37.5, logged[5:6])

        # The close reduces exposure even though 37.5 units at 120 exceed the relative cap.
        trade = only(result.trade_log)
        units = 37.5
        entry = 101.0
        exit = 118.8
        entry_fee = units * entry * 0.01
        exit_fee = units * exit * 0.01
        pnl = (exit - entry) * units - entry_fee - exit_fee
        @test (trade.ticker, trade.side, trade.entry_time, trade.units, trade.is_closed) ==
              ("TRADE", string(Sell), 7, units, true)
        @test trade.price ≈ exit
        @test trade.pnl ≈ pnl
        @test result.total_trades == 1
        @test result.equity_curve ≈ [
            fill(10_000.0, 5)...,
            10_000 - entry_fee + (100 - entry) * units,
            10_000 - entry_fee + (110 - entry) * units,
            10_000 + pnl,
        ]
        @test result.final_balance ≈ 10_000 + pnl

        caller_events = copy(result.events)
        legacy_fields = ntuple(i -> i == 6 ? caller_events : getfield(result, i), 13)
        short_form = BacktestResult(legacy_fields[1:10]...)
        full_form = BacktestResult(legacy_fields...)
        empty!(caller_events)
        for legacy in (short_form, full_form)
            @test fields.(legacy.events) == fields.(logged)
            @test legacy.decision_summary.rejection_counts == summary.rejection_counts
            @test legacy.decision_summary.executed == 2
            @test legacy.decision_summary.rejected == 4
            @test legacy.decision_summary.skipped_same_side === nothing
        end
        historical_event =
            DendriteTrader.SignalEvent("executed", "TRADE", 0.875f0, string(Buy), "", 0.375, 0, 0.0)
        historical =
            BacktestResult(legacy_fields[1:5]..., [historical_event], legacy_fields[7:end]...)
        @test historical.decision_summary.executed == 1
        @test historical.decision_summary.rejected == 0

        function rendered(result)
            mktemp() do _, io
                redirect_stdout(() -> print_summary(result), io)
                seekstart(io)
                return read(io, String)
            end
        end
        rerun = run_backtest(config, signals)
        @test rerun.decision_summary == summary
        report = rendered(result)
        @test rendered(rerun) == report
        @test occursin("absolute_cap_reject: 1", report)
        @test occursin("relative_cap_reject: 1", report)
        @test occursin("Skipped Same-Side:  1", report)
    end

    empty_result = run_backtest(config, TradeSignal[])
    @test empty_result.decision_summary.executed == 0
    @test empty_result.decision_summary.rejected == 0
    @test empty_result.decision_summary.skipped_same_side == 0
    @test all(iszero, values(empty_result.decision_summary.rejection_counts))
    @test isempty(empty_result.events)
    @test isempty(empty_result.trade_log)
    @test empty_result.equity_curve == [config.initial_balance]
end
