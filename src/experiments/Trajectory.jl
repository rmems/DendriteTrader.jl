# SPDX-License-Identifier: MIT OR Apache-2.0

# Trajectory export for neuromorphic supervisor training (DendriteTrader #76 /
# Linear RM-2118, Task 6 of docs/superpowers/plans/2026-09-20-snn-hft-experiments.md).
# Every row preserves `market state -> neural signal -> gate/sizing decision ->
# paper action -> later outcome`, phase-tagged by the experiment split.

const TRAJECTORY_RECORD_TYPE = "paper_trajectory_step"
const SNN_RECORD_TYPE = "snn_trajectory_step"
const PREDICTION_RECORD_TYPE = "experiment_prediction"

function _features_dict(row::FeatureRow)
    return Dict{String, Any}(
        "spread_ticks" => row.spread_ticks,
        "mid_ticks" => row.mid_ticks,
        "microprice_ticks" => row.microprice_ticks,
        "imbalance" => row.imbalance,
        "signed_order_flow" => row.signed_order_flow,
    )
end

_feature_vector(row::FeatureRow) = Float64[
    row.spread_ticks,
    row.mid_ticks,
    row.microprice_ticks,
    row.imbalance,
    row.signed_order_flow,
]

function _forecast_dict(forecast::Forecast, producer::String)
    p_down, p_flat, p_up = forecast.probabilities
    argmax_index = argmax(collect(forecast.probabilities))
    argmax_side = ("down", "flat", "up")[argmax_index]
    return Dict{String, Any}(
        "producer" => producer,
        "horizon_events" => forecast.horizon.events,
        "exchange_ts_ns" => forecast.exchange_ts_ns,
        "sequence" => forecast.sequence,
        "probabilities" => Dict{String, Any}("down" => p_down, "flat" => p_flat, "up" => p_up),
        "argmax" => argmax_side,
        "confidence" => forecast.probabilities[argmax_index],
    )
end

function _market_dict(call::TrajectoryCall)
    snap = call.snapshot
    bid = isempty(snap.bids) ? nothing : first(first(snap.bids))
    ask = isempty(snap.asks) ? nothing : first(first(snap.asks))
    return Dict{String, Any}(
        "venue" => String(snap.venue),
        "instrument" => snap.instrument,
        "exchange_ts_ns" => call.event.exchange_ts_ns,
        "receive_ts_ns" => call.event.receive_ts_ns,
        "sequence" => call.event.sequence,
        "event" =>
            call.event isa BookDelta ?
            Dict(
                "kind" => "book_delta",
                "side" => lowercase(string(call.event.side)),
                "price_ticks" => call.event.price_ticks,
                "size_delta" => call.event.size_delta,
            ) :
            Dict(
                "kind" => "trade_print",
                "aggressor_side" => lowercase(string(call.event.aggressor_side)),
                "price_ticks" => call.event.price_ticks,
                "size" => call.event.size,
            ),
        "best_bid_ticks" => bid,
        "best_ask_ticks" => ask,
        "bids" => [[price, size] for (price, size) in snap.bids],
        "asks" => [[price, size] for (price, size) in snap.asks],
        "spread_ticks" => bid === nothing || ask === nothing ? nothing : ask - bid,
        "mid_ticks" =>
            bid === nothing || ask === nothing ? nothing : Float64(Int128(bid) + Int128(ask)) / 2,
        "features" => call.features === nothing ? nothing : _features_dict(call.features),
    )
end

function _normalize_intents(output)
    output === nothing && return Union{OrderIntent, CancelIntent}[]
    output isa Union{OrderIntent, CancelIntent} && return Union{OrderIntent, CancelIntent}[output]
    output isa AbstractVector || throw(
        ArgumentError(
            "decision function must return nothing, an intent, or a vector of intents, " *
            "got $(typeof(output))",
        ),
    )
    intents = Union{OrderIntent, CancelIntent}[]
    for intent in output
        intent isa Union{OrderIntent, CancelIntent} ||
            throw(ArgumentError("decision vector elements must be intents, got $(typeof(intent))"))
        push!(intents, intent)
    end
    return intents
end

function _blocked_intents(call::TrajectoryCall)
    return [
        intent isa OrderIntent ?
        Dict(
            "action" => "submit",
            "side" => lowercase(string(intent.side)),
            "qty_lots" => intent.qty_lots,
            "limit_price_ticks" => intent.limit_price_ticks,
            "time_in_force" => String(intent.time_in_force),
            "post_only" => intent.post_only,
            "tag" => intent.tag,
            "reason" => "phase_deadline",
        ) : Dict("action" => "cancel", "order_id" => intent.order_id, "reason" => "phase_deadline")
        for intent in call.phase_blocked
    ]
end

function _intent_dicts(call::TrajectoryCall, records, orders)
    submits = [r for r in records if r.action == :submit]
    cancels = [r for r in records if r.action == :cancel]
    orders_by_id = Dict(order.order_id => order for order in orders)
    submit_index = 0
    cancel_index = 0
    dicts = Dict{String, Any}[]
    for intent in call.intents
        if intent isa OrderIntent
            submit_index += 1
            record = submit_index <= length(submits) ? submits[submit_index] : nothing
            order = record === nothing ? nothing : get(orders_by_id, record.order_id, nothing)
            push!(
                dicts,
                Dict{String, Any}(
                    "venue_status" => order === nothing ? nothing : String(order.status),
                    "venue_terminal_reason" => order === nothing ? nothing : order.terminal_reason,
                    "action" => "submit",
                    "order_id" => record === nothing ? nothing : record.order_id,
                    "side" => lowercase(string(intent.side)),
                    "qty_lots" => intent.qty_lots,
                    "limit_price_ticks" => intent.limit_price_ticks,
                    "time_in_force" => String(intent.time_in_force),
                    "post_only" => intent.post_only,
                    "tag" => intent.tag,
                    "accepted" => record === nothing ? false : record.accepted,
                    "reason" => record === nothing ? "no_decision_record" : record.reason,
                    "effective_ts_ns" => record === nothing ? nothing : record.effective_ts_ns,
                ),
            )
        else
            cancel_index += 1
            record = cancel_index <= length(cancels) ? cancels[cancel_index] : nothing
            push!(
                dicts,
                Dict{String, Any}(
                    "action" => "cancel",
                    "order_id" => record === nothing ? nothing : record.order_id,
                    "accepted" => record === nothing ? false : record.accepted,
                    "reason" => record === nothing ? "no_decision_record" : record.reason,
                    "effective_ts_ns" => record === nothing ? nothing : record.effective_ts_ns,
                ),
            )
        end
    end
    return dicts
end

function _decision_action(call::TrajectoryCall)
    isempty(call.intents) && return "none"
    all(i -> i isa OrderIntent, call.intents) && return "submit"
    all(i -> i isa CancelIntent, call.intents) && return "cancel"
    return "mixed"
end

# Orders the venue refused after acceptance: post-only rejections and sweeps that
# could take nothing within the limit. They never traded, so they count as
# rejections for outcome purposes (no PnL is attributable).
_venue_rejected(order::PaperOrder) =
    order.status == :rejected || (
        order.status == :cancelled &&
        order.filled_lots == 0 &&
        order.terminal_reason == "cross_unfillable_after_slippage"
    )

function _decision_status(call::TrajectoryCall, records, fills, orders)
    intents = _decision_action(call)
    intents == "none" && return "none"
    intents == "cancel" && return any(r -> r.accepted, records) ? "cancel_request" : "rejected"
    isempty(fills) || return "executed"
    any(r -> r.accepted, records) || return "rejected"
    accepted_cancel = any(r -> r.action == :cancel && r.accepted, records)
    if !accepted_cancel && !isempty(orders) && all(_venue_rejected, orders)
        return "rejected_at_activation"
    end
    return "no_fill"
end

# ── Outcome labeling ─────────────────────────────────────────────────────────

# Shared per-run scan products for outcome labeling: suffix min/max of equity and
# suffix max drawdown measured from a peak **inside** the window (built once, so a
# `session_end` horizon costs O(1) per call instead of re-copying the remaining
# ledger), each fill mapped to the ledger step that applied it (so outcome windows
# bound by step, not by timestamp — two steps can share a timestamp and an
# activation fill must not leak into an earlier venue step at the same ns), and
# orders grouped by decision. Drawdown is window-internal: the ledger's own
# drawdown is measured from the run-global peak, which would count losses that
# happened before the decision into its horizon.
struct _OutcomeView
    ledger::Vector{LedgerPoint}
    suffix_min_equity::Vector{Int64}
    suffix_max_equity::Vector{Int64}
    suffix_window_drawdown::Vector{Int64}
    suffix_equity_count::Vector{Int64}
    close_after::Vector{Union{Nothing, Int}}
    venue_indices::Vector{Int}
    equity_tree::Vector{NTuple{4, Int64}}
    tree_size::Int
    fills_by_decision::Dict{Int64, Vector{Tuple{Fill, Int64}}}
    orders_by_decision::Dict{Int64, Vector{PaperOrder}}
    realized_by_fill::Dict{String, Int64}
    inventory_by_fill::Dict{String, Int64}
    fills_by_step::Dict{Int64, Vector{Fill}}
    fill_positions::Dict{String, Int}
    sign_positions::Dict{Tuple{Int64, Int64}, Vector{Int}}
    fill_prefix_windows::Dict{Int64, Vector{NTuple{4, Int64}}}
    marks_twice::Vector{Union{Nothing, Int128}}
    audit_by_fill::Dict{String, Any}
    scale::ParityScale
end

function _combine_windows(left, right)
    left[4] == 0 && return right
    right[4] == 0 && return left
    drawdown = _checked_i64(
        max(Int128(left[3]), Int128(right[3]), Int128(left[2]) - right[1]),
        "window drawdown",
    )
    return (min(left[1], right[1]), max(left[2], right[2]), drawdown, left[4] + right[4])
end

function _outcome_view(
    ledger,
    fills,
    orders,
    realized_by_fill,
    inventory_by_fill = Dict{String, Int64}(),
    audit_by_fill = Dict{String, Any}(),
    scale = ParityScale(),
    marks_twice = Union{Nothing, Int128}[
        p.mark_price_ticks === nothing ? nothing : 2 * Int128(p.mark_price_ticks) for p in ledger
    ],
)
    venue_indices = Int[]
    venue_step = Dict{Int64, Int64}()
    activation_step = Dict{Int64, Int64}()
    for (index, point) in enumerate(ledger)
        if point.kind == :venue_event
            venue_step[point.ref] = index
            push!(venue_indices, index)
        end
        point.kind == :activation && (activation_step[point.ref] = index)
    end
    fills_by_decision = Dict{Int64, Vector{Tuple{Fill, Int64}}}()
    fills_by_step = Dict{Int64, Vector{Fill}}()
    for fill in fills
        step = if fill.trigger == :activation_sweep
            get(activation_step, fill.order_id, nothing)
        else
            get(venue_step, fill.trigger_sequence, nothing)
        end
        step === nothing && throw(
            ErrorException(
                "fill $(fill.fill_id) has no matching ledger step ($(fill.trigger) $(fill.trigger_sequence))",
            ),
        )
        push!(get!(fills_by_decision, fill.decision_id, Tuple{Fill, Int64}[]), (fill, step))
        push!(get!(fills_by_step, step, Fill[]), fill)
    end
    fill_positions = Dict{String, Int}()
    sign_positions = Dict{Tuple{Int64, Int64}, Vector{Int}}()
    for (step, step_fills) in fills_by_step, (index, fill) in enumerate(step_fills)
        fill_positions[fill.fill_id] = index
        if haskey(inventory_by_fill, fill.fill_id)
            key = (step, Int64(sign(inventory_by_fill[fill.fill_id])))
            push!(get!(sign_positions, key, Int[]), index)
        end
    end
    fill_prefix_windows = Dict{Int64, Vector{NTuple{4, Int64}}}()
    for (step, step_fills) in fills_by_step
        length(step_fills) > 1 || continue
        prefix = NTuple{4, Int64}[]
        window = (typemax(Int64), typemin(Int64), Int64(0), Int64(0))
        mid = marks_twice[step]
        for fill in step_fills
            state = get(audit_by_fill, fill.fill_id, nothing)
            equity = if state === nothing
                nothing
            elseif iszero(state.inventory_after)
                state.cash_after
            elseif mid === nothing
                nothing
            else
                mark = Int64(state.inventory_after >= 0 ? fld(mid, 2) : cld(mid, 2))
                _checked_i64(
                    Int128(state.cash_after) +
                    Int128(Simulation._signed_mark_value(scale, mark, state.inventory_after)),
                    "fill equity",
                )
            end
            equity === nothing ||
                (window = _combine_windows(window, (equity, equity, Int64(0), Int64(1))))
            push!(prefix, window)
        end
        fill_prefix_windows[step] = prefix
    end
    orders_by_decision = Dict{Int64, Vector{PaperOrder}}()
    for order in orders
        push!(get!(orders_by_decision, order.decision_id, PaperOrder[]), order)
    end
    n = length(ledger)
    suffix_min = Vector{Int64}(undef, n)
    suffix_max = Vector{Int64}(undef, n)
    suffix_dd = Vector{Int64}(undef, n)
    suffix_count = Vector{Int64}(undef, n)
    close_after = Vector{Union{Nothing, Int}}(undef, n)
    next_change = nothing
    next_open_close = nothing
    min_equity, max_equity = typemax(Int64), typemin(Int64)
    window_dd, count, min_after = Int64(0), Int64(0), typemax(Int64)
    for index in n:-1:1
        if index < n && sign(ledger[index].inventory_lots) != sign(ledger[index + 1].inventory_lots)
            next_change = index + 1
        end
        if ledger[index].inventory_lots == 0
            close_after[index] = next_open_close
        else
            close_after[index] = next_change
            next_open_close = next_change
        end
        equity = ledger[index].equity_subunits
        # Pairs introduced at this index give drawdown e_index - min_{j>index} e_j;
        # combined with the suffix below it this is the max drawdown inside [index, n].
        if equity !== nothing && min_after != typemax(Int64)
            window_dd = _checked_i64(
                max(Int128(window_dd), Int128(equity) - Int128(min_after)),
                "window drawdown",
            )
        end
        suffix_dd[index] = window_dd
        if equity !== nothing
            min_after = min(min_after, equity)
            min_equity = min(min_equity, equity)
            max_equity = max(max_equity, equity)
            count += 1
        end
        suffix_min[index] = min_equity
        suffix_max[index] = max_equity
        suffix_count[index] = count
    end
    tree_size = nextpow(2, max(1, n))
    empty_node = (typemax(Int64), typemin(Int64), Int64(0), Int64(0))
    tree = fill(empty_node, 2 * tree_size)
    for i in 1:n
        value = ledger[i].equity_subunits
        prefix = get(fill_prefix_windows, Int64(i), NTuple{4, Int64}[])
        node = isempty(prefix) ? empty_node : last(prefix)
        value === nothing || (node = _combine_windows(node, (value, value, Int64(0), Int64(1))))
        tree[tree_size + i - 1] = node
    end
    for i in (tree_size - 1):-1:1
        tree[i] = _combine_windows(tree[2 * i], tree[2 * i + 1])
    end
    return _OutcomeView(
        ledger,
        suffix_min,
        suffix_max,
        suffix_dd,
        suffix_count,
        close_after,
        venue_indices,
        tree,
        tree_size,
        fills_by_decision,
        orders_by_decision,
        realized_by_fill,
        inventory_by_fill,
        fills_by_step,
        fill_positions,
        sign_positions,
        fill_prefix_windows,
        marks_twice,
        audit_by_fill,
        scale,
    )
end

function _next_different_sign(view::_OutcomeView, step, after, anchor)
    next_index = nothing
    for side in (-1, 0, 1)
        side == sign(anchor) && continue
        positions = get(view.sign_positions, (Int64(step), Int64(side)), Int[])
        index = searchsortedfirst(positions, after + 1)
        if index <= length(positions)
            candidate = positions[index]
            next_index = next_index === nothing ? candidate : min(next_index, candidate)
        end
    end
    return next_index
end

_decision_fills(view::_OutcomeView, decision_id) =
    get(view.fills_by_decision, decision_id, Tuple{Fill, Int64}[])

_decision_orders(view::_OutcomeView, decision_id) =
    get(view.orders_by_decision, decision_id, PaperOrder[])

# Ledger step at which the horizon resolves; `nothing`
# when the run ends first (recorded as a session-end fallback, never extrapolated).
function _horizon_end_step(view::_OutcomeView, spec::OutcomeHorizonSpec, decision_step::Int)
    ledger = view.ledger
    if spec.kind == :events
        seen = searchsortedlast(view.venue_indices, decision_step)
        spec.n <= length(view.venue_indices) - seen || return nothing
        return view.venue_indices[seen + spec.n]
    elseif spec.kind == :wall_ns
        cutoff = Int128(ledger[decision_step].ts_ns) + spec.ns
        cutoff > last(ledger).ts_ns && return nothing
        lo, hi = decision_step, length(ledger)
        while lo < hi
            mid = lo + (hi - lo + 1) ÷ 2
            if ledger[mid].ts_ns <= cutoff
                lo = mid
            else
                hi = mid - 1
            end
        end
        return lo
    elseif spec.kind == :close
        return view.close_after[decision_step]
    else
        return length(ledger)
    end
end

# Window min/max equity and max drawdown over ledger steps [decision_step, end_index].
# The session-end case reads precomputed suffix arrays; bounded horizons scan the
# window without allocating a copy.
function _window_extremes(view::_OutcomeView, decision_step::Int, end_index::Int)
    ledger = view.ledger
    left = view.tree_size + decision_step - 1
    right = view.tree_size + end_index - 1
    empty_node = (typemax(Int64), typemin(Int64), Int64(0), Int64(0))
    before, after = empty_node, empty_node
    while left <= right
        if isodd(left)
            before = _combine_windows(before, view.equity_tree[left])
            left += 1
        end
        if iseven(right)
            after = _combine_windows(view.equity_tree[right], after)
            right -= 1
        end
        left ÷= 2
        right ÷= 2
    end
    return _combine_windows(before, after)
end

function _horizon_outcome(
    view::_OutcomeView,
    spec::OutcomeHorizonSpec,
    decision_step::Int,
    decision_id::Int64;
    session_end_step::Union{Nothing, Int} = nothing,
)
    ledger = view.ledger
    closing_fill = nothing
    anchor_inventory = ledger[decision_step].inventory_lots
    resolved = if spec.kind == :session_end && session_end_step !== nothing
        session_end_step
    elseif spec.kind == :close && (
        !isempty(_decision_orders(view, decision_id)) ||
        iszero(ledger[decision_step].inventory_lots)
    )
        fills = _decision_fills(view, decision_id)
        if isempty(fills)
            nothing
        else
            first_pair = first(sort(fills; by = last))
            first_fill, first_step = first_pair
            first_inventory = get(
                view.inventory_by_fill,
                first_fill.fill_id,
                ledger[first_step].inventory_lots,
            )
            signed_quantity = Int128(first_fill.qty_lots) * (first_fill.side == Buy ? 1 : -1)
            inventory_before = Int128(first_inventory) - signed_quantity
            reversed_on_fill =
                inventory_before != 0 && sign(inventory_before) != sign(first_inventory)
            anchor_inventory = first_inventory
            same_step = view.fills_by_step[first_step]
            anchor_index = view.fill_positions[first_fill.fill_id]
            if iszero(first_inventory) || reversed_on_fill
                closing_fill = first_fill
                first_step
            else
                close_index = _next_different_sign(view, first_step, anchor_index, first_inventory)
                if close_index !== nothing
                    closing_fill = same_step[close_index]
                    first_step
                else
                    view.close_after[first_step]
                end
            end
        end
    else
        _horizon_end_step(view, spec, decision_step)
    end
    fallback = resolved === nothing
    end_index = something(resolved, length(ledger))
    start = ledger[decision_step]
    finish = ledger[end_index]
    if spec.kind == :close && !fallback && closing_fill === nothing && !iszero(anchor_inventory)
        index = _next_different_sign(view, end_index, 0, anchor_inventory)
        index === nothing || (closing_fill = view.fills_by_step[end_index][index])
    end
    # A venue step may contain more fills after the closing execution. Value the
    # closing audit state and cut off fills at that execution rather than at the step.
    closing_index = closing_fill === nothing ? nothing : view.fill_positions[closing_fill.fill_id]
    partial_step =
        closing_index !== nothing && closing_index < length(view.fills_by_step[end_index])
    closing_audit = partial_step ? get(view.audit_by_fill, closing_fill.fill_id, nothing) : nothing
    finish_equity = if partial_step && closing_audit === nothing
        nothing
    elseif partial_step && closing_audit.inventory_after == 0
        closing_audit.cash_after
    elseif partial_step && view.marks_twice[end_index] === nothing
        nothing
    elseif partial_step
        _checked_i64(
            Int128(closing_audit.cash_after) + Int128(
                Simulation._signed_mark_value(
                    view.scale,
                    Int64(
                        closing_audit.inventory_after >= 0 ?
                        fld(view.marks_twice[end_index], 2) :
                        cld(view.marks_twice[end_index], 2),
                    ),
                    closing_audit.inventory_after,
                ),
            ),
            "close equity",
        )
    else
        finish.equity_subunits
    end
    pnl =
        start.equity_subunits === nothing || finish_equity === nothing ? nothing :
        _checked_i64(Int128(finish_equity) - Int128(start.equity_subunits), "horizon pnl")
    return_ppm =
        pnl === nothing || start.equity_subunits == 0 ? nothing :
        Float64(Int128(pnl) * Int128(1_000_000)) / Float64(start.equity_subunits)
    # Only this decision's fills applied at ledger steps inside the outcome window;
    # a same-nanosecond activation fill in a later step must not be counted.
    window_fills = [
        f for (f, step) in _decision_fills(view, decision_id) if step < end_index || (
            step == end_index && (!partial_step || view.fill_positions[f.fill_id] <= closing_index)
        )
    ]
    realized = _checked_i64(
        sum(
            (Int128(get(view.realized_by_fill, f.fill_id, Int64(0))) for f in window_fills);
            init = Int128(0),
        ),
        "decision realized pnl",
    )
    fees = _checked_i64(
        sum((Int128(f.fee_subunits) for f in window_fills); init = Int128(0)),
        "decision fees",
    )
    net_lots = _checked_i64(
        sum(
            (Int128(f.qty_lots) * (f.side == Buy ? 1 : -1) for f in window_fills);
            init = Int128(0),
        ),
        "decision net lots",
    )
    use_fill_prefix =
        closing_index !== nothing && haskey(view.fill_prefix_windows, Int64(end_index))
    min_equity, max_equity, max_dd, equity_count =
        _window_extremes(view, decision_step, use_fill_prefix ? end_index - 1 : end_index)
    if use_fill_prefix
        min_equity, max_equity, max_dd, equity_count = _combine_windows(
            (min_equity, max_equity, max_dd, equity_count),
            view.fill_prefix_windows[Int64(end_index)][closing_index],
        )
    end
    mae =
        start.equity_subunits === nothing ||
        equity_count == 0 ||
        (equity_count == 1 && end_index != decision_step) ? nothing :
        _checked_i64(Int128(min_equity) - Int128(start.equity_subunits), "adverse excursion")
    mfe =
        start.equity_subunits === nothing ||
        equity_count == 0 ||
        (equity_count == 1 && end_index != decision_step) ? nothing :
        _checked_i64(Int128(max_equity) - Int128(start.equity_subunits), "favorable excursion")
    return Dict{String, Any}(
        "name" => spec.name,
        "kind" => String(spec.kind),
        "n" => spec.n,
        "ns" => spec.ns,
        "end_step" => finish.step,
        "end_ts_ns" => finish.ts_ns,
        "end_reason" => fallback ? "session_end_fallback" : "horizon_reached",
        "start_mark_status" => String(start.mark_status),
        "start_inventory_lots" => start.inventory_lots,
        "end_mark_status" => String(finish.mark_status),
        "end_inventory_lots" =>
            partial_step && closing_audit !== nothing ? closing_audit.inventory_after :
            finish.inventory_lots,
        "market_covered" =>
            spec.kind != :wall_ns ||
            Int128(start.ts_ns) + spec.ns <= ledger[last(view.venue_indices)].ts_ns,
        # Equity delta over the whole paper book at both endpoints: it includes the
        # mark-to-market of any pre-existing inventory, not just this decision's fills.
        "paper_pnl_subunits" => pnl,
        "return_ppm" => return_ppm,
        "decision_realized_pnl_subunits" => realized,
        "decision_fees_subunits" => fees,
        "decision_net_lots" => net_lots,
        "decision_turnover_lots" => _checked_i64(
            sum((Int128(f.qty_lots) for f in window_fills); init = Int128(0)),
            "decision turnover lots",
        ),
        "decision_fills" => length(window_fills),
        "fills" => [
            Dict(
                "fill_id" => f.fill_id,
                "order_id" => f.order_id,
                "exchange_ts_ns" => f.exchange_ts_ns,
                "price_ticks" => f.price_ticks,
                "qty_lots" => f.qty_lots,
                "fee_subunits" => f.fee_subunits,
            ) for f in window_fills
        ],
        "max_drawdown_subunits" => equity_count == 0 ? nothing : max_dd,
        "max_adverse_excursion_subunits" => mae,
        "max_favorable_excursion_subunits" => mfe,
    )
end

function _outcome_dict(call, records, view::_OutcomeView, horizons, decision_step)
    decision_fills = [f for (f, _) in _decision_fills(view, call.decision_id)]
    status =
        _decision_status(call, records, decision_fills, _decision_orders(view, call.decision_id))
    submit_records = [r for r in records if r.action == :submit]
    orders = _decision_orders(view, call.decision_id)
    venue_rejected_ids = Set(order.order_id for order in orders if _venue_rejected(order))
    all_submissions_rejected =
        !isempty(submit_records) && all(submit_records) do record
            !record.accepted || record.order_id in venue_rejected_ids
        end
    if status == "rejected" ||
       status == "rejected_at_activation" ||
       (!isempty(call.phase_blocked) && isempty(call.intents)) ||
       (all_submissions_rejected && isempty(decision_fills))
        # A rejected decision never traded; attaching equity deltas would fabricate PnL.
        return Dict{String, Any}("status" => status, "horizons" => Dict{String, Any}())
    end
    has_submissions =
        any(intent -> intent isa OrderIntent, call.intents) ||
        any(intent -> intent isa OrderIntent, call.phase_blocked)
    horizon_outcomes = Dict{String, Any}()
    for spec in horizons
        outcome = _horizon_outcome(view, spec, decision_step, call.decision_id)
        if !has_submissions || outcome["decision_fills"] > 0
            horizon_outcomes[spec.name] = outcome
        end
    end
    return Dict{String, Any}("status" => status, "horizons" => horizon_outcomes)
end

# ── Row emitters ─────────────────────────────────────────────────────────────

function _trajectory_row(
    call,
    phase,
    records,
    view::_OutcomeView,
    horizons,
    decision_step,
    run_id,
    evaluated,
)
    point = view.ledger[decision_step]
    return Dict{String, Any}(
        "record_type" => TRAJECTORY_RECORD_TYPE,
        "schema_version" => 1,
        "paper_only" => true,
        "run_id" => run_id,
        "decision_id" => call.decision_id,
        "phase" => String(phase),
        "decision_ts_ns" => call.decision_ts_ns,
        "info_sequence" => call.info_sequence,
        "info_exchange_ts_ns" => call.info_exchange_ts_ns,
        "market" => _market_dict(call),
        "signal" => call.signal,
        "decision" => Dict{String, Any}(
            "evaluated" => evaluated,
            "action" => _decision_action(call),
            "intents" => _intent_dicts(call, records, _decision_orders(view, call.decision_id)),
            "phase_blocked_intents" => _blocked_intents(call),
        ),
        "paper_account" => Dict{String, Any}(
            "cash_subunits" => point.cash_subunits,
            "inventory_lots" => point.inventory_lots,
            "total_cost_subunits" => point.total_cost_subunits,
            "realized_pnl_subunits" => point.realized_pnl_subunits,
            "fees_subunits" => point.fees_subunits,
            "mark_price_ticks" => point.mark_price_ticks,
            "mark_status" => String(point.mark_status),
            "equity_subunits" => point.equity_subunits,
            "drawdown_subunits" => point.drawdown_subunits,
            "reported_inventory_lots" => call.reported_inventory_lots,
            "reported_cash_subunits" => call.reported_cash_subunits,
            "reported_open_orders" => [
                Dict(
                    "order_id" => o.order_id,
                    "side" => lowercase(string(o.side)),
                    "limit_price_ticks" => o.limit_price_ticks,
                    "qty_lots" => o.qty_lots,
                    "reported_filled_lots" => o.reported_filled_lots,
                ) for o in call.open_orders
            ],
        ),
        "fills" => [
            Dict(
                "fill_id" => f.fill_id,
                "order_id" => f.order_id,
                "exchange_ts_ns" => f.exchange_ts_ns,
                "price_ticks" => f.price_ticks,
                "qty_lots" => f.qty_lots,
                "fee_subunits" => f.fee_subunits,
                "side" => lowercase(string(f.side)),
                "liquidity" => String(f.liquidity),
            ) for (f, _) in _decision_fills(view, call.decision_id)
        ],
        "outcome" => _outcome_dict(call, records, view, horizons, decision_step),
    )
end

function _prediction_row(call, phase, records, run_id, observed_in_phase)
    return Dict{String, Any}(
        "record_type" => PREDICTION_RECORD_TYPE,
        "schema_version" => 1,
        "paper_only" => true,
        "run_id" => run_id,
        "decision_id" => call.decision_id,
        "phase" => String(phase),
        "sequence" => call.info_sequence,
        "decision_ts_ns" => call.decision_ts_ns,
        "exchange_ts_ns" => call.info_exchange_ts_ns,
        "features" =>
            !observed_in_phase || call.features === nothing ? nothing :
            _features_dict(call.features),
        "forecast" => observed_in_phase ? call.signal : nothing,
        "action" => _decision_action(call),
        "accepted" => count(r -> r.accepted, records),
        "rejected" => count(r -> !r.accepted, records),
    )
end

function _snn_decision_target(call)
    submits = [i for i in call.intents if i isa OrderIntent]
    isempty(submits) && return any(i -> i isa CancelIntent, call.intents) ? "cancel" : "hold"
    any(i -> i isa CancelIntent, call.intents) && return "mixed"
    sides = unique(i.side for i in submits)
    length(sides) == 1 || return "mixed"
    return only(sides) == Buy ? "buy" : "sell"
end

function _snn_row(
    call,
    phase,
    records,
    view::_OutcomeView,
    horizons,
    decision_step,
    normalizer,
    run_id,
    evaluated,
    observed_in_phase,
    phase_end,
    normalization_available,
)
    evaluated =
        evaluated && observed_in_phase && (isempty(call.phase_blocked) || !isempty(call.intents))
    target = evaluated ? _snn_decision_target(call) : nothing
    accepted = isempty(call.intents) || any(r -> r.accepted, records)
    submits = any(i -> i isa OrderIntent, call.intents)
    raw_features =
        !observed_in_phase || call.features === nothing ? nothing : _feature_vector(call.features)
    offline_features = nothing
    if observed_in_phase && call.features !== nothing && normalizer.fitted
        frame = FeatureFrame(FeatureRow[call.features])
        transform!(normalizer, frame)
        offline_features = _feature_vector(only(frame))
    end
    features =
        normalization_available && offline_features !== nothing ? copy(offline_features) : nothing
    outcomes = Dict{String, Any}()
    outcome_end_ts_ns = Dict{String, Any}()
    outcome_complete_ts_ns = Dict{String, Any}()
    if evaluated && accepted && (submits || !any(i -> i isa CancelIntent, call.intents))
        for spec in horizons
            outcome = _horizon_outcome(
                view,
                spec,
                decision_step,
                call.decision_id;
                session_end_step = phase == :test ? phase_end : nothing,
            )
            # A submission earns a label only when one of its own fills occurred
            # within the window, regardless of how its orders terminate later.
            covered =
                spec.kind != :wall_ns ||
                Int128(view.ledger[decision_step].ts_ns) + spec.ns <=
                view.ledger[last(view.venue_indices)].ts_ns
            if outcome["end_reason"] == "horizon_reached" &&
               outcome["paper_pnl_subunits"] !== nothing &&
               covered &&
               !_stale_outcome(outcome) &&
               outcome["end_step"] <= phase_end &&
               (
                   spec.kind != :wall_ns ||
                   phase_end == length(view.ledger) ||
                   Int128(view.ledger[decision_step].ts_ns) + spec.ns <
                   view.ledger[phase_end + 1].ts_ns
               ) &&
               (!submits || outcome["decision_fills"] > 0)
                outcomes[spec.name] = outcome["paper_pnl_subunits"]
                outcome_end_ts_ns[spec.name] = outcome["end_ts_ns"]
                outcome_complete_ts_ns[spec.name] =
                    spec.kind == :wall_ns ?
                    _checked_i64(
                        Int128(view.ledger[decision_step].ts_ns) + spec.ns,
                        "wall deadline",
                    ) : outcome["end_ts_ns"]
            end
        end
    end
    return Dict{String, Any}(
        "record_type" => SNN_RECORD_TYPE,
        "schema_version" => 1,
        "paper_only" => true,
        "run_id" => run_id,
        "sequence_id" => call.info_sequence,
        "timestamp_ns" => call.decision_ts_ns,
        "phase" => String(phase),
        "features" => features,
        "raw_features" => raw_features,
        "offline_train_normalized_features" => offline_features,
        "signal" => observed_in_phase ? call.signal : nothing,
        "decision_target" => target,
        "outcome" => outcomes,
        "outcome_end_ts_ns" => outcome_end_ts_ns,
        "outcome_complete_ts_ns" => outcome_complete_ts_ns,
    )
end

_stale_outcome(outcome) = any(("start", "end")) do endpoint
    get(outcome, endpoint * "_mark_status", "fresh") == "stale" &&
        get(outcome, endpoint * "_inventory_lots", 0) != 0
end

_checked_i64(value::Integer, what) = _checked_i64(Int128(value), what)
function _checked_i64(value::Int128, what)
    typemin(Int64) <= value <= typemax(Int64) || throw(ArgumentError("$what overflows Int64"))
    return Int64(value)
end
