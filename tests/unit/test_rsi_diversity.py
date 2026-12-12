"""Behavioral feedback is scoped to the search slice and never exempts measured trials."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal
from unittest.mock import patch

import pandas as pd
import pytest

from alphaevo.backtest.condition import ConditionEvaluator
from alphaevo.backtest.indicators import IndicatorRegistry
from alphaevo.cli.demo import load_showcase_snapshot
from alphaevo.models.enums import ChangeType, ExitReason, RSILevel, SignalDirection
from alphaevo.models.execution import (
    BacktestResult,
    EvaluationReport,
    OverallMetrics,
    StrategyChange,
    TradeSignal,
)
from alphaevo.models.strategy import Strategy, StrategyCondition, StrategyEntry, TunableParam
from alphaevo.rsi import (
    CouncilProposal,
    DeliberationRecord,
    HeterogeneousCouncil,
    ProposalFeedback,
    ProsecutorAudit,
    RSICharter,
    RSIRunResult,
    StockRSIEngine,
    analyze_entry_bottlenecks,
    build_rsi_trajectory,
    parse_rsi_program,
)
from alphaevo.rsi.diversity import _TradeHistory
from alphaevo.strategy.dsl.parser import StrategyParser
from alphaevo.truth.kernel import KernelEvaluationOutcome


def _seed() -> Strategy:
    return StrategyParser().parse_file(Path("strategies/builtin/rsi_reversion.yaml"))


def _trade(symbol: str) -> TradeSignal:
    return TradeSignal(
        symbol=symbol,
        signal_date=date(2025, 4, 1),
        direction=SignalDirection.LONG,
        entry_price=10.0,
        exit_date=date(2025, 4, 3),
        exit_price=11.0,
        exit_reason=ExitReason.SIGNAL,
        return_pct=0.1,
        holding_days=2,
    )


def _outcome(*trades: TradeSignal) -> KernelEvaluationOutcome:
    return KernelEvaluationOutcome(
        strategy_id="s",
        family_id="s",
        data_fingerprint="sample",
        backtest_result=BacktestResult(strategy_id="s", batch_id="a", signals=list(trades)),
        evaluation=EvaluationReport(
            strategy_id="s",
            overall=OverallMetrics(signal_count=sum(t.exit_price is not None for t in trades)),
        ),
    )


def test_repeats_require_exact_closed_trades_and_only_teach_their_own_parent() -> None:
    history = _TradeHistory()
    a, b = _trade("A"), _trade("B")
    a._entry_exec_utc_ns = 100
    assert history.observe("base", _outcome(a, b)) is None
    a.indicator_snapshot = {"rsi_14": 24.8}
    assert history.observe("second", _outcome(b, a), parent_id="base", single_target="t1") == "base"
    assert history.observe("third", _outcome(a, b), parent_id="second") == "base"
    assert history.feedback("base", 5).unchanged_targets == ("t1",)
    assert not history.feedback("second", 5).unchanged_targets
    assert history.observe("different", _outcome(a, a)) is None
    assert (
        history.observe("fourth", _outcome(a, b), parent_id="different", single_target="t2")
        == "base"
    )
    assert not history.feedback("different", 5).unchanged_targets
    a._entry_exec_utc_ns += 1
    assert history.observe("later", _outcome(a, b)) is None
    a.exit_price = 11.01
    assert history.observe("price", _outcome(a, b)) is None
    a.exit_reason = ExitReason.TAKE_PROFIT
    assert history.observe("reason", _outcome(a, b)) is None
    assert history.summary.distinct_nonempty == 5
    assert history.summary.repeated_nonempty == 3
    assert _TradeHistory().observe("fresh", _outcome(b, a)) is None


def test_empty_or_incomplete_evaluations_do_not_create_repeat_evidence() -> None:
    h = _TradeHistory()
    pending = _trade("pending")
    pending.exit_price = None
    assert h.observe("a", _outcome()) is None
    assert h.observe("b", _outcome(pending), parent_id="a", single_target="x") is None
    incomplete = _outcome()
    incomplete.evaluation.overall.signal_count = 10
    assert h.observe("c", incomplete) is None
    assert (
        h.observe("bad", _outcome(_trade("x").model_copy(update={"entry_price": float("inf")})))
        is None
    )
    assert h.summary.empty == 2 and h.summary.unavailable == 2
    assert not h.summary.repeated_nonempty and not h.feedback("a", 1).unchanged_targets


@pytest.mark.parametrize(
    ("op", "observations", "expected", "added"),
    [
        ("<", [0.3, 0.31, 0.8], 0.4, 2),
        ("<=", [0.3, 0.31, 0.8], 0.3, 1),
        (">", [0.1, 0.09, -0.8], 0, 2),
        (">=", [0.1, 0.09, -0.8], 0.1, 1),
    ],
)
def test_relaxation_matches_exact_replay_on_decimal_grid(
    op: str,
    observations: list[float],
    expected: float,
    added: int,
) -> None:
    s = _seed()
    s.entry = StrategyEntry(
        logic="or",
        triggers=[
            StrategyCondition(indicator="rsi_14", op=op, value=0.2),
            StrategyCondition(indicator="has_stop_signal", op="==", value=True),
        ],
        guards=[StrategyCondition(indicator="close_above_ma20", op="==", value=True)],
    )
    target = "entry.triggers[indicator=rsi_14].value"
    s.params.tunable = [TunableParam(target=target, range=(0, 0.5), step=0.1)]
    df = pd.DataFrame({"close": [1] * 6})
    pre = {
        "rsi_14": [*observations, 0.2, 0.2, float("nan")],
        "has_stop_signal": [False, False, False, True, False, False],
        "close_above_ma20": [True, True, True, True, False, True],
    }
    with patch.object(IndicatorRegistry, "precompute", return_value=pre):
        r = analyze_entry_bottlenecks(s, {"S": df})
    assert r.conditions[0].sole_blocker_bars == 0
    probe = r.conditions[0].relaxation
    assert probe is not None and probe.target == target and probe.to_value == expected
    assert probe.additional_bars == added
    assert s.entry.triggers[0].value == 0.2
    s.entry.triggers[0].value = probe.to_value
    oracle = ConditionEvaluator()
    assert (
        sum(oracle.evaluate_entry(s.entry, df, i, precomputed=pre) for i in range(6))
        == r.combined_pass_bars + added
    )


def test_relaxation_respects_hard_guards_and_missing_or_ambiguous_values() -> None:
    s = _seed()
    c = StrategyCondition(indicator="rsi_14", op="<", value=30)
    s.entry = StrategyEntry(
        conditions=[c], guards=[StrategyCondition(indicator="has_stop_signal", op="==", value=True)]
    )
    target = "entry.conditions[indicator=rsi_14].value"
    s.params.tunable = [TunableParam(target=target, range=(20, 35), step=1)]
    df = pd.DataFrame({"close": [1, 2, 3, 4]})
    pre = {"rsi_14": [30.1, 35.0, 32.1, float("nan")], "has_stop_signal": [False, True, True, True]}
    with patch.object(IndicatorRegistry, "precompute", return_value=pre):
        r = analyze_entry_bottlenecks(s, {"S": df, "T": df})
        probe = r.conditions[0].relaxation
        assert probe and (probe.to_value, probe.additional_bars) == (33.0, 2)
        props = HeterogeneousCouncil().generate_candidates(
            s,
            EvaluationReport(strategy_id=s.meta.id),
            bottleneck=r,
            feedback=ProposalFeedback(min_signals=30),
            max_candidates=1,
        )
        assert props[0].proposal.changes[0].to_value == 33.0
        pre["rsi_14"][2] = 35
        assert analyze_entry_bottlenecks(s, {"S": df}).conditions[0].relaxation is None
        s.entry.conditions.append(c.model_copy())
        assert all(not x.relaxation for x in analyze_entry_bottlenecks(s, {"S": df}).conditions)


def _proposal(target: str, value: float) -> CouncilProposal:
    return CouncilProposal(
        proposer_model="heuristic",
        proposer_family="deterministic",
        rationale="test",
        changes=[
            StrategyChange(
                change_type=ChangeType.ADJUST_EXIT,
                target=target,
                from_value=0.05,
                to_value=value,
                reason="test",
            )
        ],
    )


def test_planner_defers_related_edits_only_after_approval_and_keeps_fallback() -> None:
    s = _seed()
    ev = EvaluationReport(strategy_id=s.meta.id)
    council = HeterogeneousCouncil()
    proposals = [_proposal("exit.stop_loss.value", v) for v in (0.06, 0.07, 0.08)]
    proposals.append(_proposal("exit.take_profit.value", 3))

    def audit(*args, **kwargs):
        return ProsecutorAudit(
            prosecutor_model="heuristic",
            prosecutor_family="deterministic",
            approved=args[2][0].to_value != 0.06,
        )

    def actions(feedback):
        return [
            d.proposal.changes[0].to_value
            for d in council.generate_candidates(s, ev, feedback=feedback, max_candidates=3)
        ]

    with (
        patch.object(council, "_build_heuristic_proposals", return_value=proposals),
        patch.object(council, "_run_prosecutor", side_effect=audit),
    ):
        assert actions(None) == [0.06, 0.07, 0.08, 3]
        assert actions(ProposalFeedback(min_signals=10)) == [0.06, 0.07, 3, 0.08]
        assert actions(
            ProposalFeedback(min_signals=10, unchanged_targets=("exit.stop_loss.value",))
        ) == [3, 0.06, 0.07, 0.08]
    assert not parse_rsi_program("diversify_candidates: false").diversify_candidates


def test_equivalent_traces_never_form_a_dpo_pair() -> None:
    winner = DeliberationRecord(
        round_num=2,
        parent_strategy_id="seed",
        candidate_strategy_id="a",
        proposer_model="heuristic",
        proposer_family="deterministic",
        prosecutor_model="heuristic",
        prosecutor_family="deterministic",
        prosecutor_approved=True,
        l0_outcome="keep",
        proposed_changes=["holding +1"],
        fitness_after=0.8,
        null_passed=True,
        same_trades_as="old",
    )
    rejected = winner.model_copy(
        update=dict(
            candidate_strategy_id="b",
            l0_outcome="revert",
            proposed_changes=["holding -1"],
            veto_reasons=["null_control"],
        )
    )
    result = RSIRunResult.model_construct(
        charter_name="test",
        trial_family_id="seed",
        seed_strategy_id="seed",
        champion_id="a",
        deliberations=[winner, rejected],
    )
    export = build_rsi_trajectory(result)
    assert not export.dpo_pairs and export.steps[1].same_trades_as == "old"
    rejected.same_trades_as = "other"
    assert len(build_rsi_trajectory(result).dpo_pairs) == 1


def test_measured_repeats_remain_in_ledger_but_holdout_does_not(tmp_path: Path) -> None:
    s = _seed()
    s.entry = StrategyEntry(conditions=[StrategyCondition(indicator="rsi_14", op="<", value=101)])
    s.params.tunable = []
    setup = RSICharter(
        allowed_levels=[RSILevel.L1_STRATEGY],
        max_rounds=1,
        max_candidates_per_round=2,
        max_trials_budget=3,
        min_signals=999,
        null_permutations=10,
        locked_holdout_pct=0.2,
    )
    market, _ = load_showcase_snapshot()
    data = {"AAPL": market["AAPL"].iloc[:160]}
    council = HeterogeneousCouncil()

    def make(value):
        return CouncilProposal(
            proposer_model="heuristic",
            proposer_family="deterministic",
            rationale="test",
            changes=[
                StrategyChange(
                    change_type=ChangeType.LOOSEN_FILTER,
                    target="entry.conditions[indicator=rsi_14].value",
                    from_value=101.0,
                    to_value=value,
                    reason="test",
                )
            ],
        )

    engine = StockRSIEngine(db_path=tmp_path / "trials.db", council=council, enable_crossover=False)
    with patch.object(
        council, "_build_heuristic_proposals", return_value=[make(102.0), make(103.0)]
    ):
        r = engine.run(s, data, charter=setup, persist_champion=False, capture_search_replay=True)
    assert r.search_replay is not None
    assert len(r.search_replay.market_data["AAPL"]) < len(data["AAPL"])
    assert "search_replay" not in r.model_dump(mode="json")
    assert "market_data" not in r.search_replay.model_dump(mode="json")
    assert r.holdout_evaluation is not None and r.kernel_intact and r.promotions == 0
    assert r.total_trials_recorded == 3
    assert (
        r.trade_sequences
        and r.trade_sequences.distinct_nonempty == 1
        and r.trade_sequences.repeated_nonempty == 2
    )
    assert r.rows[-1].same_trades_as == s.meta.id
    assert all(d.same_trades_as == s.meta.id for d in r.deliberations)
    assert "Repeated: 2" in engine.render_markdown(r)
    assert engine.render_tsv(r).splitlines()[-1].endswith(s.meta.id)


def test_zero_signal_ablation_preserves_guards_and_requires_unique_target() -> None:
    from alphaevo.reflection.mutator import StrategyMutator

    s = _seed()
    s.entry = StrategyEntry(
        triggers=[
            StrategyCondition(indicator="rsi_14", op="<", value=0),
            StrategyCondition(indicator="has_stop_signal", op="==", value=True),
        ],
        guards=[StrategyCondition(indicator="close_above_ma20", op="==", value=True)],
    )
    s.params.tunable = []
    df = pd.DataFrame({"close": [1, 2]})
    pre = {"rsi_14": [40, 10], "has_stop_signal": [True, True], "close_above_ma20": [True, False]}

    def proposals():
        with patch.object(IndicatorRegistry, "precompute", return_value=pre):
            diagnosis = analyze_entry_bottlenecks(s, {"S": df})
        return HeterogeneousCouncil().generate_candidates(
            s,
            EvaluationReport(strategy_id=s.meta.id),
            bottleneck=diagnosis,
            feedback=ProposalFeedback(min_signals=20),
            max_candidates=3,
        )

    edits = proposals()
    assert edits[0].proposal.changes[0].target == "entry.logic"
    change = edits[1].proposal.changes
    assert len(change) == 1 and change[0].change_type == ChangeType.REMOVE_CONDITION
    mutated = StrategyMutator().mutate(s, change, atomic=True)
    assert mutated.entry.guards == s.entry.guards and mutated.entry.triggers == s.entry.triggers[1:]
    s.entry.triggers.append(StrategyCondition(indicator="rsi_14", op="<", value=100))
    assert all(
        c.change_type != ChangeType.REMOVE_CONDITION
        for d in proposals()
        for c in d.proposal.changes
    )


def test_many_eligible_bars_but_few_trades_prioritize_shorter_exposure() -> None:
    s = _seed()
    s.entry = StrategyEntry(conditions=[StrategyCondition(indicator="rsi_14", op="<", value=101)])
    s.exit.max_holding_days = 12
    market, _ = load_showcase_snapshot()
    diagnosis = analyze_entry_bottlenecks(s, {"S": market["AAPL"].iloc[:100]})
    assert diagnosis.combined_pass_bars >= 30
    edits = HeterogeneousCouncil().generate_candidates(
        s,
        EvaluationReport(strategy_id=s.meta.id, overall=OverallMetrics(signal_count=19)),
        bottleneck=diagnosis,
        feedback=ProposalFeedback(min_signals=30),
        max_candidates=2,
    )
    first = edits[0].proposal.changes[0]
    assert first.target == "exit.max_holding_days" and first.to_value < s.exit.max_holding_days
    assert edits[1].proposal.changes[0].target != first.target


def test_web_rsi_reuses_search_diagnostics_and_never_charts_locked_bars(tmp_path: Path) -> None:
    from alphaevo.core.config import AppConfig
    from alphaevo.truth.kernel import EvaluationKernel, split_market_data_with_holdout
    from alphaevo.web.server import AlphaEvoWebService

    s = _seed()
    s.entry = StrategyEntry(conditions=[StrategyCondition(indicator="rsi_14", op="<", value=101)])
    s.params.tunable = []
    market, _ = load_showcase_snapshot()
    data = {"AAPL": market["AAPL"].iloc[:160]}
    vault, _ = split_market_data_with_holdout(data, holdout_pct=0.2)
    frame = vault.search_data["AAPL"]
    last = str(frame.date.iloc[-1])[:10]
    original = EvaluationKernel.evaluate

    def guarded_evaluate(self, strategy, data, **kwargs):
        assert len(data["AAPL"]) < 160
        return original(self, strategy, data, **kwargs)

    cfg = AppConfig(db_path=str(tmp_path / "rsi.db"))
    svc = AlphaEvoWebService(cfg, report_dir=tmp_path, live_data=False)
    with (
        patch.object(svc, "_resolve_input_strategy", return_value=s),
        patch.object(svc, "_load_market_data", return_value=(data, "test", True, False)),
        patch.object(EvaluationKernel, "evaluate", guarded_evaluate),
    ):
        result = svc.run_rsi(strategy_id=s.meta.id, rounds=1, enable_l2=False, holdout_pct=0.2)
    assert result["replay_window"] == "search" and result["holdout_metrics"]["signal_count"] >= 0
    assert result["bottleneck_report"]["total_evaluated_bars"] == len(frame) < 160
    assert result["equity_curve"] and result["trade_replays"]
    assert max(p["date"][:10] for p in result["equity_curve"]) <= last
    assert max(b["date"][:10] for t in result["trade_replays"] for b in t["bars"]) <= last
    assert sum(result["trade_sequences"].values()) == result["total_trials_recorded"]


def test_locked_holdout_rejects_insufficient_data_before_search() -> None:
    market, _ = load_showcase_snapshot()
    engine = StockRSIEngine(db_path=":memory:")
    with (
        patch.object(engine, "_eval_with_kernel") as evaluate,
        pytest.raises(ValueError, match="unique trading dates"),
    ):
        engine.run(
            _seed(),
            {"AAPL": market["AAPL"].iloc[:20]},
            charter=RSICharter(locked_holdout_pct=0.2),
            persist_champion=False,
        )
    evaluate.assert_not_called()


@pytest.mark.parametrize("logic", ["or", "and"])
def test_sole_blockers_require_all_other_terms_and_one_evaluation_per_bar(
    logic: Literal["and", "or"],
) -> None:
    strategy = _seed()
    strategy.entry = StrategyEntry(
        logic=logic,
        triggers=[
            StrategyCondition(indicator="close_above_ma20", op="==", value=True),
            StrategyCondition(indicator="has_stop_signal", op="==", value=True),
        ],
        conditions=[StrategyCondition(indicator="rsi_14", op="<", value=30)],
        guards=[StrategyCondition(indicator="close_below_ma10", op="==", value=True)],
        filters=[StrategyCondition(indicator="st_flag", op="==", value=False)],
    )
    precomputed = {
        "close_above_ma20": [True, False, False, True, True, True],
        "has_stop_signal": [False, True, False, True, True, True],
        "close_below_ma10": [True, False, True, True, False, True],
        "st_flag": [False, False, False, True, True, False],
    }
    df = pd.DataFrame({"close": [10] * 6})
    evaluator = ConditionEvaluator()
    expected = sum(
        evaluator.evaluate_entry(strategy.entry, df, idx, precomputed=precomputed)
        for idx in range(len(df))
    )
    with (
        patch.object(IndicatorRegistry, "precompute", return_value=precomputed),
        patch.object(
            ConditionEvaluator, "evaluate_condition", wraps=evaluator.evaluate_condition
        ) as evaluate,
    ):
        report = analyze_entry_bottlenecks(strategy, {"S": df})
    assert [c.indicator for c in report.conditions] == list(precomputed)
    assert evaluate.call_count == len(df) * len(precomputed)
    assert report.combined_pass_rate == round(expected / len(df), 6)
    assert [c.sole_blocker_bars for c in report.conditions] == (
        [0, 0, 1, 1] if logic == "or" else [0, 1, 0, 1]
    )
