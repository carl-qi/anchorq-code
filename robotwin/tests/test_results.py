from robotwin_benchmark.results import completed_episode_keys, summarize_records, wilson_interval


def test_summary_collapses_failed_retry() -> None:
    base = {
        "schema_version": 1,
        "protocol": "p",
        "task": "handover_mic",
        "split": "reproduction",
        "seed": 1,
        "episode_index": 0,
        "policy_decisions": 2,
        "simulator_steps": 10,
    }
    summaries = summarize_records(
        [
            {**base, "status": "error", "success": False},
            {**base, "seed": 10, "status": "completed", "success": True},
        ]
    )

    assert summaries[0]["attempts"] == 2
    assert summaries[0]["episodes"] == 1
    assert summaries[0]["errors"] == 0
    assert summaries[0]["success_rate"] == 1.0
    assert completed_episode_keys([{**base, "seed": 10, "status": "completed"}]) == {
        ("p", "handover_mic", "reproduction", 0)
    }


def test_wilson_interval_handles_empty_and_nonempty_samples() -> None:
    assert wilson_interval(0, 0) == (0.0, 1.0)
    low, high = wilson_interval(5, 10)
    assert low < 0.5 < high


def test_incomplete_episode_set_has_no_reported_success_rate():
    from robotwin_benchmark.cli import _base_pi05_eval_metrics

    episode = {"protocol": "p", "task": "handover_mic", "split": "reproduction", "seed": 0,
               "status": "completed", "success": True, "policy_decisions": 2, "simulator_steps": 10}
    summary, = summarize_records([
        {**episode, "episode_index": 0},
        {**episode, "episode_index": 1, "seed": 1, "status": "error"},
    ])
    assert summary["errors"] == 1 and summary["episodes"] == 1
    assert summary["success_rate"] is None and summary["wilson_95_low"] is None
    assert "success_rate" not in _base_pi05_eval_metrics(summary)
