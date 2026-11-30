"""Unit tests for Phase 5: Evaluation Harness (M15) and Coordinator config."""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

import pytest

from evaluation.harness import EvaluationHarness, IntentStats, LogEntry
from fusion.coordinator import SystemConfig


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _tmp_harness() -> tuple[EvaluationHarness, Path]:
    tmp = tempfile.mktemp(suffix=".jsonl")
    h = EvaluationHarness(log_path=tmp)
    return h, Path(tmp)


# ---------------------------------------------------------------------------
# M15: EvaluationHarness
# ---------------------------------------------------------------------------

class TestEvaluationHarness:

    def test_record_latency_writes_jsonl(self):
        h, path = _tmp_harness()
        h.record_latency("left_click", latency_ms=20.5, source="vision")
        h.close()
        lines = path.read_text().strip().splitlines()
        assert len(lines) == 1
        entry = json.loads(lines[0])
        assert entry["intent_type"] == "left_click"
        assert entry["latency_ms"] == 20.5
        assert entry["source"] == "vision"

    def test_record_accuracy_writes_correct_field(self):
        h, path = _tmp_harness()
        h.record_accuracy("scroll_up", correct=True, source="audio")
        h.close()
        entry = json.loads(path.read_text().strip())
        assert entry["correct"] is True
        assert entry["intent_type"] == "scroll_up"

    def test_multiple_entries_multiple_lines(self):
        h, path = _tmp_harness()
        for i in range(5):
            h.record_latency("cursor_move", latency_ms=float(i * 5), source="vision")
        h.close()
        lines = path.read_text().strip().splitlines()
        assert len(lines) == 5

    def test_summary_total_events(self):
        h, _ = _tmp_harness()
        for _ in range(10):
            h.record_latency("move", latency_ms=15.0)
        h.close()
        s = h.summary()
        assert s["total_events"] == 10

    def test_summary_mean_latency(self):
        h, _ = _tmp_harness()
        for ms in [10.0, 20.0, 30.0]:
            h.record_latency("move", latency_ms=ms)
        h.close()
        s = h.summary()
        assert abs(s["overall_mean_latency_ms"] - 20.0) < 0.01

    def test_summary_p95_latency(self):
        h, _ = _tmp_harness()
        for i in range(100):
            h.record_latency("move", latency_ms=float(i))
        h.close()
        s = h.summary()
        assert s["overall_p95_latency_ms"] is not None
        # P95 of 0..99 should be ~94-95
        assert 90.0 <= s["overall_p95_latency_ms"] <= 99.0

    def test_summary_accuracy(self):
        h, _ = _tmp_harness()
        for _ in range(8):
            h.record_accuracy("left_click", correct=True)
        for _ in range(2):
            h.record_accuracy("left_click", correct=False)
        h.close()
        s = h.summary()
        assert abs(s["overall_accuracy_pct"] - 80.0) < 0.1

    def test_per_intent_stats(self):
        h, _ = _tmp_harness()
        h.record_latency("scroll_up", latency_ms=25.0, source="audio")
        h.record_latency("scroll_up", latency_ms=35.0, source="audio")
        h.record_accuracy("scroll_up", correct=True)
        h.close()
        s = h.summary()
        pi = s["per_intent"]["scroll_up"]
        assert pi["total_events"] == 2
        assert abs(pi["mean_latency_ms"] - 30.0) < 0.01
        assert pi["accuracy_pct"] == 100.0

    def test_no_latency_summary_handles_empty(self):
        h, _ = _tmp_harness()
        h.close()
        s = h.summary()
        assert s["total_events"] == 0
        assert s["overall_mean_latency_ms"] is None

    def test_context_manager(self):
        tmp = tempfile.mktemp(suffix=".jsonl")
        with EvaluationHarness(log_path=tmp) as h:
            h.record_latency("undo", latency_ms=12.0)
        # File should be closed and flushed
        assert Path(tmp).exists()
        lines = Path(tmp).read_text().strip().splitlines()
        assert len(lines) == 1

    def test_export_csv(self):
        h, path = _tmp_harness()
        h.record_latency("copy", latency_ms=18.0)
        h.record_latency("paste", latency_ms=22.0)
        h.close()
        csv_path = h.export_csv()
        assert csv_path.exists()
        content = csv_path.read_text()
        assert "intent_type" in content
        assert "copy" in content or "paste" in content
        csv_path.unlink()

    def test_log_file_created_in_subdirectory(self):
        tmp_dir = tempfile.mkdtemp()
        log_path = os.path.join(tmp_dir, "subdir", "eval.jsonl")
        h = EvaluationHarness(log_path=log_path)
        h.record_latency("test", latency_ms=1.0)
        h.close()
        assert Path(log_path).exists()

    def test_append_mode_does_not_truncate(self):
        tmp = tempfile.mktemp(suffix=".jsonl")
        h1 = EvaluationHarness(log_path=tmp)
        h1.record_latency("click", latency_ms=10.0)
        h1.close()
        h2 = EvaluationHarness(log_path=tmp)
        h2.record_latency("drag", latency_ms=20.0)
        h2.close()
        lines = Path(tmp).read_text().strip().splitlines()
        assert len(lines) == 2


# ---------------------------------------------------------------------------
# IntentStats unit tests
# ---------------------------------------------------------------------------

class TestIntentStats:

    def test_mean_latency_single(self):
        s = IntentStats(intent_type="move", latency_samples=[50.0])
        assert s.mean_latency_ms == 50.0

    def test_p95_latency_two_samples(self):
        s = IntentStats(intent_type="move", latency_samples=[10.0, 90.0])
        assert s.p95_latency_ms == 90.0

    def test_accuracy_pct(self):
        s = IntentStats(intent_type="click", correct_count=7, total_labelled=10)
        assert s.accuracy_pct == 70.0

    def test_accuracy_no_labels(self):
        s = IntentStats(intent_type="click")
        assert s.accuracy_pct is None

    def test_to_dict_keys(self):
        s = IntentStats(intent_type="scroll_up", latency_samples=[20.0])
        d = s.to_dict()
        assert "mean_latency_ms" in d
        assert "p95_latency_ms" in d
        assert "accuracy_pct" in d
        assert "total_events" in d


# ---------------------------------------------------------------------------
# SystemConfig defaults
# ---------------------------------------------------------------------------

class TestSystemConfig:

    def test_default_camera_index(self):
        cfg = SystemConfig()
        assert cfg.camera_index == 0

    def test_default_sample_rate(self):
        cfg = SystemConfig()
        assert cfg.sample_rate == 16000

    def test_default_evaluation_enabled(self):
        cfg = SystemConfig()
        assert cfg.enable_evaluation is True

    def test_custom_config(self):
        cfg = SystemConfig(
            camera_index=1,
            show_debug_window=False,
            confirm_timeout_sec=2.0,
        )
        assert cfg.camera_index == 1
        assert cfg.show_debug_window is False
        assert cfg.confirm_timeout_sec == 2.0

    def test_default_activation_hold(self):
        cfg = SystemConfig()
        assert 0.1 <= cfg.activation_hold_sec <= 2.0

    def test_eval_log_path_default(self):
        cfg = SystemConfig()
        assert cfg.eval_log_path.endswith(".jsonl")
