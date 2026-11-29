from types import SimpleNamespace

import pytest

from castlearq.api import _runtime_metrics_projection
from castlearq.runtime_metrics import normalize_openvino_chat_metrics


def metric_result(**values):
    metrics = {}
    for name, value in values.items():
        metrics["get_" + name] = lambda value=value: value
    return SimpleNamespace(perf_metrics=SimpleNamespace(**metrics))


def average(mean):
    return SimpleNamespace(mean=mean, std=1.0)


def test_openvino_turn_statistics_use_the_mean_and_normalize_units():
    result = metric_result(
        num_input_tokens=42, num_generated_tokens=4, ttft=average(75),
        generate_duration=average(250), tpot=average(50), throughput=average(20),
        inference_duration=average(210), load_time=900,
    )
    mapped = _runtime_metrics_projection(normalize_openvino_chat_metrics(result))
    assert mapped["source"] == "openvino_genai"
    assert mapped["scope"] == "turn" and mapped["requested_device"] == "CPU"
    assert mapped["input_tokens"] == 42 and mapped["generated_tokens"] == 4
    assert mapped["ttft_seconds"] == 0.075
    assert mapped["generation_time_seconds"] == 0.25
    assert mapped["tpot_seconds"] == 0.05 and mapped["generation_tokens_per_second"] == 20
    assert mapped["inference_time_seconds"] == pytest.approx(0.21)
    assert mapped["load_time_seconds"] is None and mapped["prompt_tokens"] is None


@pytest.mark.parametrize("invalid", [None, float("nan"), float("inf"), -1, "7", True, 10**1000])
def test_invalid_native_fields_are_independently_omitted(invalid):
    metrics = normalize_openvino_chat_metrics(metric_result(
        num_input_tokens=invalid, num_generated_tokens=0,
        ttft=average(0), generate_duration=average(invalid), tpot=average(invalid),
        inference_duration=average(invalid), throughput=average(invalid),
    ))
    assert metrics.input_tokens is None and metrics.generated_tokens == 0
    assert metrics.ttft_seconds == 0
    assert metrics.generation_time_seconds is None and metrics.inference_time_seconds is None
    assert metrics.tpot_seconds is None and metrics.generation_tokens_per_second is None


def test_missing_throwing_and_contradictory_native_metrics(caplog):
    def broken_getter():
        raise RuntimeError("private SDK diagnostic")

    perf = metric_result(
        num_input_tokens=4.5, num_generated_tokens=5, tpot=average(50),
        ttft=average(100), generate_duration=average(50), throughput=average(99),
    ).perf_metrics
    perf.get_inference_duration = broken_getter
    metrics = normalize_openvino_chat_metrics(SimpleNamespace(perf_metrics=perf))
    assert metrics.input_tokens is None and metrics.generated_tokens == 5
    assert metrics.ttft_seconds is None and metrics.generation_tokens_per_second is None
    assert metrics.generation_time_seconds == 0.05 and metrics.tpot_seconds == 0.05
    assert metrics.inference_time_seconds is None
    assert "metric extraction failed for get_inference_duration" in caplog.text
    assert "private SDK diagnostic" not in caplog.text
    assert normalize_openvino_chat_metrics("text-only").generated_tokens is None


def test_one_token_does_not_report_decode_statistics():
    metrics = normalize_openvino_chat_metrics(metric_result(
        num_generated_tokens=1, tpot=average(10), throughput=average(100), ttft=average(100),
    ))
    assert metrics.tpot_seconds is None and metrics.generation_tokens_per_second is None
    assert metrics.ttft_seconds == 0.1
