"""Resident context selection from synthetic native planner output."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from castlearq import _resident_context as context
from castlearq import runtime_artifact_observer as observation
from castlearq.runtimes import RuntimeProbeResult
from tests.test_generation_diagnostics import runtime
from tests.test_prolonged_chat import open_pilot


_GIB = 1024**3
_ROWS = "Vulkan0 15088 1173 505 \nHost 682 0 36 \n"


def model_plan(tokens, *, bytes_per_token=65536, model_mib=15088, host_mib=718):
    return context.ResidentMemoryEstimate(
        context.MemoryBreakdown(model_mib, 149 + tokens * bytes_per_token // 1024**2, 505),
        context.MemoryBreakdown(host_mib, 0, 0),
    )


@pytest.mark.parametrize(("free_mib", "native", "expected"), [
    (20000, 262144, 18944), (24000, 262144, 65536), (28000, 25100, 25088),
])
def test_selects_aligned_windows_with_native_and_resource_caps(free_mib, native, expected):
    planner = Mock(side_effect=model_plan)
    result = context.select_resident_context(native, free_mib, 39 * _GIB, planner)
    assert result.native_tokens == native
    assert result.recommended_tokens == expected
    assert result.memory == model_plan(expected)
    assert any(call.args == (expected,) for call in planner.call_args_list)
    assert planner.call_count <= 10


def test_uses_native_projections_for_different_model_characteristics():
    hybrid = context.select_resident_context(262144, 20200, 40 * _GIB, model_plan)
    heavier_kv = context.select_resident_context(
        262144, 20200, 40 * _GIB,
        lambda size: model_plan(size, bytes_per_token=131072, model_mib=14000),
    )
    assert hybrid.recommended_tokens != heavier_kv.recommended_tokens
    assert hybrid.memory.vram.context_mib != heavier_kv.memory.vram.context_mib


@pytest.mark.parametrize(("native", "vram", "ram", "error"), [
    (None, 24000, 32, "incomplete"), (32768, None, 32, "incomplete"), (32768, 24000, None, "incomplete"),
    (15000, 24000, 32, "below"), (32768, 23000, 15, "insufficient"),
    (65536, 15000, 32, "minimum"),
])
def test_unavailable_evidence_or_resources_do_not_fall_back(native, vram, ram, error):
    with pytest.raises(context.ResidentContextEstimateError, match=error):
        context.select_resident_context(native, vram, None if ram is None else ram * _GIB, model_plan)


def test_host_breakdown_can_constrain_context():
    def planner(tokens):
        return model_plan(tokens, host_mib=tokens // 4)

    result = context.select_resident_context(262144, 28000, 18 * _GIB, planner)
    assert result.recommended_tokens == 20480


@pytest.mark.parametrize("stdout", ["", "Vulkan0 1 2 3", _ROWS + _ROWS, _ROWS.replace("1173", "?"),
                                     _ROWS.replace("1173", "0"), _ROWS.replace("Vulkan0", "Vulkan1")])
def test_malformed_native_planner_results_are_incomplete(stdout):
    with pytest.raises(context.ResidentContextEstimateError, match="incomplete"):
        context.parse_fit_print(stdout, "Vulkan0")


def test_native_probe_keeps_fixed_profile_and_inherits_protected_descriptor(runtime, monkeypatch, tmp_path):
    _, _, observer, _, _ = open_pilot(runtime, monkeypatch, reasoning_mode="direct", create=False, model_context=65536)
    observer._resident_options_available = True
    pins = {runtime.executable.with_name(name): digest for name, digest in observation._FIT_BINARIES}
    original = observation._fingerprint_file
    def fingerprint(path):
        return (pins[path], ()) if path in pins else original(path)

    monkeypatch.setattr(observation, "_fingerprint_file", fingerprint)
    monkeypatch.setattr(observer, "_listed_vulkan_device", lambda identifier: observer.vulkan_device)
    (tmp_path / "meminfo").write_text("MemAvailable: 41000000 kB\n")
    monkeypatch.setattr(observation, "_PROC_ROOT", tmp_path)
    probe = Mock(return_value=RuntimeProbeResult(0, _ROWS, "native diagnostics\n"))
    monkeypatch.setattr(observation, "_run_runtime_probe", probe)
    with runtime.artifact.open("rb") as model:
        fd = model.fileno()
        estimate = observer.estimate_resident_context(Path("/unused"), artifact_fd=fd)
        assert estimate.recommended_tokens == 65536
    args = probe.call_args.args[0]
    for flag, value in (("--fit", "off"), ("--fit-print", "on"), ("--model", f"/proc/self/fd/{fd}"),
                        ("--device", "Vulkan0"), ("--n-gpu-layers", "99"), ("--ctx-size", "65536"),
                        ("--parallel", "1"), ("--cache-type-k", "f16"), ("--cache-type-v", "f16")):
        assert args[args.index(flag) + 1] == value
    assert "--offline" in args and probe.call_args.kwargs["pass_fds"] == (fd,)
    runtime.popen.assert_not_called()
