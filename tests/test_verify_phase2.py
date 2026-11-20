"""The Phase 2 verification script (plan Section 8) on a small subset; the full run is `python -m kvroofline.dse.verify_phase2`."""

from kvroofline.dse import verify_phase2 as v


def test_limiting_cases_and_parameters_pass():
    for check in v.limiting_cases() + v.parameter_checks():
        assert check.passed, (check.name, check.detail)


def test_transcription_independent_and_collapse_pass_on_a_small_model():
    checks = v.transcription(["Llama-3.2-1B"]) + v.independent(["Llama-3.2-1B"]) + v.collapse(["Llama-3.2-1B"])[0]
    for check in checks:
        assert check.passed, (check.name, check.detail)


def test_report_returns_status_one_only_with_check(monkeypatch):
    failing = [v.Check("x", "always fails", False, "")]
    monkeypatch.setattr(v, "limiting_cases", lambda: failing)
    for name in ("parameter_checks",):
        monkeypatch.setattr(v, name, lambda: [])
    for name in ("transcription", "independent"):
        monkeypatch.setattr(v, name, lambda models: [])
    for name in ("collapse", "switch_points"):
        monkeypatch.setattr(v, name, lambda models: ([], []))
    assert v.main(["--models", "Llama-3.2-1B"]) == 0
    assert v.main(["--models", "Llama-3.2-1B", "--check"]) == 1
