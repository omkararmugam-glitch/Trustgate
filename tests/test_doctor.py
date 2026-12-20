"""trustgate doctor: offline preflight checks."""

from __future__ import annotations

from typer.testing import CliRunner

from trustgate import doctor
from trustgate.cli import app


def test_python_versions():
    assert doctor.check_python((3, 12)).status == doctor.OK
    assert doctor.check_python((3, 13)).status == doctor.OK
    assert doctor.check_python((3, 11)).status == doctor.WARN
    assert doctor.check_python((3, 10)).status == doctor.FAIL


def test_lock_pins_skip_false_markers(tmp_path):
    lock = tmp_path / "requirements.lock"
    lock.write_text(
        "# header\n"
        "packaging==1.0\n"
        'colorama==0.4.6; sys_platform == "nonexistent-os"\n'
        "not a requirement ===\n",
        encoding="utf-8",
    )
    assert doctor.lock_pins(lock) == {"packaging": "1.0"}


def test_packages_missing_and_different(tmp_path):
    lock = tmp_path / "requirements.lock"
    lock.write_text("definitely-not-installed-pkg==1.0\n", encoding="utf-8")
    assert doctor.check_packages(lock).status == doctor.WARN
    monkeypatch_core = doctor.CORE_MODULES
    try:
        doctor.CORE_MODULES = ("definitely_not_a_module",)
        assert doctor.check_packages(lock).status == doctor.FAIL
    finally:
        doctor.CORE_MODULES = monkeypatch_core
    lock.write_text("packaging==0.0.1\n", encoding="utf-8")
    c = doctor.check_packages(lock)
    assert c.status == doctor.WARN and "packaging" in c.detail


def test_keys_mock_vs_real(monkeypatch):
    config = {
        "provider": "p",
        "providers": {
            "p": {
                "kind": "openai_compatible",
                "api_key_env": "DOCTOR_TEST_KEY",
                "roles": {"target": {"model": "m"}},
            }
        },
    }
    monkeypatch.delenv("DOCTOR_TEST_KEY", raising=False)
    monkeypatch.delenv("TRUSTGATE_PROVIDER", raising=False)
    by_name = {c.name: c for c in doctor.check_keys(config, mock=True)}
    assert by_name["key:p"].status == doctor.INFO
    by_name = {c.name: c for c in doctor.check_keys(config, mock=False)}
    assert by_name["key:p"].status == doctor.FAIL
    monkeypatch.setenv("DOCTOR_TEST_KEY", "secret-value")
    checks = doctor.check_keys(config, mock=False)
    assert {c.name: c for c in checks}["key:p"].status == doctor.OK
    assert all("secret-value" not in c.detail for c in checks)


def test_data_and_results(tmp_path):
    assert doctor.check_data(tmp_path).status == doctor.FAIL
    assert doctor.check_data().status == doctor.OK
    assert doctor.check_results_dir(tmp_path / "out").status == doctor.OK


def test_cli_mock_passes():
    r = CliRunner().invoke(app, ["--mock", "doctor"])
    assert "TrustGate doctor" in r.output
    assert "Result:" in r.output
