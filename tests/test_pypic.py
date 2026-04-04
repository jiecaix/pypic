from __future__ import annotations

from typer.testing import CliRunner

from pypic.cli import app

runner = CliRunner()


def test_cli_info_renders_module_overview():
    result = runner.invoke(app, ["info"])
    assert result.exit_code == 0
    assert "pypic modules" in result.stdout
    assert "pypic.physics" in result.stdout


def test_cli_version_prints_a_value():
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip()
