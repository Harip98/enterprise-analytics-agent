"""CLI and evaluation acceptance tests with real framework execution, no providers."""

import json
import sys

import pytest

from analytics_agent.cli import main
from analytics_agent.evaluation import run_evaluation
from analytics_agent.settings import Settings


def invoke(monkeypatch, capsys, *args):
    monkeypatch.setattr(sys, "argv", ["analytics-agent", *args])
    main()
    return capsys.readouterr().out


def test_cli_data_commands_and_seed_acknowledgement(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("EAA_ORDER_COUNT", "20")
    monkeypatch.setenv("EAA_ADMIN_DATABASE_URL", f"sqlite:///{(tmp_path / 'db.sqlite').as_posix()}")
    assert json.loads(invoke(monkeypatch, capsys, "preview"))["orders"] == 20
    invoke(monkeypatch, capsys, "init-db")
    with pytest.raises(SystemExit):
        invoke(monkeypatch, capsys, "seed")
    assert (
        json.loads(invoke(monkeypatch, capsys, "seed", "--replace-synthetic-data"))["orders"] == 20
    )


@pytest.mark.parametrize("mode", ["agent", "workflow"])
def test_cli_fixture_demo(mode, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("EAA_ORDER_COUNT", "20")
    monkeypatch.setenv("EAA_CHECKPOINT_PATH", str(tmp_path / "state.sqlite"))
    output = json.loads(
        invoke(
            monkeypatch,
            capsys,
            "ask",
            "--mode",
            mode,
            "--question",
            "Count orders",
            "--fixture-script",
            "demos/sql.json",
        )
    )
    response = output.get("response", output)
    assert response["status"] == "completed"
    assert response["evidence"][0]["data"]["rows"]
    with pytest.raises(SystemExit):
        invoke(monkeypatch, capsys, "ask", "--question", "")


@pytest.mark.parametrize("mode", ["agent", "workflow", "components"])
def test_full_offline_evaluation_reports_actual_denominators(mode, tmp_path):
    summary = run_evaluation(Settings(_env_file=None), tmp_path / mode, mode=mode)
    assert summary["inference"] == "scripted_fixture"
    assert summary["cases"] == (30 if mode == "components" else 60)
    assert summary["sql_correctness"]["value"] == 1
    assert (tmp_path / mode / "report.md").exists()
    assert summary["tokens"] is None
    assert summary["retrieval_recall_at_4"]["denominator"] > 0


def test_live_evaluation_is_explicit_opt_in(tmp_path):
    with pytest.raises(ValueError):
        run_evaluation(Settings(_env_file=None), tmp_path, live=True)


def test_cli_live_evaluation_explains_disabled_inference(monkeypatch, capsys):
    monkeypatch.setenv("EAA_ENABLE_INFERENCE", "false")
    monkeypatch.setattr(sys, "argv", ["analytics-agent", "evaluate", "--live", "--postgres"])
    with pytest.raises(SystemExit):
        main()
    assert "Set EAA_ENABLE_INFERENCE=true" in capsys.readouterr().err
