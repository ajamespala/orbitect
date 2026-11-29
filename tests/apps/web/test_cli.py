"""The orbitect-web command."""

import sys

import pytest

from orbitect.apps.web import cli


def test_help_describes_the_command(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        cli.main(["--help"])
    assert stop.value.code == 0
    out = capsys.readouterr().out
    assert "orbitect-web" in out and "--port" in out and "--host" in out


def test_serves_the_app_on_the_chosen_address(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import uvicorn

    served: dict = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **settings: served.update(app=app, **settings))
    assert cli.main(["--port", "8123"]) == 0
    # Local only unless asked otherwise.
    assert served["host"] == "127.0.0.1" and served["port"] == 8123
    assert served["app"].title == "Orbitect"
    assert "http://127.0.0.1:8123" in capsys.readouterr().out


def test_time_limit_reaches_the_app(monkeypatch: pytest.MonkeyPatch) -> None:
    import uvicorn

    from orbitect.apps.web import server

    limits: list[float] = []
    real = server.create_app
    monkeypatch.setattr(uvicorn, "run", lambda app, **settings: None)
    monkeypatch.setattr(
        server, "create_app", lambda **kw: limits.append(kw["time_limit_s"]) or real(**kw)
    )
    cli.main([])
    cli.main(["--time-limit", "30"])
    assert limits == [180.0, 30.0]


def test_missing_web_extra_is_explained(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # A None entry makes the import fail the way an uninstalled package does.
    monkeypatch.setitem(sys.modules, "uvicorn", None)
    assert cli.main([]) == 1
    assert 'pip install "orbitect[web]"' in capsys.readouterr().err
