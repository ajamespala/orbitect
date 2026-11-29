"""The viewer's files: everything the page asks for is there and is served."""

import re
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from orbitect.apps.web.server import STATIC_DIR, create_app

from stub_solver import StubSolver

IMPORT = re.compile(r"""(?:from|import)\s+["\'](\.{1,2}/[^"\']+)["\']""")
ASSET = re.compile(r'''(?:src|href)="([^"#:]+)"''')

OURS = sorted(p for p in STATIC_DIR.rglob("*.js") if "vendor" not in p.parts)
VENDORED = sorted((STATIC_DIR / "vendor").rglob("*.js"))


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    with TestClient(create_app(solver=StubSolver(None))) as client:  # type: ignore[arg-type]
        yield client


def served(path: Path) -> str:
    return "/" + path.relative_to(STATIC_DIR).as_posix()


def test_page_assets_exist_and_are_served(client: TestClient) -> None:
    page = (STATIC_DIR / "index.html").read_text()
    assets = ASSET.findall(page)
    assert "css/style.css" in assets and "js/main.js" in assets
    for asset in assets:
        assert (STATIC_DIR / asset).is_file(), asset
        assert client.get("/" + asset).status_code == 200, asset


@pytest.mark.parametrize("module", OURS + VENDORED, ids=lambda p: p.name)
def test_every_relative_import_resolves(module: Path) -> None:
    for target in IMPORT.findall(module.read_text()):
        assert (module.parent / target).resolve().is_file(), f"{module.name} imports {target}"


def test_modules_are_served_as_javascript(client: TestClient) -> None:
    assert len(OURS) >= 6
    for module in OURS + VENDORED:
        response = client.get(served(module))
        assert response.status_code == 200, module
        # Browsers refuse to run a module served with any other type.
        assert "javascript" in response.headers["content-type"], module


def test_three_is_mapped_to_the_vendored_copy(client: TestClient) -> None:
    page = (STATIC_DIR / "index.html").read_text()
    mapped = re.search(r'"three":\s*"\./([^"]+)"', page)
    assert mapped and (STATIC_DIR / mapped.group(1)).is_file()
    # Its license travels with it.
    license_text = (STATIC_DIR / "vendor/three/LICENSE").read_text()
    assert license_text.startswith("The MIT License")
    # No script or style comes from another site.
    assert not re.search(r'(?:src|href)="https?://', page)
    for module in OURS:
        assert not re.search(r'from\s+["\']https?://', module.read_text()), module
