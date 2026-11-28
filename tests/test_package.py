import orbitect


def test_version_is_exposed() -> None:
    assert isinstance(orbitect.__version__, str)
    assert orbitect.__version__
