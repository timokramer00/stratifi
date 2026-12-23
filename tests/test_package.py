from importlib.metadata import version

import strategy_validator


def test_package_is_installed():
    assert strategy_validator.__doc__
    assert version("strategy-validator")
