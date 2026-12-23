from importlib.metadata import version

import stratifi


def test_package_is_installed():
    assert stratifi.__doc__
    assert version("stratifi")
