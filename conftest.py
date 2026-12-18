"""Registers the --tier option. It must live at the rootdir: pytest parses command-line options before it loads
conftests below the rootdir, so an option added only in tajweed_eval/eval/conftest.py is "unrecognized" when pytest
runs on its testpaths with no path argument. The tier logic itself is in tajweed_eval/eval/conftest.py."""


def pytest_addoption(parser):
    parser.addoption("--tier", choices=("fast", "slow", "all"), default=None,
                     help="test tier: fast (local default) | slow | all (Colab default); env QIRAATI_TEST_TIER")
