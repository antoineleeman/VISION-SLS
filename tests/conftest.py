import pytest


def pytest_addoption(parser):
    parser.addoption("--update-golden", action="store_true", help="overwrite the stored plans with new ones")


@pytest.fixture
def update_golden(request):
    return request.config.getoption("--update-golden")
