import pytest

from futbol_ml.synthetic import synthetic_matches, synthetic_players


@pytest.fixture(scope="session")
def matches():
    return synthetic_matches(league_id=239, seasons=[2022, 2023, 2024])


@pytest.fixture(scope="session")
def players():
    return synthetic_players(league_id=239, seasons=[2022, 2023, 2024])
