"""Root conftest.py with Hypothesis profiles."""

from hypothesis import settings, HealthCheck

# Default profile: 100 examples per property test
settings.register_profile(
    "default",
    max_examples=100,
    suppress_health_check=[HealthCheck.too_slow],
    deadline=None,
)

# CI profile: 200 examples per property test for more thorough testing
settings.register_profile(
    "ci",
    max_examples=200,
    suppress_health_check=[HealthCheck.too_slow],
    deadline=None,
)

# Load default profile
settings.load_profile("default")
