"""tajweed_eval: recitation assessment on top of quran-muaalem.
Layers: text -> rules -> acoustic -> features -> judge -> eval; assess() runs them end to end."""
__version__ = "1.2.0"          # kept equal to pyproject.toml (test_version_sync)


def assess(*args, **kwargs):
    """See tajweed_eval.assessment.assess (imported lazily so `import tajweed_eval` stays light)."""
    from .assessment import assess as _assess
    return _assess(*args, **kwargs)


def assess_v1(*args, gender: str = "m", **kwargs) -> dict:
    """assess() then the frozen schema v1 items (no pre-flight; Service.handle() adds it)."""
    from .api_v1 import to_api_v1
    from .judge import MODES
    a = assess(*args, **kwargs)
    return to_api_v1(a, MODES[kwargs.get("mode") or "standard"], gender)
