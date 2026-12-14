"""Rules or memory? Do small language models follow the rules they are given, or the ones they know?"""
from .games import (  # noqa: F401
    VARIANT_NAMES,
    Position,
    RuleSet,
    get_ruleset,
    register,
    rule_distance,
)

__all__ = ["VARIANT_NAMES", "Position", "RuleSet", "get_ruleset", "register", "rule_distance"]
__version__ = "0.1.0"
