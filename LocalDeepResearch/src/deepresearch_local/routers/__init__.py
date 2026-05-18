"""
Роутеры (условные переходы) для Deep Researcher.
"""

from .route_after_reflection import route_after_reflection
from .check_completion import check_completion

__all__ = [
    "route_after_reflection",
    "check_completion",
]
