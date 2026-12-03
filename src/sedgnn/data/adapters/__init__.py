"""Source adapters. Importing this module registers every available adapter."""

from .base import available_adapters, get_adapter, register_adapter  # noqa: F401
from . import synthetic_adapter  # noqa: F401  (registers "synthetic_fixture")
from . import pdbbind  # noqa: F401            (registers "pdbbind")

__all__ = ["available_adapters", "get_adapter", "register_adapter"]
