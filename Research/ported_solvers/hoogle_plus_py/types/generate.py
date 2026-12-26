"""1-to-1 port of src/Types/Generate.hs (TyGuS/hoogle_plus commit 225a1d0)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Union


@dataclass
class LocalOpts:
    files: List[str] = field(default_factory=lambda: ["working/newbase.txt"])


@dataclass
class HackageOpts:
    packages: List[str] = field(default_factory=list)


PackageFetchOpts = Union[LocalOpts, HackageOpts]

DEFAULT_ENV_PATH = "data/env.db"


@dataclass
class GenerationOpts:
    instantiation_depth: int = 0
    enable_hof: bool = True
    pkg_fetch_opts: PackageFetchOpts = field(default_factory=LocalOpts)
    modules: List[str] = field(default_factory=list)
    env_path: str = DEFAULT_ENV_PATH
    ho_path: str = "ho.txt"


def default_generation_opts() -> GenerationOpts:
    return GenerationOpts()
