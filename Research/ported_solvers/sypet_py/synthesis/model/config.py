"""1-to-1 Python translation of `edu/utexas/sypet/synthesis/model/Config.java` (commit 82cbf47)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List


@dataclass
class Config:
    """Exact port of `edu.utexas.sypet.synthesis.model.Config`."""

    blacklist: List[str] = field(default_factory=list)
    poly: List[str] = field(default_factory=list)
    buildinPkg: List[str] = field(default_factory=list)

    @classmethod
    def from_json_dict(cls, data: Dict[str, Any]) -> "Config":
        return cls(
            blacklist=list(data.get("blacklist", [])),
            poly=list(data.get("poly", [])),
            buildinPkg=list(data.get("buildinPkg", [])),
        )

    @classmethod
    def from_json_file(cls, path: str | Path) -> "Config":
        return cls.from_json_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def getBuildinPkg(self) -> List[str]:
        return self.buildinPkg

    def getBlacklist(self) -> List[str]:
        return self.blacklist

    def getPoly(self) -> List[str]:
        return self.poly
