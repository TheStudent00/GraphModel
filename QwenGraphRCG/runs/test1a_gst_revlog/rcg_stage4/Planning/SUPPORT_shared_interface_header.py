# Shared Interface Header
from __future__ import annotations

from dataclasses import dataclass
import difflib
import hashlib
from pathlib import Path
import struct
from typing import Any, Dict, List, Optional, Tuple, Union
import zlib
import dataclasses
import pathlib
import typing

# === FROZEN CO-NODE INTERFACE SIGNATURES ===

# REVLOG_MAGIC = b"GSTRVL\x01\x00"
# KIND_SNAPSHOT = 0
# KIND_DELTA = 1
# NULL_REV = -1
# MAX_DELTA_CHAIN = 4
# INDEX_ENTRY_STRUCT = ">iiiiII32s32s"
# class RevlogIntegrityError(ValueError): pass
# @dataclass(frozen=True) class DeltaOp: ...
# @dataclass(frozen=True) class RevRecord: ...
# compute_node_oid(raw_bytes: bytes, parent_oid: bytes = b"\x00" * 32, second_parent_oid: bytes = b"\x00" * 32) -> bytes
# encode_delta(base_bytes: bytes, target_bytes: bytes) -> bytes
# apply_delta(base_bytes: bytes, delta_bytes: bytes) -> bytes
# append_revision(records: List[RevRecord], raw_bytes: bytes, parent_rev: int = NULL_REV, second_parent_rev: int = NULL_REV) -> RevRecord
# checkout_revision(records: List[RevRecord], rev_id: int) -> bytes
# write_revlog(out_path: Union[Path, str], records: List[RevRecord]) -> Dict[str, Any]
# read_revlog(revlog_path: Union[Path, str]) -> List[RevRecord]
# verify_revlog(revlog_path: Union[Path, str]) -> Dict[str, Any]
# branch_diff_lines(records: List[RevRecord], rev_a: int, rev_b: int) -> Dict[str, Any]
