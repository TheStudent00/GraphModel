"""1-to-1 Python translation of `edu/utexas/sypet/util/SynthUtil.java` (commit 82cbf47)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, List

from ..hunter_model import DbItem
from ..synthesis.model.tuples import Pair


class SynthUtil:
    """Exact port of `edu.utexas.sypet.util.SynthUtil` extended for Python builtin/subtype compatibility."""

    CONTAINERS: List[str] = [
        "List",
        "Set",
        "Map",
        "Vector",
        "java.util.Vector",
        "java.util.Set",
        "java.util.List",
        "java.util.Map",
        "list",
        "set",
        "dict",
        "tuple",
        "frozenset",
    ]

    buildinTypes: List[str] = [
        "int",
        "short",
        "char",
        "long",
        "double",
        "float",
        "bool",
        "str",
        "bytes",
        "String",
        "List",
        "Map",
        "Set",
        "Vector",
        "int[][]",
        "list",
        "dict",
        "set",
        "tuple",
    ]

    numericType: List[str] = ["byte", "int", "short", "char", "long", "float", "double", "bool"]

    @staticmethod
    def getCallee(item: DbItem) -> str:
        clz_name = item.getClassName()
        meth = item.getName()
        if item.isStatic():
            return f"{clz_name}.{meth}"
        return f"new {clz_name}().{meth}"

    @staticmethod
    def readFile(path: str, encoding: str = "utf-8") -> str:
        return Path(path).read_text(encoding=encoding)

    @staticmethod
    def unpackCompositeType(type_str: str) -> List[str]:
        out: List[str] = []
        # Support both Java `List<T>` and Python `list[T]`
        norm = type_str.replace("[", "<").replace("]", ">") if ("[" in type_str and "[]" not in type_str) else type_str
        for s in norm.split("<"):
            if not SynthUtil.isContainer(s):
                end = s.find(">")
                if end != -1:
                    s = s[:end]
                s = SynthUtil.unbox(s)
                if "[]" in s:
                    for _ in re.finditer(r"\[\]", s):
                        out.append("Array")
                    s = s.replace("[]", "")
                out.append(s)
                break
            out.append(s)
        return out

    @staticmethod
    def isContainer(s: str) -> bool:
        return s in SynthUtil.CONTAINERS

    @staticmethod
    def appendAddAll(s: str) -> bool:
        if "Point" in s:
            return False
        return any(k in s for k in ("List", "Set", "Vector", "list", "set"))

    @staticmethod
    def getNewStmt(type_str: str, elem: str) -> str:
        s = "N/A"
        if type_str in ("List", "java.util.List"):
            s = f"new java.util.ArrayList<{elem}>();"
        elif type_str in ("Set", "java.util.Set"):
            s = f"new java.util.HashSet<{elem}>();"
        elif type_str in ("Vector", "java.util.Vector"):
            s = f"new java.util.Vector<{elem}>();"
        elif type_str == "Array":
            s = f"new {elem}[100];"
        elif type_str == "list":
            return "[]"
        elif type_str == "set":
            return "set()"
        elif type_str == "dict":
            return "{}"

        if type_str != "Array":
            for prim, boxed in (
                ("int", "Integer"),
                ("double", "Double"),
                ("long", "Long"),
                ("char", "Char"),
                ("short", "Short"),
                ("float", "Float"),
                ("byte", "Byte"),
            ):
                s = s.replace(prim, boxed)
        return s

    @staticmethod
    def box(s: str) -> str:
        if s.endswith(">"):
            for prim, boxed in (
                ("int", "Integer"),
                ("double", "Double"),
                ("long", "Long"),
                ("char", "Char"),
                ("short", "Short"),
                ("float", "Float"),
                ("byte", "Byte"),
            ):
                s = s.replace(prim, boxed)
        return s

    @staticmethod
    def compatible(s1: str, s2: str) -> bool:
        if s1 == s2:
            return True
        if s2 in ("Any", "object", "java.lang.Object"):
            return True
        if s1 == "int" and s2 in ("double", "float"):
            return True
        if s1 == "bool" and s2 in ("int", "float"):
            return True
        return False

    @staticmethod
    def equal(x: Any, y: Any) -> bool:
        return (y is None) if x is None else (x == y)

    @staticmethod
    def actualType(s: str) -> str:
        if s.startswith(("List", "Set", "Vector")):
            s = (
                s.replace("List", "java.util.List")
                .replace("Set", "java.util.Set")
                .replace("Vector", "java.util.Vector")
            )
        if "Point" not in s and "String" not in s:
            s = re.sub(r"<[^>]*>", "", s)
        return s

    @staticmethod
    def isBuildin(t: str) -> bool:
        return (t in SynthUtil.buildinTypes) or (t in SynthUtil.CONTAINERS)

    @staticmethod
    def isNum(t: str) -> bool:
        return t in SynthUtil.numericType

    @staticmethod
    def getDefaultVal(type_str: str, value: bool) -> str:
        if type_str in SynthUtil.numericType:
            return "0"
        if type_str in ("String", "str"):
            return '""'
        if type_str in ("boolean", "bool"):
            return "True" if value else "False"
        if type_str in SynthUtil.CONTAINERS:
            return "None"
        return "None"

    @staticmethod
    def unbox(s: str) -> str:
        return (
            s.replace("java.lang.String", "String")
            .replace("java.lang.Integer", "int")
            .replace("java.lang.Double", "double")
            .replace("java.lang.Long", "long")
            .replace("java.lang.Char", "char")
            .replace("java.lang.Short", "short")
            .replace("java.lang.Float", "float")
            .replace("java.lang.Byte", "byte")
        )

    @staticmethod
    def delPrefix(s: str) -> str:
        prefix = "java.util."
        if s.startswith(prefix) and not SynthUtil.isContainer(s):
            return s[len(prefix) :]
        return s

    @staticmethod
    def getLenOp(s: str) -> str:
        return ".length" if "[]" in s else ".size()"

    @staticmethod
    def genContainerType(out: str, inner: str) -> str:
        return f"{inner}[]" if out == "Array" else f"{out}<{inner}>"

    @staticmethod
    def decompose(stmt: str) -> Pair[str, str]:
        if ";" not in stmt and "\nreturn " not in stmt and not stmt.startswith("return "):
            st = stmt if stmt == "UNSAT" else ""
            return Pair(st, stmt)
        assert "return" in stmt
        parts = stmt.split("return", 1)
        s1 = parts[0]
        s2 = parts[1]
        ret_var = re.sub(r"[\s;]", "", s2)
        return Pair(s1, ret_var)

    @staticmethod
    def customType(s1: str, s2: str) -> bool:
        return (not SynthUtil.isBuildin(s1)) or (not SynthUtil.isBuildin(s2))
