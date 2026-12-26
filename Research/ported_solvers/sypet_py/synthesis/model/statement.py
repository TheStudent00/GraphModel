"""1-to-1 Python translation of:
  - `edu/utexas/sypet/synthesis/model/Statement.java` (commit 82cbf47)
  - `edu/utexas/sypet/synthesis/model/StatementHyper.java` (commit 82cbf47)
  - `edu/utexas/sypet/synthesis/model/StmtFactory.java` (commit 82cbf47)

Supports both `target_lang="python"` (emitting executable Python statements for Python API synthesis)
and `target_lang="java"` (preserving exact upstream Java statement emission for 1:1 parity tests).
"""

from __future__ import annotations

from typing import Dict, List, Optional

from .def_var import DefVar
from .hole import Hole, HoleFactory


class Statement:
    """Exact port of `edu.utexas.sypet.synthesis.model.Statement` with Python + Java codegen."""

    _cnt: int = 1

    _JAVA_LL_TEMPLATE = (
        "@tgt @lhs = null;"
        "if(@arg != null) {"
        "@src cp@cnt = @arg;"
        "@tgt current@cnt = new @tgt(@arg.@val);"
        "@tgt previous@cnt = current@cnt;"
        "@lhs = current@cnt;"
        "while (cp@cnt != null) {"
        "cp@cnt = cp@cnt.@next1;"
        "if (cp@cnt != null) {current@cnt = new @tgt(cp@cnt.@val); previous@cnt.@next2 = current@cnt; previous@cnt = current@cnt;}"
        "else previous@cnt.@next2 = null;"
        "}}"
    )

    _JAVA_BIN_TEMPLATE = (
        "@tgtBin @lhs = null;"
        "if (@arg != null) {"
        "java.util.HashMap<@srcBin, @tgtBin> nodes = new java.util.HashMap<>();"
        "java.util.Queue<@srcBin> working = new java.util.LinkedList<>();"
        "working.add(@arg);"
        "while (!working.isEmpty()){"
        "@srcBin top = working.remove();"
        "@tgtBin bt = new @tgtBin(top.@srcId);"
        "nodes.put(top, bt);"
        "if (top.@srcLeft != null)"
        "working.add(top.@srcLeft);"
        "if (top.@srcRight != null)"
        "working.add(top.@srcRight);"
        "}"
        "for (@srcBin node : nodes.keySet()){"
        "@tgtBin bt = nodes.get(node);"
        "bt.@tgtLeft = nodes.get(node.@srcLeft);"
        "bt.@tgtRight = nodes.get(node.@srcRight);"
        "}"
        "@lhs = nodes.get(@arg);"
        "}"
    )

    def __init__(
        self,
        id_: int,
        name: str,
        ret_type: str,
        arg_types: List[str],
        arg_holes: List[Hole],
        target_lang: str = "python",
    ) -> None:
        self._id: int = id_
        self._name: str = name
        self._is_static: bool = False
        self._ret_type: str = ret_type
        self._arg_holes: List[Hole] = list(arg_holes)
        self._arg_types: List[str] = list(arg_types)
        self._lhs: Optional[DefVar] = None
        self._clazz: str = ""
        self._meth: str = ""
        self._is_arg: bool = False
        self._target_lang: str = target_lang
        # Python-specific binding flags (for module functions, builtins, properties, operators)
        self.is_builtin_fn: bool = False
        self.is_module_fn: bool = False
        self.is_property: bool = False
        self.is_operator: bool = False
        self.operator_template: str = ""
        self.is_constructor: bool = False
        self.py_call_target: str = ""

    def getId(self) -> int:
        return self._id

    def setId(self, id_: int) -> None:
        self._id = id_

    def getName(self) -> str:
        return self._name

    def setName(self, name: str) -> None:
        self._name = name

    def isStatic(self) -> bool:
        return self._is_static

    def setStatic(self, is_static: bool) -> None:
        self._is_static = bool(is_static)

    def getRetType(self) -> str:
        return self._ret_type

    def setRetType(self, ret_type: str) -> None:
        self._ret_type = ret_type

    def getArgHoles(self) -> List[Hole]:
        return self._arg_holes

    def setArgHoles(self, arg_holes: List[Hole]) -> None:
        self._arg_holes = list(arg_holes)

    def getArgTypes(self) -> List[str]:
        return self._arg_types

    def setArgTypes(self, arg_types: List[str]) -> None:
        self._arg_types = list(arg_types)

    def getLhs(self) -> Optional[DefVar]:
        return self._lhs

    def setLhs(self, lhs: Optional[DefVar]) -> None:
        self._lhs = lhs

    def setClazz(self, clazz: str) -> None:
        self._clazz = clazz

    def getClazz(self) -> str:
        return self._clazz

    def setSootMethod(self, m: str) -> None:
        self._meth = m

    def getMethod(self) -> str:
        return self._meth

    def isArg(self) -> bool:
        return self._is_arg

    def setArg(self, is_arg: bool) -> None:
        self._is_arg = bool(is_arg)

    def to_java_string(self) -> str:
        from ...util.soot_util import SootUtil

        if self._name in SootUtil.llTransitions:
            trio = SootUtil.llTransitions[self._name]
            assert len(self._arg_holes) == 1
            snippet = (
                self._JAVA_LL_TEMPLATE.replace("@src", trio.val0)
                .replace("@tgt", trio.val1)
                .replace("@val", trio.val4)
                .replace("@lhs", self._lhs.getName() if self._lhs else "")
                .replace("@arg", str(self._arg_holes[0].getVar()))
                .replace("@next1", trio.val2)
                .replace("@next2", trio.val3)
                .replace("@cnt", str(Statement._cnt))
            )
            Statement._cnt += 1
            return snippet

        if self._name in SootUtil.BinTransitions:
            trio = SootUtil.BinTransitions[self._name]
            src_bin, tgt_bin = trio.val0, trio.val1
            assert len(self._arg_holes) == 1
            return (
                self._JAVA_BIN_TEMPLATE.replace("@srcBin", src_bin.getType())
                .replace("@tgtBin", tgt_bin.getType())
                .replace("@srcId", src_bin.getId())
                .replace("@lhs", self._lhs.getName() if self._lhs else "")
                .replace("@arg", str(self._arg_holes[0].getVar()))
                .replace("@srcLeft", src_bin.getLeft())
                .replace("@srcRight", src_bin.getRight())
                .replace("@tgtLeft", tgt_bin.getLeft())
                .replace("@tgtRight", tgt_bin.getRight())
            )

        if "_sdk" in self._name:
            snippet = self._name.split("_sdk")[0].replace("?", str(self._arg_holes[0].getVar()))
            return f"{self._ret_type} {self._lhs.getName() if self._lhs else ''} = {snippet};"

        if "_upper" in self._name:
            snippet = str(self._arg_holes[0].getVar())
            return f"{self._ret_type} {self._lhs.getName() if self._lhs else ''} = {snippet};"

        if self._name == "return":
            assert len(self._arg_holes) == 1
            return f"return {self._arg_holes[0].getVar()};"

        prefix = ""
        if self._ret_type != "void":
            if self._name == "":
                return f"{self._ret_type} {self._lhs};"
            prefix = f"{self._ret_type} {self._lhs} = "

        if self._name.startswith("new "):
            args_str = ",".join(str(h.getVar()) for h in self._arg_holes)
            return f"{prefix}{self._name}({args_str});"

        if self._name.startswith("("):
            assert len(self._arg_holes) == 1
            return f"{prefix}{self._name}{self._arg_holes[0].getVar()};"

        if self._is_static:
            args_str = ",".join(str(h.getVar()) for h in self._arg_holes)
            return f"{prefix}{self._clazz}.{self._name}({args_str});"

        if len(self._arg_holes) == 0:
            return f"{prefix}{self._name}();"
        recv = str(self._arg_holes[0].getVar())
        rest = ",".join(str(h.getVar()) for h in self._arg_holes[1:])
        return f"{prefix}{recv}.{self._name}({rest});"

    def to_python_string(self) -> str:
        from ...util.soot_util import SootUtil

        if self._name in SootUtil.llTransitions:
            trio = SootUtil.llTransitions[self._name]
            assert len(self._arg_holes) == 1
            lhs = self._lhs.getName() if self._lhs else "_ll"
            arg = str(self._arg_holes[0].getVar())
            c = Statement._cnt
            Statement._cnt += 1
            lines = [
                f"{lhs} = None",
                f"if {arg} is not None:",
                f"    cp{c} = {arg}",
                f"    current{c} = {trio.val1}({arg}.{trio.val4})",
                f"    previous{c} = current{c}",
                f"    {lhs} = current{c}",
                f"    while cp{c} is not None:",
                f"        cp{c} = cp{c}.{trio.val2}",
                f"        if cp{c} is not None:",
                f"            current{c} = {trio.val1}(cp{c}.{trio.val4})",
                f"            previous{c}.{trio.val3} = current{c}",
                f"            previous{c} = current{c}",
                f"        else:",
                f"            previous{c}.{trio.val3} = None",
            ]
            return "\n".join(lines) + "\n"

        if self._name in SootUtil.BinTransitions:
            trio = SootUtil.BinTransitions[self._name]
            src_bin, tgt_bin = trio.val0, trio.val1
            assert len(self._arg_holes) == 1
            lhs = self._lhs.getName() if self._lhs else "_bin"
            arg = str(self._arg_holes[0].getVar())
            lines = [
                f"{lhs} = None",
                f"if {arg} is not None:",
                f"    _nodes = {{}}",
                f"    _working = [{arg}]",
                f"    while _working:",
                f"        _top = _working.pop(0)",
                f"        _bt = {tgt_bin.getType()}(_top.{src_bin.getId()})",
                f"        _nodes[_top] = _bt",
                f"        if _top.{src_bin.getLeft()} is not None:",
                f"            _working.append(_top.{src_bin.getLeft()})",
                f"        if _top.{src_bin.getRight()} is not None:",
                f"            _working.append(_top.{src_bin.getRight()})",
                f"    for _node, _bt in _nodes.items():",
                f"        _bt.{tgt_bin.getLeft()} = _nodes.get(_node.{src_bin.getLeft()})",
                f"        _bt.{tgt_bin.getRight()} = _nodes.get(_node.{src_bin.getRight()})",
                f"    {lhs} = _nodes[{arg}]",
            ]
            return "\n".join(lines) + "\n"

        if "_sdk" in self._name:
            expr = self._name.split("_sdk")[0].replace("?", str(self._arg_holes[0].getVar()))
            return f"{self._lhs.getName() if self._lhs else '_sdk'} = {expr}\n"

        if "_upper" in self._name:
            expr = str(self._arg_holes[0].getVar())
            return f"{self._lhs.getName() if self._lhs else '_up'} = {expr}\n"

        if self._name == "return":
            assert len(self._arg_holes) == 1
            return f"return {self._arg_holes[0].getVar()}\n"

        lhs_prefix = f"{self._lhs.getName()} = " if (self._ret_type != "void" and self._lhs is not None) else ""
        if self._name == "":
            return ""

        arg_names = [str(h.getVar()) for h in self._arg_holes]

        if self.is_operator and self.operator_template:
            expr = self.operator_template.format(*arg_names) if arg_names else self.operator_template
            return f"{lhs_prefix}{expr}\n"

        if self.is_property and len(arg_names) == 1:
            return f"{lhs_prefix}{arg_names[0]}.{self._name}\n"

        if self.is_constructor or self._name.startswith("new "):
            cls_name = self.py_call_target or (
                self._name[4:] if self._name.startswith("new ") else self._clazz
            )
            args_str = ", ".join(arg_names)
            return f"{lhs_prefix}{cls_name}({args_str})\n"

        if self.is_builtin_fn:
            args_str = ", ".join(arg_names)
            return f"{lhs_prefix}{self._name}({args_str})\n"

        if self.is_module_fn or self._is_static:
            args_str = ", ".join(arg_names)
            target = self.py_call_target or self._clazz
            if target:
                return f"{lhs_prefix}{target}.{self._name}({args_str})\n"
            return f"{lhs_prefix}{self._name}({args_str})\n"

        if len(arg_names) == 0:
            return f"{lhs_prefix}{self._name}()\n"
        recv = arg_names[0]
        rest = ", ".join(arg_names[1:])
        return f"{lhs_prefix}{recv}.{self._name}({rest})\n"

    def toString(self) -> str:
        if self._target_lang == "java":
            return self.to_java_string()
        return self.to_python_string()

    def __str__(self) -> str:
        return self.toString()


class StatementHyper:
    """Exact port of `edu.utexas.sypet.synthesis.model.StatementHyper`."""

    def __init__(
        self,
        name: str,
        ret_type: str,
        arg_types: List[str],
        arg_holes: List[str],
        target_lang: str = "python",
    ) -> None:
        self._name: str = name
        self._is_static: bool = False
        self._ret_type: str = ret_type
        self._arg_holes: List[str] = list(arg_holes)
        self._arg_types: List[str] = list(arg_types)
        self._lhs: Optional[DefVar] = None
        self._clazz: str = ""
        self._is_arg: bool = False
        self._target_lang: str = target_lang

    def getName(self) -> str:
        return self._name

    def setName(self, name: str) -> None:
        self._name = name

    def isStatic(self) -> bool:
        return self._is_static

    def setStatic(self, is_static: bool) -> None:
        self._is_static = bool(is_static)

    def getRetType(self) -> str:
        return self._ret_type

    def setRetType(self, ret_type: str) -> None:
        self._ret_type = ret_type

    def getArgHoles(self) -> List[str]:
        return self._arg_holes

    def setArgHoles(self, arg_holes: List[str]) -> None:
        self._arg_holes = list(arg_holes)

    def getArgTypes(self) -> List[str]:
        return self._arg_types

    def setArgTypes(self, arg_types: List[str]) -> None:
        self._arg_types = list(arg_types)

    def getLhs(self) -> Optional[DefVar]:
        return self._lhs

    def setLhs(self, lhs: Optional[DefVar]) -> None:
        self._lhs = lhs

    def setClazz(self, clazz: str) -> None:
        self._clazz = clazz

    def isArg(self) -> bool:
        return self._is_arg

    def setArg(self, is_arg: bool) -> None:
        self._is_arg = bool(is_arg)

    def toString(self) -> str:
        if self._target_lang == "python":
            if "_sdk" in self._name:
                expr = self._name.split("_sdk")[0].replace("?", self._arg_holes[0])
                return f"{self._lhs.getName() if self._lhs else '_sdk'} = {expr}\n"
            if "_upper" in self._name or "dummy#" in self._name:
                return f"{self._lhs.getName() if self._lhs else '_v'} = {self._arg_holes[0]}\n"
            if self._name == "return":
                return f"return {self._arg_holes[0]}\n"
            lhs_prefix = f"{self._lhs.getName()} = " if (self._ret_type != "void" and self._lhs) else ""
            if self._name == "":
                return ""
            if self._name.startswith("new "):
                return f"{lhs_prefix}{self._name[4:]}({', '.join(self._arg_holes)})\n"
            if self._is_static:
                return f"{lhs_prefix}{self._clazz}.{self._name}({', '.join(self._arg_holes)})\n"
            if not self._arg_holes:
                return f"{lhs_prefix}{self._name}()\n"
            line = f"{lhs_prefix}{self._arg_holes[0]}.{self._name}({', '.join(self._arg_holes[1:])})\n"
            if self._ret_type == "void" and self._arg_holes and self._lhs:
                line += f"{self._lhs.getName()} = {self._arg_holes[0]}\n"
            return line

        # Java upstream fidelity
        if "_sdk" in self._name:
            snippet = self._name.split("_sdk")[0].replace("?", self._arg_holes[0])
            return f"{self._ret_type} {self._lhs.getName() if self._lhs else ''} = {snippet};"
        if "_upper" in self._name or "dummy#" in self._name:
            return f"{self._ret_type} {self._lhs.getName() if self._lhs else ''} = {self._arg_holes[0]};"
        if self._name == "return":
            return f"return {self._arg_holes[0]};"
        prefix = ""
        if self._ret_type != "void":
            if self._name == "":
                return f"{self._ret_type} {self._lhs};"
            prefix = f"{self._ret_type} {self._lhs} = "
        if self._name.startswith("new "):
            return f"{prefix}{self._name}({','.join(self._arg_holes)});"
        if self._is_static:
            return f"{prefix}{self._clazz}.{self._name}({','.join(self._arg_holes)});"
        if not self._arg_holes:
            return f"{prefix}{self._name}();"
        out = f"{prefix}{self._arg_holes[0]}.{self._name}({','.join(self._arg_holes[1:])});"
        if self._ret_type == "void" and self._arg_holes:
            out += f"{self._arg_types[0]} {self._lhs} = {self._arg_holes[0]};"
        return out

    def __str__(self) -> str:
        return self.toString()


class StmtFactory:
    """Exact port of `edu.utexas.sypet.synthesis.model.StmtFactory`."""

    _counter: int = 0

    def __init__(self, target_lang: str = "python") -> None:
        self._hf: Optional[HoleFactory] = None
        self._stmts: Dict[int, Statement] = {}
        self._target_lang: str = target_lang

    def setHf(self, hf: HoleFactory) -> None:
        self._hf = hf

    def getStmt(self, name: str, ret_type: str, args: List[str]) -> Statement:
        assert self._hf is not None, "HoleFactory must be set before getStmt()"
        StmtFactory._counter += 1
        id_ = StmtFactory._counter
        holes = [self._hf.getHole(arg) for arg in args]
        stmt = Statement(id_, name, ret_type, args, holes, target_lang=self._target_lang)
        self._stmts[id_] = stmt
        return stmt

    def getStmtById(self, id_: int) -> Optional[Statement]:
        return self._stmts.get(id_)

    @classmethod
    def reset(cls) -> None:
        cls._counter = 0
