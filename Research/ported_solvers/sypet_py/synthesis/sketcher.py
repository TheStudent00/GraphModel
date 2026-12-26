"""1-to-1 Python translation of `edu/utexas/sypet/synthesis/Sketcher.java` (commit 82cbf47)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..hunter_model import CustomMethod
from ..util.soot_util import SootUtil
from ..util.synth_util import SynthUtil
from .model.def_var import DefVar, DefVarFactory
from .model.hole import Hole, HoleFactory
from .model.statement import Statement, StmtFactory
from .model.tuples import Pair
from .model.variable import Variable, VariableFactory
from .sketch_solver import SketchSolver


class Sketcher:
    """Exact port of `edu.utexas.sypet.synthesis.Sketcher`."""

    def __init__(
        self,
        tps: List[str],
        vals: List[Pair[str, str]],
        ret: str,
        target_lang: str = "python",
        allow_unused_params: bool = False,
    ) -> None:
        self.stmts: List[Statement] = []
        self.templates: List[str] = list(tps)
        self.args: List[Pair[str, str]] = list(vals)
        self.retType: str = ret
        self.solver: Optional[SketchSolver] = None
        self.blocked: bool = False
        self.target_lang: str = target_lang
        self.allow_unused_params: bool = bool(allow_unused_params)

    def fillHoles(self) -> str:
        if self.blocked:
            return "UNSAT"
        assert self.solver is not None
        flag = self.solver.fillSketch()
        if flag:
            models = self.solver.getModel()
            for v in models:
                h = v.getHole()
                h.setVar(v.getVar())
            parts: List[str] = []
            for st in self.stmts:
                if st.isArg():
                    continue
                parts.append(st.toString())
            if not self.solver.blockLastSketch():
                self.blocked = True
            code = "".join(parts)
            return code.replace("$", ".") if self.target_lang == "java" else code
        return "UNSAT"

    def getRetStmt(self) -> str:
        for st in reversed(self.stmts):
            if st.getLhs() is not None and st.getRetType() == self.retType:
                if self.target_lang == "java":
                    return f"return {st.getLhs()};"
                return f"return {st.getLhs()}\n"
        return ""

    def getHolesNum(self) -> int:
        return sum(len(stmt.getArgHoles()) for stmt in self.stmts if stmt.getArgHoles() is not None)

    def initSketch(self) -> bool:
        from .sypet_service import SyPetService

        self.blocked = False
        hf = HoleFactory()
        vf = DefVarFactory()
        ff = VariableFactory()
        ff.reset()
        sf = StmtFactory(target_lang=self.target_lang)
        sf.setHf(hf)
        self.stmts = []

        # Existing arguments
        for p in self.args:
            src_type, src_var = p.val0, p.val1
            s1 = sf.getStmt("", src_type, [])
            s1.setArg(True)
            dv1 = vf.getDefVar(s1.getRetType())
            dv1.setName(src_var)
            s1.setLhs(dv1)
            self.stmts.append(s1)

        for meth_str in self.templates:
            if meth_str in SootUtil.llTransitions:
                trio = SootUtil.llTransitions[meth_str]
                s2 = sf.getStmt(meth_str, trio.val1, [trio.val0])
                s2.setStatic(False)
                s2.setClazz(trio.val0)
                s2.setSootMethod(meth_str)
                s2.setLhs(vf.getDefVar(s2.getRetType()))
                self.stmts.append(s2)
                continue

            if meth_str in SootUtil.BinTransitions:
                trio = SootUtil.BinTransitions[meth_str]
                src_b, tgt_b = trio.val0, trio.val1
                s2 = sf.getStmt(meth_str, tgt_b.getType(), [src_b.getType()])
                s2.setStatic(False)
                s2.setClazz(src_b.getType())
                s2.setSootMethod(meth_str)
                s2.setLhs(vf.getDefVar(s2.getRetType()))
                self.stmts.append(s2)
                continue

            if "_sdk" in meth_str or "_upper" in meth_str:
                st_pair = SyPetService.sdkTypes.get(meth_str)
                assert st_pair is not None, f"Missing sdkTypes entry for {meth_str}"
                s2 = sf.getStmt(meth_str, st_pair.val1, [st_pair.val0])
                s2.setStatic(False)
                s2.setClazz(st_pair.val0)
                s2.setSootMethod(meth_str)
                s2.setLhs(vf.getDefVar(s2.getRetType()))
                self.stmts.append(s2)
                continue

            if SootUtil.isHunterMethod(meth_str):
                hunter_meth = SootUtil.getHunterMethod(meth_str)
                assert hunter_meth is not None
                self._handle_hunter_method(hunter_meth, sf, vf)
                continue

            raise KeyError(f"Method signature not registered in SootUtil.hunterMap: {meth_str}")

        # Return statement
        ret_stmt = sf.getStmt("return", self.retType, [self.retType])
        self.stmts.append(ret_stmt)

        rows: List[Hole] = []
        cols: List[DefVar] = []
        is_arg_col: List[bool] = []
        vars_list: List[Variable] = []

        index_map: Dict[int, int] = {}
        for idx, st in enumerate(self.stmts):
            rows.extend(st.getArgHoles())
            for h in st.getArgHoles():
                index_map[id(h)] = idx
            lhs = st.getLhs()
            if lhs is not None:
                if lhs.getType() == "void" or st.getName() == "return":
                    continue
                cols.append(lhs)
                is_arg_col.append(st.isArg())
                index_map[id(lhs)] = idx

        cnt = 0
        variable_matrix: List[List[Optional[Variable]]] = [
            [None for _ in range(len(cols))] for _ in range(len(rows))
        ]

        for row, h in enumerate(rows):
            for col, dv in enumerate(cols):
                if SynthUtil.compatible(dv.getType(), h.getType()) and (
                    index_map[id(dv)] < index_map[id(h)]
                ):
                    v = ff.getVar(h, dv)
                    v.setPrimitive(dv.isPrimitive())
                    variable_matrix[row][col] = v
                    vars_list.append(v)
                    cnt += 1

        self.solver = SketchSolver(
            variable_matrix,
            vars_list,
            cnt,
            len(rows),
            len(cols),
            allow_unused_params=self.allow_unused_params,
            is_arg_col=is_arg_col,
        )
        return self.solver.createSketch()

    def _handle_hunter_method(
        self, meth: CustomMethod, sf: StmtFactory, vf: DefVarFactory
    ) -> None:
        name = meth.getName()
        decl_clazz = meth.getDeclaredClass()
        ret = meth.getRetType()

        if meth.isConstructor():
            name = f"new {decl_clazz}" if self.target_lang == "java" else decl_clazz
            ret = decl_clazz

        param_list: List[str] = []
        if (
            not meth.isStaticMethod()
            and not meth.isConstructor()
            and not meth.is_builtin_fn
            and not meth.is_module_fn
        ):
            if decl_clazz:
                param_list.append(decl_clazz)
        param_list.extend(meth.getParams())

        s2 = sf.getStmt(name, ret, param_list)
        s2.setStatic(meth.isStaticMethod())
        s2.setClazz(decl_clazz)
        s2.setSootMethod(meth.getSignature())
        s2.is_builtin_fn = meth.is_builtin_fn
        s2.is_module_fn = meth.is_module_fn
        s2.is_property = meth.is_property
        s2.is_operator = meth.is_operator
        s2.operator_template = meth.operator_template
        s2.is_constructor = meth.isConstructor()
        s2.py_call_target = meth.py_call_target
        s2.setLhs(vf.getDefVar(s2.getRetType()))
        self.stmts.append(s2)
