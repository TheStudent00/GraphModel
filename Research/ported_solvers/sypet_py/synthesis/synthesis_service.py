"""1-to-1 Python translation of `edu/utexas/sypet/synthesis/SynthesisService.java` (409 lines, commit 82cbf47)."""

from __future__ import annotations

import logging
from typing import Optional

from ..sypet_env import SypetEnv
from ..util.synth_util import SynthUtil
from .model.def_var import DefVarFactory
from .model.jgraph import JGraph
from .model.tuples import Pair
from .sypet_service import SyPetService

LOG = logging.getLogger(__name__)


class SynthesisService:
    """Exact port of `edu.utexas.sypet.synthesis.SynthesisService`."""

    INVALID: str = "N/A"

    def __init__(self, sy_pet: Optional[SyPetService] = None) -> None:
        self.graph: Optional[JGraph] = None
        self.syPet: SyPetService = sy_pet if sy_pet is not None else SyPetService()
        self._current: str = ""

    def typeConversion(
        self, src: Pair[str, str] | str, tgt: Pair[str, str] | str, tgt_type_opt: Optional[str] = None
    ) -> Pair[str, str]:
        """Handles all three Java overloads of `SynthesisService.typeConversion`."""
        if isinstance(src, str) and isinstance(tgt, str) and tgt_type_opt is not None:
            return self._type_conversion_base(src, tgt, tgt_type_opt)
        assert isinstance(src, Pair)
        if isinstance(tgt, Pair):
            return self._type_conversion_pair(src, tgt)
        return self._type_conversion_to_type(src, tgt)

    def _type_conversion_to_type(self, src: Pair[str, str], tgt_type: str) -> Pair[str, str]:
        if SypetEnv.debug:
            print(f"new conversion: ===={src}---->{tgt_type}")
        src_type, src_var = src.val0, src.val1
        src_list = SynthUtil.unpackCompositeType(src_type)
        tgt_list = SynthUtil.unpackCompositeType(tgt_type)
        if len(tgt_list) != len(src_list) or src_var == "unknown":
            return Pair("", self.INVALID)

        src_last = src_list[-1]
        tgt_last = tgt_list[-1]
        if tgt_last in ("?", "T"):
            tgt_last = src_last
            tgt_list[-1] = tgt_last
        if src_last in ("?", "T"):
            src_last = tgt_last
            src_list[-1] = src_last

        if tgt_list == src_list:
            return Pair("", src_var)

        tgt_outer = tgt_list.pop(0)
        src_outer = src_list.pop(0)

        if len(tgt_list) == 0:
            return self._type_conversion_base(src_last, src_var, tgt_last)
        if tgt_last == src_last and len(tgt_list) == 1 and tgt_outer != "Array":
            return self._type_conversion_base(src_outer, src_var, tgt_outer)

        if len(src_list) < 2:
            out_var = DefVarFactory.getHunterVar()
            in_var = DefVarFactory.getHunterVar()
            pair = self._type_conversion_base(src_last, in_var, tgt_last)
            if self.syPet.target_lang == "python":
                ctor = "set()" if tgt_outer in ("set", "Set") else "[]"
                op = "add" if tgt_outer in ("set", "Set") else "append"
                lines = [f"{out_var} = {ctor}", f"for {in_var} in {src_var}:"]
                if pair.val0:
                    for ln in pair.val0.splitlines():
                        if ln.strip():
                            lines.append(f"    {ln}")
                lines.append(f"    {out_var}.{op}({pair.val1})")
                return Pair("\n".join(lines) + "\n", out_var)

            idx_str = DefVarFactory.getHunterVar()
            new_stmt = SynthUtil.getNewStmt(tgt_outer, tgt_last).replace(
                "100", src_var + SynthUtil.getLenOp(src_type)
            )
            body = f"{tgt_type} {out_var} = {new_stmt} int {idx_str} = 0;for({src_last} {in_var} : {src_var}){{"
            if pair.val0:
                body += pair.val0
            if tgt_outer == "Array":
                body += f"{out_var}[{idx_str}] = {pair.val1};"
            else:
                body += f"{out_var}.add({pair.val1});"
            body += f"{idx_str}++;}}"
            return Pair(body, out_var)

        # 2D container conversion
        out_var = DefVarFactory.getHunterVar()
        out_var2 = DefVarFactory.getHunterVar()
        in_var = DefVarFactory.getHunterVar()
        in_var2 = DefVarFactory.getHunterVar()
        pair = self._type_conversion_base(src_last, in_var2, tgt_last)
        if self.syPet.target_lang == "python":
            lines = [
                f"{out_var} = []",
                f"for {in_var} in {src_var}:",
                f"    {out_var2} = []",
                f"    for {in_var2} in {in_var}:",
            ]
            if pair.val0:
                for ln in pair.val0.splitlines():
                    if ln.strip():
                        lines.append(f"        {ln}")
            lines.append(f"        {out_var2}.append({pair.val1})")
            lines.append(f"    {out_var}.append({out_var2})")
            return Pair("\n".join(lines) + "\n", out_var)

        return Pair("", self.INVALID)

    def _type_conversion_pair(self, src: Pair[str, str], tgt: Pair[str, str]) -> Pair[str, str]:
        return self._type_conversion_to_type(src, tgt.val0)

    def _type_conversion_base(self, src_type: str, src_var: str, tgt_type: str) -> Pair[str, str]:
        if SypetEnv.debug:
            LOG.info("%s [var] %s ===> %s", src_type, src_var, tgt_type)
        src_type = SynthUtil.delPrefix(src_type)
        if src_type == tgt_type or tgt_type == "T":
            return Pair("", src_var)
        res = self.syPet.doQuery([Pair(src_type, src_var)], tgt_type)
        if res == "UNSAT":
            return Pair("", self.INVALID)
        pair = SynthUtil.decompose(res)
        self._current = pair.val0
        return pair

    def querySAT(self) -> str:
        res = self.syPet.doQuery()
        return SynthUtil.decompose(res).val0

    def nextSolution(self, old_code: str, new_code: str) -> str:
        new_str = old_code.replace(self._current, new_code)
        self._current = new_code
        return new_str

    def print(self) -> None:
        self.syPet.printTrans()
