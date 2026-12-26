"""1-to-1 Python translation of `edu/utexas/sypet/util/SootUtil.java` (608 lines, commit 82cbf47).

Preserves every upstream static method and data structure (`sumTokens4Type`, `getArgConsumeById`,
`getClones`, `isValidMeth`, `createPlace`, `createTransition`, `isLinkedlist`, `isBinaryTree`,
`createLinkedlistTransition`, `createBinTransition`, `redirectFlow`, `getCompactGraph`,
`handlePolymorphism`, `getBuildinPkg`), while replacing Java Soot jar loading (`processJar`)
with `process_python_scope` backed by `PythonReflectionHarvester` + `PseudoCoupCoverageRecorder`.
"""

from __future__ import annotations

import importlib
import json
import types
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from ..apt_pn import Flow, PetriNet, Place, Transition
from ..hunter_model import CustomMethod, CustomType
from ..python_reflection import PseudoCoupCoverageRecorder, PythonReflectionHarvester
from ..synthesis.model.bin_tree import BinTree
from ..synthesis.model.config import Config
from ..synthesis.model.jgraph import JGraph
from ..synthesis.model.tuples import Pair, Pent


class SootUtil:
    """Exact port of `edu.utexas.sypet.util.SootUtil` adapted for Python reflection."""

    clone: bool = True
    countRes: bool = True
    reachableTypes: Set[str] = set()
    polyMap: Dict[str, str] = {}
    graph: JGraph = JGraph()
    depMap: Dict[str, Set[str]] = {}
    hunterMap: Dict[str, CustomMethod] = {}
    consumeMap: Dict[str, Dict[str, int]] = {}
    llTransitions: Dict[str, Pent[str, str, str, str, str]] = {}
    BinTransitions: Dict[str, Pair[BinTree, BinTree]] = {}
    classNum: int = 0
    methodNum: int = 0
    UPPER: str = "_upper"
    cfg: Optional[Config] = None
    # Note: Java SootUtil.java L153 hardcoded `> 4`. In Python mode `max_param_count=None`
    # removes the arbitrary cap so 5+ arg Python callables are never silently dropped.
    max_param_count: Optional[int] = None

    @classmethod
    def reset_state(cls) -> None:
        from ..synthesis.sypet_service import SyPetService

        cls.reachableTypes = set()
        cls.polyMap = {}
        cls.graph = JGraph()
        cls.depMap = {}
        cls.hunterMap = {}
        cls.consumeMap = {}
        cls.llTransitions = {}
        cls.BinTransitions = {}
        cls.classNum = 0
        cls.methodNum = 0
        SyPetService.sdkTypes.clear()

    @classmethod
    def initCfg(cls, config_path: Optional[str | Path] = None) -> None:
        if config_path is None:
            default_cfg = Path(__file__).resolve().parent.parent / "config.json"
            config_path = default_cfg
        p = Path(config_path)
        if p.exists():
            cls.cfg = Config.from_json_file(p)
        else:
            cls.cfg = Config()

    @staticmethod
    def sumTokens4Type(items: Sequence[Any]) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for t in items:
            name = str(t)
            counts[name] = counts.get(name, 0) + 1
        return counts

    @classmethod
    def getArgConsumeById(cls, sig: str) -> Optional[Dict[str, int]]:
        return cls.consumeMap.get(sig)

    @staticmethod
    def getClones(type_list: Sequence[str]) -> List[str]:
        counts: Dict[str, int] = {}
        clones: List[str] = []
        for name in type_list:
            counts[name] = counts.get(name, 0) + 1
        for t_name, cnt in counts.items():
            for _ in range(1, cnt):
                clones.append("sypet_clone_" + t_name)
        return clones

    @classmethod
    def isValidMeth(cls, meth: CustomMethod) -> bool:
        if cls.cfg is None:
            cls.initCfg()
        assert cls.cfg is not None
        for black in cls.cfg.getBlacklist():
            if black and black in meth.getSignature():
                return False
        if cls.max_param_count is not None and meth.getParameterCount() > cls.max_param_count:
            return False
        if not meth.isConstructor() and not meth.is_public:
            return False
        return True

    @classmethod
    def createPlace(cls, p: PetriNet, p_name: str) -> None:
        if not p.containsPlace(p_name):
            p.createPlace(p_name)
            if cls.clone:
                clone_id = "sypet_clone_" + p_name
                cls.createTransition(p, clone_id)
                p.createFlow(p_name, clone_id)
                p.createFlow(clone_id, p_name, 2)

    @staticmethod
    def createTransition(p: PetriNet, t_name: str) -> None:
        if not p.containsTransition(t_name):
            p.createTransition(t_name)

    @staticmethod
    def isLinkedlist(clz: CustomType) -> bool:
        int_cnt = 0
        self_cnt = 0
        for sf in clz.getFields():
            t = str(sf.getType())
            if t == "int":
                int_cnt += 1
            if t == clz.getName():
                self_cnt += 1
        return int_cnt == 1 and self_cnt == 1

    @staticmethod
    def isBinaryTree(clz: CustomType) -> bool:
        int_cnt = 0
        self_cnt = 0
        for sf in clz.getFields():
            t = str(sf.getType())
            if t == "int":
                int_cnt += 1
            if t == clz.getName():
                self_cnt += 1
        return int_cnt == 1 and self_cnt == 2

    @classmethod
    def createLinkedlistTransition(cls, p: PetriNet, classes: Sequence[CustomType]) -> None:
        if len(classes) < 2:
            return
        for src in classes:
            for tgt in classes:
                if src != tgt:
                    name = f"{src.getName()}_{tgt.getName()}"
                    if p.containsTransition(name):
                        continue
                    cls.createPlace(p, src.getName())
                    cls.createPlace(p, tgt.getName())
                    cls.createTransition(p, name)
                    int_field = cls.getIntField(src)
                    obj_field = cls.getObjField(src)
                    obj_tgt_field = cls.getObjField(tgt)
                    cls.llTransitions[name] = Pent(
                        src.getName(), tgt.getName(), obj_field, obj_tgt_field, int_field
                    )
                    p.createFlow(src.getName(), name)
                    p.createFlow(name, tgt.getName())

    @classmethod
    def createBinTransition(cls, p: PetriNet, classes: Sequence[CustomType]) -> None:
        if len(classes) < 2:
            return
        for src in classes:
            id_src = cls.getIntField(src)
            nodes_src = cls.getlfNodes(src)
            bin_src = BinTree(id_src, nodes_src.val0, nodes_src.val1, src.getName())
            cls.createPlace(p, src.getName())
            for tgt in classes:
                if src != tgt:
                    name = f"{src.getName()}_{tgt.getName()}"
                    if p.containsTransition(name):
                        continue
                    cls.createPlace(p, tgt.getName())
                    cls.createTransition(p, name)
                    id_tgt = cls.getIntField(tgt)
                    nodes_tgt = cls.getlfNodes(tgt)
                    bin_tgt = BinTree(id_tgt, nodes_tgt.val0, nodes_tgt.val1, tgt.getName())
                    cls.BinTransitions[name] = Pair(bin_src, bin_tgt)
                    p.createFlow(src.getName(), name)
                    p.createFlow(name, tgt.getName())

    @staticmethod
    def getIntField(sc: CustomType) -> str:
        for sf in sc.getFields():
            if str(sf.getType()) == "int":
                return sf.getName()
        return ""

    @staticmethod
    def getObjField(sc: CustomType) -> str:
        for sf in sc.getFields():
            if sc.getName() == str(sf.getType()):
                return sf.getName()
        return ""

    @staticmethod
    def getlfNodes(sc: CustomType) -> Pair[str, str]:
        children = sorted(
            sf.getName() for sf in sc.getFields() if sc.getName() == str(sf.getType())
        )
        assert len(children) == 2
        return Pair(children[0], children[1])

    @classmethod
    def add_method_to_petrinet(cls, meth: CustomMethod, p: PetriNet) -> bool:
        """Core method->PetriNet transition wiring from `SootUtil.processJar` (lines 395-443)."""
        cls.methodNum += 1
        if not cls.isValidMeth(meth):
            return False

        signature = meth.getSignature()
        ret_name = meth.getRetType()
        cl = meth.getDeclaredClass()

        cls.addHunterMethod(signature, meth)

        if cls.redirectFlow(cl, meth, ret_name, p):
            return True

        ll: List[str] = []
        if not meth.isStaticMethod() and not meth.isConstructor() and not meth.is_builtin_fn and not meth.is_module_fn:
            if cl:
                ll.append(cl)
        ll.extend(meth.getParams())

        if not ll:
            # 0-arg callable -> flows from void (matches redirectFlow)
            cls.createTransition(p, signature)
            cls.createPlace(p, "void")
            cls.createPlace(p, ret_name)
            p.createFlow("void", signature)
            p.createFlow(signature, ret_name)
            return True

        cls.createTransition(p, signature)
        cls.createPlace(p, ret_name)
        for pname in ll:
            cls.createPlace(p, pname)

        tok_map = cls.sumTokens4Type(ll)
        cls.consumeMap[signature] = tok_map
        for t_name, cnt in tok_map.items():
            p.createFlow(t_name, signature, cnt if cls.countRes else 1)

        if meth.isConstructor():
            cls.createPlace(p, cl)
            ret_name = cl
        p.createFlow(signature, ret_name)
        return True

    @classmethod
    def process_python_scope(
        cls,
        p: PetriNet,
        *,
        modules: Sequence[types.ModuleType | str] = (),
        classes: Sequence[type] = (),
        custom_types: Sequence[CustomType] = (),
        extra_methods: Sequence[CustomMethod] = (),
        sample_values_by_type: Optional[Dict[str, List[Any]]] = None,
        include_builtins: bool = False,
        builtin_active_types: Optional[Set[str]] = None,
        include_operators: bool = True,
        context_source: str = "",
        exclude_fn_name: str = "",
        module_obj: Optional[types.ModuleType] = None,
        extra_polymorphism_edges: Sequence[Tuple[str, str]] = (),
        harvester: Optional[PythonReflectionHarvester] = None,
    ) -> PythonReflectionHarvester:
        """Python counterpart to `SootUtil.processJar`: builds PetriNet places, transitions,
        weighted flows, clone transitions, linked-list/binary-tree transitions, and MRO poly edges."""
        hv = harvester or PythonReflectionHarvester(PseudoCoupCoverageRecorder())
        cls.createPlace(p, "void")

        collected_types: List[CustomType] = list(custom_types)
        for mod_or_name in modules:
            mod = importlib.import_module(mod_or_name) if isinstance(mod_or_name, str) else mod_or_name
            collected_types.extend(
                hv.harvest_module(mod, sample_values_by_type=sample_values_by_type)
            )
        for py_cls in classes:
            collected_types.append(
                hv.harvest_class(py_cls, sample_values_by_type=sample_values_by_type)
            )

        linkedlists: List[CustomType] = []
        bintrees: List[CustomType] = []
        for ct in collected_types:
            cls.classNum += 1
            if cls.isLinkedlist(ct):
                linkedlists.append(ct)
            if cls.isBinaryTree(ct):
                bintrees.append(ct)
            for meth in ct.getMethods():
                cls.add_method_to_petrinet(meth, p)

        if context_source or module_obj is not None:
            for meth in hv.harvest_context_source(
                context_source,
                exclude_fn_name=exclude_fn_name,
                sample_values_by_type=sample_values_by_type,
                module_obj=module_obj,
            ):
                cls.add_method_to_petrinet(meth, p)

        if include_builtins:
            for meth in hv.register_python_builtin_specs(
                active_types=builtin_active_types,
                include_operators=include_operators,
            ):
                cls.add_method_to_petrinet(meth, p)

        for meth in extra_methods:
            hv.register_method(meth, kind="explicit_method")
            cls.add_method_to_petrinet(meth, p)

        cls.createLinkedlistTransition(p, linkedlists)
        cls.createBinTransition(p, bintrees)

        # Register MRO & dynamic polymorphism transitions just like `handlePolymorphism`
        poly_edges = set(hv.polymorphism_edges) | set(extra_polymorphism_edges)
        if poly_edges:
            cls.handlePolymorphism(p, extra_poly=[f"{sub},{sup}" for sub, sup in sorted(poly_edges)])

        return hv

    @classmethod
    def updateReachableTypes(cls, tgt_type: str, val: int) -> None:
        cls.graph.setK(val)
        cls.reachableTypes = cls.graph.backwardReach2(tgt_type)

    @classmethod
    def redirectFlow(cls, cl: str, meth: CustomMethod, ret_name: str, p: PetriNet) -> bool:
        if (meth.isStaticMethod() or meth.is_module_fn or meth.is_builtin_fn) and meth.getParameterCount() == 0:
            cls.createTransition(p, meth.getSignature())
            cls.createPlace(p, "void")
            cls.createPlace(p, ret_name)
            p.createFlow("void", meth.getSignature())
            p.createFlow(meth.getSignature(), ret_name)
            return True

        if meth.isConstructor() and meth.getParameterCount() == 0:
            cls.createTransition(p, meth.getSignature())
            cls.createPlace(p, "void")
            cls.createPlace(p, cl)
            p.createFlow("void", meth.getSignature())
            p.createFlow(meth.getSignature(), cl)
            return True

        return False

    @classmethod
    def isHunterMethod(cls, m: str) -> bool:
        return m in cls.hunterMap

    @classmethod
    def getHunterMethod(cls, m: str) -> Optional[CustomMethod]:
        return cls.hunterMap.get(m)

    @classmethod
    def addHunterMethod(cls, m: str, meth: CustomMethod) -> Optional[CustomMethod]:
        prev = cls.hunterMap.get(m)
        cls.hunterMap[m] = meth
        return prev

    @classmethod
    def setClone(cls, flag: bool) -> None:
        cls.clone = bool(flag)

    @classmethod
    def setCount(cls, flag: bool) -> None:
        cls.countRes = bool(flag)

    @staticmethod
    def getCompactGraph(src_net: PetriNet) -> PetriNet:
        max_token_map: Dict[str, int] = {pl.getId(): 1 for pl in src_net.getPlaces()}
        for t in src_net.getTransitions():
            for flow in t.getPresetEdges():
                arg_type = flow.getSource().getId()
                num = flow.getWeight()
                assert arg_type in max_token_map
                if num > max_token_map[arg_type]:
                    max_token_map[arg_type] = num

        tgt_net = PetriNet()
        for t_name, num in max_token_map.items():
            clone_args: List[str] = []
            for i in range(num):
                type_clone = f"{t_name}_{i}"
                tgt_net.createPlace(type_clone)
                clone_args.append(type_clone)
            reuse_cnt = 0
            for src in clone_args:
                for tgt in clone_args:
                    if src == tgt:
                        continue
                    reuse = f"reuse_{t_name}_{reuse_cnt}"
                    tgt_net.createTransition(reuse)
                    tgt_net.createFlow(src, reuse)
                    tgt_net.createFlow(reuse, tgt)
                    reuse_cnt += 1

        for t in src_net.getTransitions():
            assert len(t.getPostset()) == 1
            ret = next(iter(t.getPostset()))
            ret_str = ret.getId()
            clone_num = max_token_map[ret_str]
            for i in range(clone_num):
                transition_clone = f"{t.getId()}_{i}"
                ret_clone = f"{ret_str}_{i}"
                tgt_net.createTransition(transition_clone)
                tgt_net.createFlow(transition_clone, ret_clone)
                for flow in t.getPresetEdges():
                    arg_type = flow.getSource().getId()
                    tokens = flow.getWeight()
                    for idx in range(tokens):
                        arg_clone = f"{arg_type}_{idx}"
                        assert tgt_net.containsPlace(arg_clone), arg_clone
                        tgt_net.createFlow(arg_clone, transition_clone)
        return tgt_net

    @classmethod
    def handlePolymorphism(cls, p: PetriNet, extra_poly: Optional[Sequence[str]] = None) -> None:
        from ..synthesis.sypet_service import SyPetService

        if cls.cfg is None:
            cls.initCfg()
        poly_list = list(cls.cfg.getPoly()) if cls.cfg is not None else []
        if extra_poly:
            poly_list.extend(extra_poly)

        upper_cnt = len(SyPetService.sdkTypes)
        seen_pairs: Set[Tuple[str, str]] = set()
        for raw in poly_list:
            if "," not in raw:
                continue
            left, rt = [x.strip() for x in raw.split(",", 1)]
            if (left, rt) in seen_pairs:
                continue
            seen_pairs.add((left, rt))
            if not p.containsNode(left):
                cls.createPlace(p, left)
            tran_name = f"{cls.UPPER}{upper_cnt}"
            cls.createTransition(p, tran_name)
            if not p.containsNode(rt):
                cls.createPlace(p, rt)
            p.createFlow(left, tran_name)
            p.createFlow(tran_name, rt)
            SyPetService.sdkTypes[tran_name] = Pair(left, rt)
            upper_cnt += 1

    @classmethod
    def getBuildinPkg(cls) -> Set[str]:
        if cls.cfg is None:
            cls.initCfg()
        return set(cls.cfg.getBuildinPkg()) if cls.cfg is not None else set()
