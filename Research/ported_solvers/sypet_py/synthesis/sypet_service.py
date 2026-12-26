"""1-to-1 Python translation of `edu/utexas/sypet/synthesis/SyPetService.java` (384 lines, commit 82cbf47)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from ..apt_pn import PetriNet, Place
from ..hunter_model import CustomMethod, CustomType
from ..sypet_env import SypetEnv
from ..util.soot_util import SootUtil
from ..util.synth_util import SynthUtil
from .model.jgraph import JGraph
from .model.tuples import Pair
from .path_finder import PathFinder
from .sketcher import Sketcher


class SyPetService:
    """Exact port of `edu.utexas.sypet.synthesis.SyPetService`."""

    UNSAT: str = "UNSAT"
    UPPER: str = "_upper"
    SDK: str = "_sdk"
    sdkTypes: Dict[str, Pair[str, str]] = {}

    def __init__(
        self,
        sdk_graph_path: Optional[str | Path] = None,
        target_lang: str = "python",
        load_default_graph: bool = True,
    ) -> None:
        self.pNet: PetriNet = PetriNet()
        self.minLocal: int = 2
        self.maxLocal: int = 7
        self.maxTokens: int = 8
        self.pf: Optional[PathFinder] = None
        self.sk: Optional[Sketcher] = None
        self.hasPath: bool = False
        self.hasSketch: bool = False
        self.hasInit: bool = False
        self.srcPairs: Optional[List[Pair[str, str]]] = None
        self.tgtType: str = ""
        self.target_lang: str = target_lang

        if load_default_graph:
            if sdk_graph_path is None:
                default_name = "python_sdk_graph.json" if target_lang == "python" else "JDK.json"
                sdk_graph_path = Path(__file__).resolve().parent.parent / default_name
            p = Path(sdk_graph_path)
            if p.exists():
                self._load_sdk_graph(p)

        SootUtil.createPlace(self.pNet, "void")

    def _load_sdk_graph(self, path: Path) -> None:
        graph = JGraph.from_json_dict(json.loads(path.read_text(encoding="utf-8")))
        graph.buildDependency()

        upper_cnt = len(SyPetService.sdkTypes)
        for node in graph.getNodes():
            uppers = graph.upperCastSet(node)
            src_name = node.getName()
            if not uppers:
                continue
            if not self.pNet.containsNode(src_name):
                SootUtil.createPlace(self.pNet, src_name)
            for tgt in uppers:
                tgt_name = tgt.getName()
                tran_name = f"{self.UPPER}{upper_cnt}"
                self.pNet.createTransition(tran_name)
                if not self.pNet.containsNode(tgt_name):
                    SootUtil.createPlace(self.pNet, tgt_name)
                self.pNet.createFlow(src_name, tran_name)
                self.pNet.createFlow(tran_name, tgt_name)
                SyPetService.sdkTypes[tran_name] = Pair(src_name, tgt_name)
                upper_cnt += 1

        for e in graph.getEdges():
            label = e.getLabel()
            src = graph.getNode(e.getSource()).getName()
            tgt = graph.getNode(e.getTarget()).getName()
            if label == "?" or not label:
                continue
            tran_name = f"{label}{self.SDK}{upper_cnt}"
            SyPetService.sdkTypes[tran_name] = Pair(src, tgt)
            SootUtil.createPlace(self.pNet, src)
            SootUtil.createPlace(self.pNet, tgt)
            SootUtil.createTransition(self.pNet, tran_name)
            self.pNet.createFlow(src, tran_name)
            self.pNet.createFlow(tran_name, tgt)
            upper_cnt += 1

    def _init_sypet(self, srcs: List[Pair[str, str]], tgt: str, local_max: int) -> None:
        inits: List[Place] = []
        types: List[str] = []
        self.srcPairs = list(srcs)
        self.tgtType = tgt

        for pair in srcs:
            if not self.pNet.containsPlace(pair.val0):
                SootUtil.createPlace(self.pNet, pair.val0)
            inits.append(self.pNet.getPlace(pair.val0))
            types.append(pair.val0)

        inits.append(self.pNet.getPlace("void"))
        clones = SootUtil.getClones(types)
        tgt_place = self.pNet.getPlace(tgt)
        self.pf = PathFinder(self.pNet, inits, tgt_place, local_max, self.maxTokens, clones=clones)

    def trivial(self, src: str, tgt: str) -> bool:
        return SynthUtil.isNum(src) and SynthUtil.isNum(tgt)

    def doQuery(
        self, srcs: Optional[List[Pair[str, str]]] = None, tgt: Optional[str] = None
    ) -> str:
        if srcs is None or tgt is None:
            if self.srcPairs is None:
                return self.UNSAT
            if self.trivial(self.srcPairs[0].val0, self.tgtType):
                return self.UNSAT
            assert len(self.srcPairs) > 0
            return self.doQuery(self.srcPairs, self.tgtType)

        if SypetEnv.debug:
            print(f"doQuery---------------------{srcs}------>{tgt}")

        local_max = self.minLocal
        if not self.hasInit:
            if not self.pNet.containsPlace(tgt):
                return self.UNSAT
            self._init_sypet(srcs, tgt, local_max)
            self.hasInit = True

        snippet = self.UNSAT
        solution: List[str] = []
        while True:
            if not self.hasPath:
                assert self.pf is not None
                res = self.pf.get()
                if SypetEnv.debug:
                    print(f"localmax: {local_max} res:{res}")
                if not res:
                    if local_max < self.maxLocal:
                        local_max += 1
                        self._init_sypet(srcs, tgt, local_max)
                        continue
                    self.reset()
                    return self.UNSAT
                solution = [m for m in res if not m.startswith("sypet_clone_")]
                self.hasPath = True

            if not self.hasSketch:
                if len(solution) == 1 and "_upper" in solution[0]:
                    return srcs[0].val1
                self.sk = Sketcher(solution, srcs, tgt, target_lang=self.target_lang)
                if not self.sk.initSketch():
                    self.hasPath = False
                    continue
                self.hasSketch = True

            assert self.sk is not None
            snippet = self.sk.fillHoles()
            if snippet == self.UNSAT:
                self.hasPath = False
                self.hasSketch = False
                continue
            break
        return snippet

    def buildPetri(
        self, src_type: str, custom_type_list: List[CustomType], tgt_type: str
    ) -> Optional[PetriNet]:
        if not custom_type_list:
            return None
        SootUtil.createPlace(self.pNet, "void")
        SootUtil.createPlace(self.pNet, src_type)
        SootUtil.createPlace(self.pNet, tgt_type)

        linked_list_types: List[CustomType] = []
        bin_types: List[CustomType] = []
        for ct in custom_type_list:
            if SootUtil.isLinkedlist(ct):
                linked_list_types.append(ct)
                continue
            if SootUtil.isBinaryTree(ct):
                bin_types.append(ct)
                continue
            self.addToPetriNet(ct)
        SootUtil.createLinkedlistTransition(self.pNet, linked_list_types)
        SootUtil.createBinTransition(self.pNet, bin_types)
        return self.pNet

    def addToPetriNet(self, ct: CustomType) -> None:
        SootUtil.createPlace(self.pNet, ct.getName())
        for meth in ct.getMethods():
            api = meth.getSignature()
            if self.pNet.containsTransition(api):
                continue
            SootUtil.add_method_to_petrinet(meth, self.pNet)

    def setPetriNet(self, net: PetriNet) -> None:
        self.pNet = net

    def isValid(self, tgt: str) -> bool:
        return (
            len(self.pNet.getPlaces()) == 0
            or len(self.pNet.getTransitions()) == 0
            or not self.pNet.containsPlace(tgt)
        )

    def printTrans(self) -> None:
        for t in self.pNet.getTransitions():
            print(f"Transition***:{t} args:{t.getPreset()} ret:{t.getPostset()}")
        print(self.pNet.getPlaces())

    def reset(self) -> None:
        self.srcPairs = None
        self.hasPath = False
        self.hasSketch = False
        self.hasInit = False
