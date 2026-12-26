"""1-to-1 Python translation of:
  - `edu/utexas/sypet/synthesis/model/ReachabilityGraphEdge.java` (commit 82cbf47)
  - `edu/utexas/sypet/synthesis/model/ReachabilityGraphEdgesIterator.java` (commit 82cbf47)
  - `edu/utexas/sypet/synthesis/model/ReachabilityGraphNode.java` (commit 82cbf47)
  - `edu/utexas/sypet/synthesis/model/ReachabilityGraph.java` (commit 82cbf47)
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, Iterator, List, Optional, Set

from ...apt_pn import (
    ArcExistsException,
    Marking,
    PetriNet,
    State,
    StructureException,
    Transition,
    TransitionSystem,
    UnboundedException,
)
from ...util.time_util import TimeUtil


class ReachabilityGraphEdge:
    """Exact port of `edu.utexas.sypet.synthesis.model.ReachabilityGraphEdge`."""

    def __init__(
        self,
        transition: Transition,
        source: "ReachabilityGraphNode",
        target: "ReachabilityGraphNode",
    ) -> None:
        self._transition = transition
        self._source = source
        self._target = target

    def getTransition(self) -> Transition:
        return self._transition

    def getSource(self) -> "ReachabilityGraphNode":
        return self._source

    def getTarget(self) -> "ReachabilityGraphNode":
        return self._target

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, ReachabilityGraphEdge):
            return False
        return (
            self._transition == other._transition
            and self._source == other._source
            and self._target == other._target
        )

    def __hash__(self) -> int:
        return hash((self._transition, self._source, self._target))

    def __str__(self) -> str:
        return f"Edge({self._source} --[{self._transition.id}]--> {self._target})"

    __repr__ = __str__


class ReachabilityGraphNode:
    """Exact port of `edu.utexas.sypet.synthesis.model.ReachabilityGraphNode`."""

    def __init__(
        self,
        graph: "ReachabilityGraph",
        transition: Optional[Transition],
        marking: Marking,
        parent: Optional["ReachabilityGraphNode"],
        covered: Optional["ReachabilityGraphNode"],
    ) -> None:
        self._graph = graph
        self._transition = transition
        self._marking = marking
        self._parent = parent
        self._covered = covered
        self._postset_edges: Optional[frozenset[ReachabilityGraphEdge]] = None

    def getMarking(self) -> Marking:
        return Marking(self._marking)

    def getParent(self) -> Optional["ReachabilityGraphNode"]:
        return self._parent

    def getCoveredNode(self) -> Optional["ReachabilityGraphNode"]:
        return self._covered

    def getTransition(self) -> Optional[Transition]:
        return self._transition

    def getFiringSequenceFromInitialMarking(self) -> List[Transition]:
        seq: List[Transition] = []
        cur: Optional[ReachabilityGraphNode] = self
        while cur is not None and cur._transition is not None:
            seq.append(cur._transition)
            cur = cur._parent
        seq.reverse()
        return seq

    def getPostset(self) -> Set["ReachabilityGraphNode"]:
        return {e.getTarget() for e in self.getPostsetEdges()}

    def getPostsetEdges(self) -> frozenset[ReachabilityGraphEdge]:
        if self._postset_edges is None:
            self._postset_edges = frozenset(self._graph._get_postset_edges(self))
        return self._postset_edges

    def getPostsetEdgesByTgt(self, tgt: "ReachabilityGraphNode") -> Set[ReachabilityGraphEdge]:
        edges = self.getPostsetEdges()
        return {e for e in edges if e.getTarget() == tgt and tgt != e.getSource()}

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, ReachabilityGraphNode):
            return False
        return self._graph is other._graph and self._marking == other._marking

    def __hash__(self) -> int:
        return hash((id(self._graph), self._marking))

    def __str__(self) -> str:
        return str(self._marking)

    __repr__ = __str__


class ReachabilityGraphEdgesIterator:
    """Exact port of `edu.utexas.sypet.synthesis.model.ReachabilityGraphEdgesIterator`."""

    def __init__(self, graph: "ReachabilityGraph") -> None:
        self._node_iter: Iterator[ReachabilityGraphNode] = iter(graph.getNodes())
        self._edge_iter: Optional[Iterator[ReachabilityGraphEdge]] = None
        self._next_edge: Optional[ReachabilityGraphEdge] = None
        self._advance()

    def _advance(self) -> None:
        self._next_edge = None
        while True:
            if self._edge_iter is not None:
                try:
                    self._next_edge = next(self._edge_iter)
                    return
                except StopIteration:
                    self._edge_iter = None
            try:
                node = next(self._node_iter)
            except StopIteration:
                return
            self._edge_iter = iter(node.getPostsetEdges())

    def __iter__(self) -> "ReachabilityGraphEdgesIterator":
        return self

    def __next__(self) -> ReachabilityGraphEdge:
        if self._next_edge is None:
            raise StopIteration
        res = self._next_edge
        self._advance()
        return res


class ReachabilityGraph:
    """Exact port of `edu.utexas.sypet.synthesis.model.ReachabilityGraph`."""

    K: int = 3

    def __init__(self, pn: PetriNet, reachability_graph: bool, k_bound: int = 3) -> None:
        self._pn = pn
        self._reachability_graph = reachability_graph
        self.K = int(k_bound)
        self._states: Dict[Marking, ReachabilityGraphNode] = {}
        self._unvisited: Deque[ReachabilityGraphNode] = deque()
        self._nodes: List[ReachabilityGraphNode] = []
        self._path: List[ReachabilityGraphNode] = []
        self._on_path: Set[ReachabilityGraphNode] = set()
        self._paths: List[List[ReachabilityGraphNode]] = []
        self._add_node(None, pn.getInitialMarkingCopy(), None, None)

    @classmethod
    def get(cls, pn: PetriNet, reachability_graph: bool = False, k_bound: int = 3) -> "ReachabilityGraph":
        key = f"{cls.__name__}{'-reachability' if reachability_graph else ''}-k{k_bound}"
        try:
            ext = pn.getExtension(key)
            if isinstance(ext, ReachabilityGraph):
                return ext
        except StructureException:
            pass
        result = cls(pn, reachability_graph, k_bound=k_bound)
        pn.putExtension(key, result)
        pn.addListener(lambda k=key: pn.removeExtension(k))
        return result

    @classmethod
    def getReachabilityGraph(cls, pn: PetriNet, k_bound: int = 3) -> "ReachabilityGraph":
        return cls.get(pn, True, k_bound=k_bound)

    def calculateNodes(self) -> int:
        while self._visit_node():
            pass
        return len(self._nodes)

    def _visit_node(self) -> bool:
        if not self._unvisited:
            return False
        node = self._unvisited.popleft()
        node.getPostsetEdges()
        return True

    def _get_postset_edges(self, node: ReachabilityGraphNode) -> Set[ReachabilityGraphEdge]:
        marking = node.getMarking()
        if not self._bounded(marking):
            return set()
        result: Set[ReachabilityGraphEdge] = set()
        for t in self._pn.getTransitions():
            if not t.isFireable(marking):
                continue
            new_marking = t.fire(marking)
            covered = self._check_cover(new_marking, node)
            result.add(self._add_arc(t, new_marking, node, covered))
        return result

    def _check_cover(
        self, cur: Marking, parent: Optional[ReachabilityGraphNode]
    ) -> Optional[ReachabilityGraphNode]:
        if self._reachability_graph:
            return None
        assert parent is not None
        p: Optional[ReachabilityGraphNode] = parent
        while p is not None:
            if cur.covers(p.getMarking()):
                return p
            p = p.getParent()
        return None

    def _add_arc(
        self,
        transition: Transition,
        cur: Marking,
        from_node: ReachabilityGraphNode,
        covered: Optional[ReachabilityGraphNode],
    ) -> ReachabilityGraphEdge:
        state = self._states.get(cur)
        if state is None:
            state = self._add_node(transition, cur, from_node, covered)
        return ReachabilityGraphEdge(transition, from_node, state)

    def _add_node(
        self,
        transition: Optional[Transition],
        mark: Marking,
        parent: Optional[ReachabilityGraphNode],
        covered: Optional[ReachabilityGraphNode],
    ) -> ReachabilityGraphNode:
        assert mark not in self._states
        mark_copy = Marking(mark)
        node = ReachabilityGraphNode(self, transition, mark_copy, parent, covered)
        self._states[mark_copy] = node
        self._nodes.append(node)
        self._unvisited.append(node)
        return node

    def getInitialNode(self) -> ReachabilityGraphNode:
        return self._nodes[0]

    def getNodes(self) -> Iterator[ReachabilityGraphNode]:
        position = 0
        while True:
            if position < len(self._nodes):
                yield self._nodes[position]
                position += 1
            elif not self._visit_node():
                break

    def getEdges(self) -> ReachabilityGraphEdgesIterator:
        return ReachabilityGraphEdgesIterator(self)

    def toReachabilityLTS(self) -> TransitionSystem:
        return self._to_lts(True)

    def toCoverabilityLTS(self) -> TransitionSystem:
        if self._reachability_graph:
            return self.toReachabilityLTS()
        return self._to_lts(False)

    def _to_lts(self, only_reachability: bool) -> TransitionSystem:
        name = f"{'Reachability' if only_reachability else 'Coverability'} graph of {self._pn.getName()}"
        lts_states: Dict[Marking, State] = {}
        lts = TransitionSystem(name)
        lts.putExtension("PetriNet", self._pn)

        all_nodes = list(self.getNodes())
        for node in all_nodes:
            mark = node.getMarking()
            assert mark not in lts_states
            st = lts.createState()
            lts_states[mark] = st
            st.putExtension("Marking", mark)
            st.putExtension("ReachabilityGraphNode", node)
            if only_reachability and mark.hasOmega():
                raise UnboundedException(self._pn)

        for source_node in all_nodes:
            source = lts_states[source_node.getMarking()]
            for edge in source_node.getPostsetEdges():
                target = lts_states[edge.getTarget().getMarking()]
                transition = edge.getTransition()
                try:
                    arc = lts.createArc(source.getId(), target.getId(), transition.getLabel())
                    arc.putExtension("Transition", transition)
                    arc.putExtension("ReachabilityGraphEdge", edge)
                except ArcExistsException:
                    pass

        initial_marking = self._pn.getInitialMarkingCopy()
        initial_node = lts_states[initial_marking]
        lts.setInitialState(initial_node)
        return lts

    def allPaths(
        self, s: ReachabilityGraphNode, t: ReachabilityGraphNode
    ) -> List[List[Set[Transition]]]:
        self._path.clear()
        self._on_path.clear()
        self._paths.clear()
        self._enumerate(s, t)
        sols: List[List[Set[Transition]]] = []
        for stack in self._paths:
            seq_sets: List[Set[Transition]] = []
            for i in range(len(stack) - 1):
                src, tgt = stack[i], stack[i + 1]
                tset: Set[Transition] = set()
                for e in src.getPostsetEdgesByTgt(tgt):
                    if "clone" in e.getTransition().getId():
                        continue
                    tset.add(e.getTransition())
                if tset:
                    seq_sets.append(tset)
            sols.append(seq_sets)
        return sols

    def isReachable(self, s: ReachabilityGraphNode, t: ReachabilityGraphNode) -> bool:
        visited: Set[ReachabilityGraphNode] = set()
        worklist: List[ReachabilityGraphNode] = [s]
        while worklist:
            worker = worklist.pop()
            if worker in visited:
                continue
            if worker == t:
                return True
            visited.add(worker)
            for succ in worker.getPostset():
                worklist.append(succ)
        return t in visited

    def shortestPath(
        self, s: ReachabilityGraphNode, t: ReachabilityGraphNode
    ) -> List[Set[Transition]]:
        dist: Dict[ReachabilityGraphNode, int] = {s: 0}
        prev: Dict[ReachabilityGraphNode, Optional[ReachabilityGraphNode]] = {t: None}
        shortest: List[Set[Transition]] = []
        path_nodes: List[ReachabilityGraphNode] = []
        INFINITY = 1000
        depth_map: Dict[ReachabilityGraphNode, int] = {s: 0}

        worklist: List[ReachabilityGraphNode] = []
        for v in self.getNodes():
            if v != s:
                dist[v] = INFINITY
                prev[v] = None
            worklist.append(v)

        while worklist:
            u = s
            min_d = INFINITY
            for v in worklist:
                if dist[v] < min_d:
                    min_d = dist[v]
                    u = v
            if u not in worklist:
                break
            worklist.remove(u)
            if u == t:
                break
            depth = depth_map.get(u, 0) + 1
            for succ in u.getPostset():
                alt = dist[u] + 1
                depth_map[succ] = depth
                if alt < dist.get(succ, INFINITY):
                    dist[succ] = alt
                    prev[succ] = u

        if prev.get(t) is not None:
            path_nodes.append(t)
            cur: Optional[ReachabilityGraphNode] = t
            while cur is not None and cur != s:
                cur = prev.get(cur)
                if cur is not None:
                    path_nodes.append(cur)

        if len(path_nodes) < 2:
            return shortest

        path_nodes.reverse()
        init = path_nodes[0]
        for i in range(1, len(path_nodes)):
            st = path_nodes[i]
            tset = {e.getTransition() for e in init.getPostsetEdgesByTgt(st)}
            shortest.append(tset)
            init = st
        return shortest

    def _enumerate(self, v: ReachabilityGraphNode, t: ReachabilityGraphNode) -> None:
        self._path.append(v)
        self._on_path.add(v)
        if v == t:
            self._paths.append(list(self._path))
        else:
            for w in v.getPostset():
                if w not in self._on_path:
                    self._enumerate(w, t)
        self._path.pop()
        self._on_path.remove(v)

    def _bounded(self, mk: Marking) -> bool:
        return mk.sumToken() <= self.K

    def partialOrderReduce(self, paths_list: List[List[Set[Transition]]]) -> List[Transition]:
        sorted_list = [t for t in self._pn.getTransitions() if "clone" not in t.getId()]
        sorted_list.sort(key=lambda t: t.getId())

        valid_sol: List[Transition] = []
        for sol in paths_list:
            if len(sol) < len(sorted_list):
                continue
            for tset in sol:
                if len(tset) == 1:
                    valid_sol.append(next(iter(tset)))
                else:
                    for tr in tset:
                        if tr in sorted_list:
                            valid_sol.append(tr)
                            sorted_list.remove(tr)
                            break
            break
        return valid_sol
