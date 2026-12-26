"""1-to-1 Python translation of:
  - `edu/utexas/sypet/synthesis/model/JNode.java` (commit 82cbf47)
  - `edu/utexas/sypet/synthesis/model/JEdge.java` (commit 82cbf47)
  - `edu/utexas/sypet/synthesis/model/JGraph.java` (commit 82cbf47)
"""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Optional, Set

from .tuples import Pair


class JNode:
    """Exact port of `edu.utexas.sypet.synthesis.model.JNode`."""

    def __init__(self, id_: int = 0, type_: str = "", name: str = "") -> None:
        self.id: int = int(id_)
        self.type: str = type_
        self.name: str = name
        self.successors: List["JNode"] = []
        self.preds: List["JNode"] = []
        self.outgoing: Dict["JNode", "JEdge"] = {}

    def getId(self) -> int:
        return self.id

    def setId(self, id_: int) -> None:
        self.id = int(id_)

    def getType(self) -> str:
        return self.type

    def setType(self, type_: str) -> None:
        self.type = type_

    def getName(self) -> str:
        return self.name

    def setName(self, name: str) -> None:
        self.name = name

    def addSuccessor(self, tgt: "JNode", e: Optional["JEdge"] = None) -> None:
        if tgt not in self.successors:
            self.successors.append(tgt)
        if e is not None:
            self.outgoing[tgt] = e

    def addPred(self, src: "JNode") -> None:
        if src not in self.preds:
            self.preds.append(src)

    def getSuccessors(self) -> List["JNode"]:
        return self.successors

    def getPreds(self) -> List["JNode"]:
        return self.preds

    def getOutgoingEdges(self, tgt: "JNode") -> Optional["JEdge"]:
        return self.outgoing.get(tgt)

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, JNode):
            return False
        return self.name == other.name and self.id == other.id

    def __hash__(self) -> int:
        return hash((self.id, self.name))

    def __str__(self) -> str:
        return f"JNode({self.id}:{self.name})"

    __repr__ = __str__


class JEdge:
    """Exact port of `edu.utexas.sypet.synthesis.model.JEdge`."""

    def __init__(self, source: int = 0, target: int = 0, id_: int = 0, label: Optional[str] = None) -> None:
        self.id: int = int(id_)
        self.source: int = int(source)
        self.target: int = int(target)
        self.label: Optional[str] = label

    def getId(self) -> int:
        return self.id

    def setId(self, id_: int) -> None:
        self.id = int(id_)

    def getSource(self) -> int:
        return self.source

    def setSource(self, source: int) -> None:
        self.source = int(source)

    def getTarget(self) -> int:
        return self.target

    def setTarget(self, target: int) -> None:
        self.target = int(target)

    def getLabel(self) -> Optional[str]:
        return self.label

    def setLabel(self, label: Optional[str]) -> None:
        self.label = label

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, JEdge):
            return False
        return (self.source, self.target, self.label) == (other.source, other.target, other.label)

    def __hash__(self) -> int:
        return hash((self.source, self.target, self.label))

    def __str__(self) -> str:
        return f"JEdge({self.source}->{self.target}:{self.label})"

    __repr__ = __str__


class JGraph:
    """Exact port of `edu.utexas.sypet.synthesis.model.JGraph`."""

    def __init__(self) -> None:
        self.id2Node: Dict[int, JNode] = {}
        self.node2Id: Dict[JNode, int] = {}
        self.name2Node: Dict[str, JNode] = {}
        self.directed: bool = True
        self.type: str = ""
        self.label: str = ""
        self.nodes: List[JNode] = []
        self.edges: List[JEdge] = []
        self.K: int = 7
        self.nodeCounter: int = 1
        self.edgeCounter: int = 10000
        self.edgeMap: Dict[Pair[str, str], JEdge] = {}

    @classmethod
    def from_json_dict(cls, data: Dict[str, Any]) -> "JGraph":
        g = cls()
        g.directed = bool(data.get("directed", True))
        g.type = str(data.get("type", ""))
        g.label = str(data.get("label", ""))
        for nd in data.get("nodes", []):
            node = JNode(id_=int(nd["id"]), type_=str(nd.get("type", "")), name=str(nd["name"]))
            g.nodes.append(node)
        for ed in data.get("edges", []):
            edge = JEdge(
                source=int(ed["source"]),
                target=int(ed["target"]),
                id_=int(ed.get("id", 0)),
                label=ed.get("label"),
            )
            g.edges.append(edge)
        return g

    def isDirected(self) -> bool:
        return self.directed

    def setDirected(self, directed: bool) -> None:
        self.directed = directed

    def getType(self) -> str:
        return self.type

    def setType(self, type_: str) -> None:
        self.type = type_

    def getLabel(self) -> str:
        return self.label

    def setLabel(self, label: str) -> None:
        self.label = label

    def getNodes(self) -> List[JNode]:
        return self.nodes

    def containNode(self, n: JNode) -> bool:
        return n in self.nodes

    def setNodes(self, nodes: List[JNode]) -> None:
        self.nodes = list(nodes)

    def getEdges(self) -> List[JEdge]:
        return self.edges

    def setEdges(self, edges: List[JEdge]) -> None:
        self.edges = list(edges)

    def addEdge(self, src: str, tgt: str) -> None:
        if src in self.name2Node:
            srcNode = self.name2Node[src]
        else:
            index = self.nodeCounter
            self.nodeCounter += 1
            srcNode = JNode(id_=index, name=src)
            self.name2Node[src] = srcNode
            self.id2Node[index] = srcNode
            self.node2Id[srcNode] = index
            self.nodes.append(srcNode)

        if tgt in self.name2Node:
            tgtNode = self.name2Node[tgt]
        else:
            index = self.nodeCounter
            self.nodeCounter += 1
            tgtNode = JNode(id_=index, name=tgt)
            self.name2Node[tgt] = tgtNode
            self.id2Node[index] = tgtNode
            self.node2Id[tgtNode] = index
            self.nodes.append(tgtNode)

        srcNode.addSuccessor(tgtNode)
        tgtNode.addPred(srcNode)
        pair = Pair(src, tgt)
        if pair not in self.edgeMap:
            e = JEdge(self.node2Id[srcNode], self.node2Id[tgtNode], id_=self.edgeCounter)
            self.edgeCounter += 1
            self.edges.append(e)
            self.edgeMap[pair] = e
            srcNode.addSuccessor(tgtNode, e)

    def backwardReach(self, src: str) -> Set[str]:
        dist_map: Dict[JNode, int] = {}
        n = self.name2Node[src]
        dist_map[n] = 0
        result: List[str] = []
        worklist: deque[JNode] = deque([n])
        visited: Set[JNode] = set()
        while worklist:
            worker = worklist.pop()
            if worker in visited:
                continue
            visited.add(worker)
            cnt = dist_map[worker]
            if cnt > self.K:
                continue
            cnt += 1
            if worker.getName() not in result:
                result.append(worker.getName())
            for pred in worker.getPreds():
                if pred == worker:
                    continue
                dist_map[pred] = cnt
                worklist.appendleft(pred)
        return set(result)

    def backwardReach2(self, src: str) -> Set[str]:
        tgtNode = self.getNodeByName(src)
        result: Set[str] = set()
        for node in self.nodes:
            if node.getName() != src:
                dist = self.Dijkstra(node, tgtNode)
                if not dist:
                    continue
                if (len(dist) - 1) <= self.K:
                    result.add(node.getName())
            else:
                result.add(src)
        return result

    def isReachable(self, source: JNode, target: JNode) -> bool:
        visited: Set[JNode] = set()
        worklist: List[JNode] = [source]
        while worklist:
            worker = worklist.pop()
            if worker in visited:
                continue
            visited.add(worker)
            for succ in worker.getSuccessors():
                worklist.append(succ)
        return target in visited

    def Dijkstra(self, source: JNode, target: JNode) -> List[JNode]:
        dist: Dict[JNode, int] = {}
        prev: Dict[JNode, Optional[JNode]] = {}
        path: List[JNode] = []
        INFINITY = 1000

        if not self.isReachable(source, target):
            return path

        dist[source] = 0
        prev[source] = None
        worklist: List[JNode] = []
        for v in self.nodes:
            if v != source:
                dist[v] = INFINITY
                prev[v] = None
            worklist.append(v)

        while worklist:
            u = source
            min_d = INFINITY
            for v in worklist:
                if dist[v] < min_d:
                    min_d = dist[v]
                    u = v
            if u not in worklist:
                break
            worklist.remove(u)
            if u == target:
                break

            for succ in u.getSuccessors():
                e = u.getOutgoingEdges(succ)
                alt = dist[u] + 1
                if e is not None and e.getLabel() is not None and e.getLabel() != "?":
                    alt = dist[u] + 10
                if alt < dist[succ]:
                    dist[succ] = alt
                    prev[succ] = u

        if prev.get(target) is not None:
            path.append(target)
            cur: Optional[JNode] = target
            while cur is not None and cur != source:
                cur = prev.get(cur)
                if cur is not None:
                    path.append(cur)
            assert source in path

        return path

    def buildDependency(self) -> None:
        for n in self.nodes:
            self.id2Node[n.getId()] = n
            self.node2Id[n] = n.getId()
            self.name2Node[n.getName()] = n

        for e in self.edges:
            src = self.id2Node[e.getSource()]
            tgt = self.id2Node[e.getTarget()]
            src.addSuccessor(tgt, e)
            tgt.addPred(src)

    def getNode(self, key: int | str) -> JNode:
        if isinstance(key, int):
            assert key in self.id2Node, f"Missing node id {key}"
            return self.id2Node[key]
        return self.getNodeByName(key)

    def getNodeByName(self, s: str) -> JNode:
        assert s in self.name2Node, f"Missing node name {s}"
        return self.name2Node[s]

    def setK(self, val: int) -> None:
        self.K = int(val)

    def upperCastSet(self, src: JNode) -> List[JNode]:
        worklist: deque[JNode] = deque([src])
        visited: List[JNode] = []
        visited_set: Set[JNode] = set()
        while worklist:
            worker = worklist.popleft()
            if worker in visited_set:
                continue
            visited_set.add(worker)
            visited.append(worker)
            for succ in worker.getSuccessors():
                e = worker.getOutgoingEdges(succ)
                if e is not None and e.getLabel() == "?":
                    worklist.append(succ)
        return [n for n in visited if n != src]

    def __str__(self) -> str:
        return f"{self.label} | nodes: {self.nodes} edges: {self.edges}"
