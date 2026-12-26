"""Faithful Python mirror of the `uniol.apt.adt.pn` and `uniol.apt.adt.ts` Petri net ADT
used throughout upstream SyPet (`utopia-group/sypet` commit 82cbf47).

Provides:
  - Node, Place (with `max_token` / `getMaxToken` / `setMaxToken`), Transition, Flow
  - Marking (with omega support, `covers`, `sum_token`, copy semantics, hashability)
  - PetriNet (places, transitions, weighted flows, preset/postset queries, extensions/listeners)
  - TransitionSystem, State, Arc, UnboundedException, ArcExistsException, StructureException
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple, Union


class StructureException(Exception):
    """Mirror of `uniol.apt.adt.exception.StructureException`."""


class ArcExistsException(Exception):
    """Mirror of `uniol.apt.adt.exception.ArcExistsException`."""


class UnboundedException(Exception):
    """Mirror of `uniol.apt.analysis.exception.UnboundedException`."""

    def __init__(self, pn: "PetriNet") -> None:
        super().__init__(f"PetriNet '{pn.name}' is unbounded")
        self.pn = pn


OMEGA = -1  # Represents infinity (omega) in coverability markings


class Node:
    """Base class for `Place` and `Transition` (`uniol.apt.adt.pn.Node`)."""

    def __init__(self, graph: "PetriNet", node_id: str) -> None:
        self._graph = graph
        self._id = str(node_id)
        self._extensions: Dict[str, Any] = {}

    def get_id(self) -> str:
        return self._id

    getId = get_id

    @property
    def id(self) -> str:
        return self._id

    def get_graph(self) -> "PetriNet":
        return self._graph

    getGraph = get_graph

    def put_extension(self, key: str, value: Any) -> None:
        self._extensions[key] = value

    putExtension = put_extension

    def get_extension(self, key: str) -> Any:
        if key not in self._extensions:
            raise StructureException(f"Extension {key!r} not found on node {self._id!r}")
        return self._extensions[key]

    getExtension = get_extension

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if type(self) is not type(other):
            return False
        assert isinstance(other, Node)
        return self._graph is other._graph and self._id == other._id

    def __hash__(self) -> int:
        return hash((id(self._graph), type(self), self._id))

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._id!r})"

    def __str__(self) -> str:
        return self._id


class Place(Node):
    """Petri net place (`uniol.apt.adt.pn.Place`), with SyPet's `maxToken` field."""

    def __init__(self, graph: "PetriNet", place_id: str) -> None:
        super().__init__(graph, place_id)
        self._max_token: int = 0

    def get_max_token(self) -> int:
        return self._max_token

    getMaxToken = get_max_token

    def set_max_token(self, max_token: int) -> None:
        self._max_token = int(max_token)

    setMaxToken = set_max_token

    def get_preset(self) -> Set["Transition"]:
        return self._graph.get_place_preset(self)

    getPreset = get_preset

    def get_postset(self) -> Set["Transition"]:
        return self._graph.get_place_postset(self)

    getPostset = get_postset

    def get_preset_edges(self) -> Set["Flow"]:
        return self._graph.get_place_preset_edges(self)

    getPresetEdges = get_preset_edges

    def get_postset_edges(self) -> Set["Flow"]:
        return self._graph.get_place_postset_edges(self)

    getPostsetEdges = get_postset_edges


class Transition(Node):
    """Petri net transition (`uniol.apt.adt.pn.Transition`)."""

    def __init__(self, graph: "PetriNet", trans_id: str, label: Optional[str] = None) -> None:
        super().__init__(graph, trans_id)
        self._label: str = trans_id if label is None else str(label)

    def get_label(self) -> str:
        return self._label

    getLabel = get_label

    def set_label(self, label: str) -> None:
        self._label = str(label)

    setLabel = set_label

    def get_preset(self) -> Set[Place]:
        return self._graph.get_transition_preset(self)

    getPreset = get_preset

    def get_preset_nodes(self) -> Set[Node]:
        return set(self.get_preset())

    getPresetNodes = get_preset_nodes

    def get_postset(self) -> Set[Place]:
        return self._graph.get_transition_postset(self)

    getPostset = get_postset

    def get_postset_nodes(self) -> Set[Node]:
        return set(self.get_postset())

    getPostsetNodes = get_postset_nodes

    def get_preset_edges(self) -> Set["Flow"]:
        return self._graph.get_transition_preset_edges(self)

    getPresetEdges = get_preset_edges

    def get_postset_edges(self) -> Set["Flow"]:
        return self._graph.get_transition_postset_edges(self)

    getPostsetEdges = get_postset_edges

    def is_fireable(self, marking: "Marking") -> bool:
        for flow in self.get_preset_edges():
            p = flow.get_place()
            tok = marking.get_token(p)
            if tok != OMEGA and tok < flow.get_weight():
                return False
        return True

    isFireable = is_fireable

    def fire(self, marking: "Marking") -> "Marking":
        new_m = Marking(marking)
        for flow in self.get_preset_edges():
            p = flow.get_place()
            cur = new_m.get_token(p)
            if cur != OMEGA:
                new_m.set_token(p, cur - flow.get_weight())
        for flow in self.get_postset_edges():
            p = flow.get_place()
            cur = new_m.get_token(p)
            if cur != OMEGA:
                new_m.set_token(p, cur + flow.get_weight())
        return new_m


class Flow:
    """Weighted arc connecting a Place and a Transition (`uniol.apt.adt.pn.Flow`)."""

    def __init__(self, source: Node, target: Node, weight: int = 1) -> None:
        self._source = source
        self._target = target
        self._weight = int(weight)
        if isinstance(source, Place) and isinstance(target, Transition):
            self._place: Place = source
            self._transition: Transition = target
        elif isinstance(source, Transition) and isinstance(target, Place):
            self._place = target
            self._transition = source
        else:
            raise StructureException(f"Flow must connect Place and Transition: {source} -> {target}")

    def get_source(self) -> Node:
        return self._source

    getSource = get_source

    def get_target(self) -> Node:
        return self._target

    getTarget = get_target

    def get_place(self) -> Place:
        return self._place

    getPlace = get_place

    def get_transition(self) -> Transition:
        return self._transition

    getTransition = get_transition

    def get_weight(self) -> int:
        return self._weight

    getWeight = get_weight

    def set_weight(self, w: int) -> None:
        self._weight = int(w)

    setWeight = set_weight

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, Flow):
            return False
        return self._source == other._source and self._target == other._target

    def __hash__(self) -> int:
        return hash((self._source, self._target))

    def __repr__(self) -> str:
        return f"Flow({self._source.id!r} -> {self._target.id!r}, w={self._weight})"


class Marking:
    """Marking of a Petri net (`uniol.apt.adt.pn.Marking`), supporting omega and coverability."""

    def __init__(
        self,
        pn_or_marking: Union["PetriNet", "Marking"],
        tokens: Optional[Dict[str, int]] = None,
    ) -> None:
        if isinstance(pn_or_marking, Marking):
            self._pn = pn_or_marking._pn
            self._tokens: Dict[str, int] = dict(pn_or_marking._tokens)
        else:
            self._pn = pn_or_marking
            self._tokens = {p.id: 0 for p in pn_or_marking.get_places()}
            if tokens:
                for k, v in tokens.items():
                    self._tokens[str(k)] = int(v)

    def get_token(self, place: Union[Place, str]) -> int:
        pid = place.id if isinstance(place, Place) else str(place)
        return self._tokens.get(pid, 0)

    getToken = get_token

    def set_token(self, place: Union[Place, str], val: int) -> None:
        pid = place.id if isinstance(place, Place) else str(place)
        self._tokens[pid] = int(val)

    setToken = set_token

    def has_omega(self) -> bool:
        return any(v == OMEGA for v in self._tokens.values())

    hasOmega = has_omega

    def sum_token(self) -> int:
        total = 0
        for v in self._tokens.values():
            if v == OMEGA:
                return 10**9
            total += v
        return total

    sumToken = sum_token

    def covers(self, other: "Marking") -> bool:
        """Return True if self >= other everywhere and strictly > somewhere; also sets omegas."""
        all_places = set(self._tokens.keys()) | set(other._tokens.keys())
        strictly_greater: List[str] = []
        for pid in all_places:
            a = self._tokens.get(pid, 0)
            b = other._tokens.get(pid, 0)
            if a == OMEGA:
                if b != OMEGA:
                    strictly_greater.append(pid)
            elif b == OMEGA:
                return False
            else:
                if a < b:
                    return False
                if a > b:
                    strictly_greater.append(pid)
        if not strictly_greater:
            return False
        for pid in strictly_greater:
            self._tokens[pid] = OMEGA
        return True

    def _canon_key(self) -> Tuple[Tuple[str, int], ...]:
        return tuple(sorted((k, v) for k, v in self._tokens.items() if v != 0))

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, Marking):
            return False
        return self._canon_key() == other._canon_key()

    def __hash__(self) -> int:
        return hash(self._canon_key())

    def __str__(self) -> str:
        items = ", ".join(
            f"{k}:{'w' if v == OMEGA else v}" for k, v in sorted(self._tokens.items()) if v != 0
        )
        return f"Marking({{{items}}})"

    __repr__ = __str__


class PetriNet:
    """Faithful Python mirror of `uniol.apt.adt.pn.PetriNet`."""

    def __init__(self, name: str = "") -> None:
        self._name = name
        self._places: Dict[str, Place] = {}
        self._transitions: Dict[str, Transition] = {}
        self._flows: Dict[Tuple[str, str], Flow] = {}
        self._place_preset_edges: Dict[str, List[Flow]] = {}
        self._place_postset_edges: Dict[str, List[Flow]] = {}
        self._trans_preset_edges: Dict[str, List[Flow]] = {}
        self._trans_postset_edges: Dict[str, List[Flow]] = {}
        self._initial_marking: Dict[str, int] = {}
        self._extensions: Dict[str, Any] = {}
        self._listeners: List[Callable[[], None]] = []

    @property
    def name(self) -> str:
        return self._name

    def get_name(self) -> str:
        return self._name

    getName = get_name

    def _notify_structure_change(self) -> None:
        for listener in list(self._listeners):
            listener()

    def add_listener(self, listener: Callable[[], None]) -> None:
        self._listeners.append(listener)

    addListener = add_listener

    def put_extension(self, key: str, value: Any) -> None:
        self._extensions[key] = value

    putExtension = put_extension

    def get_extension(self, key: str) -> Any:
        if key not in self._extensions:
            raise StructureException(f"No extension {key!r}")
        return self._extensions[key]

    getExtension = get_extension

    def remove_extension(self, key: str) -> None:
        self._extensions.pop(key, None)

    removeExtension = remove_extension

    def contains_place(self, place_or_id: Union[Place, str]) -> bool:
        pid = place_or_id.id if isinstance(place_or_id, Place) else str(place_or_id)
        return pid in self._places

    containsPlace = contains_place

    def contains_transition(self, trans_or_id: Union[Transition, str]) -> bool:
        tid = trans_or_id.id if isinstance(trans_or_id, Transition) else str(trans_or_id)
        return tid in self._transitions

    containsTransition = contains_transition

    def contains_node(self, node_or_id: Union[Node, str]) -> bool:
        nid = node_or_id.id if isinstance(node_or_id, Node) else str(node_or_id)
        return nid in self._places or nid in self._transitions

    containsNode = contains_node

    def create_place(self, place_id: str) -> Place:
        pid = str(place_id)
        if pid in self._places:
            return self._places[pid]
        p = Place(self, pid)
        self._places[pid] = p
        self._place_preset_edges[pid] = []
        self._place_postset_edges[pid] = []
        self._initial_marking.setdefault(pid, 0)
        self._notify_structure_change()
        return p

    createPlace = create_place

    def create_transition(self, trans_id: str, label: Optional[str] = None) -> Transition:
        tid = str(trans_id)
        if tid in self._transitions:
            return self._transitions[tid]
        t = Transition(self, tid, label=label)
        self._transitions[tid] = t
        self._trans_preset_edges[tid] = []
        self._trans_postset_edges[tid] = []
        self._notify_structure_change()
        return t

    createTransition = create_transition

    def remove_transition(self, trans_id: str) -> None:
        tid = str(trans_id)
        if tid not in self._transitions:
            return
        self._transitions.pop(tid, None)
        for f in self._trans_preset_edges.pop(tid, []):
            pid = f.get_place().id
            self._flows.pop((pid, tid), None)
            if pid in self._place_postset_edges:
                self._place_postset_edges[pid] = [e for e in self._place_postset_edges[pid] if e.get_transition().id != tid]
        for f in self._trans_postset_edges.pop(tid, []):
            pid = f.get_place().id
            self._flows.pop((tid, pid), None)
            if pid in self._place_preset_edges:
                self._place_preset_edges[pid] = [e for e in self._place_preset_edges[pid] if e.get_transition().id != tid]
        self._notify_structure_change()

    removeTransition = remove_transition

    def get_place(self, place_id: str) -> Place:
        pid = str(place_id)
        if pid not in self._places:
            raise KeyError(f"Place {pid!r} not in PetriNet")
        return self._places[pid]

    getPlace = get_place

    def get_transition(self, trans_id: str) -> Transition:
        tid = str(trans_id)
        if tid not in self._transitions:
            raise KeyError(f"Transition {tid!r} not in PetriNet")
        return self._transitions[tid]

    getTransition = get_transition

    def get_places(self) -> List[Place]:
        return list(self._places.values())

    getPlaces = get_places

    def get_transitions(self) -> List[Transition]:
        return list(self._transitions.values())

    getTransitions = get_transitions

    def get_edges(self) -> List[Flow]:
        return list(self._flows.values())

    getEdges = get_edges

    def create_flow(self, source_id: str, target_id: str, weight: int = 1) -> Flow:
        sid, tid = str(source_id), str(target_id)
        key = (sid, tid)
        if key in self._flows:
            self._flows[key].set_weight(weight)
            return self._flows[key]
        if sid in self._places and tid in self._transitions:
            src: Node = self._places[sid]
            dst: Node = self._transitions[tid]
            flow = Flow(src, dst, weight)
            self._flows[key] = flow
            self._place_postset_edges[sid].append(flow)
            self._trans_preset_edges[tid].append(flow)
        elif sid in self._transitions and tid in self._places:
            src = self._transitions[sid]
            dst = self._places[tid]
            flow = Flow(src, dst, weight)
            self._flows[key] = flow
            self._trans_postset_edges[sid].append(flow)
            self._place_preset_edges[tid].append(flow)
        else:
            raise StructureException(
                f"Cannot create flow {sid!r} -> {tid!r}: nodes must be (Place, Transition) or (Transition, Place)"
            )
        self._notify_structure_change()
        return flow

    createFlow = create_flow

    def get_place_preset_edges(self, place: Place) -> Set[Flow]:
        return set(self._place_preset_edges.get(place.id, []))

    def get_place_postset_edges(self, place: Place) -> Set[Flow]:
        return set(self._place_postset_edges.get(place.id, []))

    def get_place_preset(self, place: Place) -> Set[Transition]:
        return {f.get_transition() for f in self._place_preset_edges.get(place.id, [])}

    def get_place_postset(self, place: Place) -> Set[Transition]:
        return {f.get_transition() for f in self._place_postset_edges.get(place.id, [])}

    def get_transition_preset_edges(self, trans: Transition) -> Set[Flow]:
        return set(self._trans_preset_edges.get(trans.id, []))

    def get_transition_postset_edges(self, trans: Transition) -> Set[Flow]:
        return set(self._trans_postset_edges.get(trans.id, []))

    def get_transition_preset(self, trans: Transition) -> Set[Place]:
        return {f.get_place() for f in self._trans_preset_edges.get(trans.id, [])}

    def get_transition_postset(self, trans: Transition) -> Set[Place]:
        return {f.get_place() for f in self._trans_postset_edges.get(trans.id, [])}

    def set_initial_marking(self, marking: Union[Marking, Dict[str, int]]) -> None:
        if isinstance(marking, Marking):
            self._initial_marking = {p.id: marking.get_token(p) for p in self.get_places()}
        else:
            self._initial_marking = {p.id: int(marking.get(p.id, 0)) for p in self.get_places()}

    setInitialMarking = set_initial_marking

    def get_initial_marking_copy(self) -> Marking:
        return Marking(self, dict(self._initial_marking))

    getInitialMarkingCopy = get_initial_marking_copy


class State:
    """State in a `TransitionSystem` (`uniol.apt.adt.ts.State`)."""

    def __init__(self, state_id: str) -> None:
        self._id = state_id
        self._extensions: Dict[str, Any] = {}

    def get_id(self) -> str:
        return self._id

    getId = get_id

    def put_extension(self, key: str, value: Any) -> None:
        self._extensions[key] = value

    putExtension = put_extension

    def get_extension(self, key: str) -> Any:
        return self._extensions[key]

    getExtension = get_extension


class Arc:
    """Labeled transition arc in a `TransitionSystem` (`uniol.apt.adt.ts.Arc`)."""

    def __init__(self, source_id: str, target_id: str, label: str) -> None:
        self.source_id = source_id
        self.target_id = target_id
        self.label = label
        self._extensions: Dict[str, Any] = {}

    def put_extension(self, key: str, value: Any) -> None:
        self._extensions[key] = value

    putExtension = put_extension


class TransitionSystem:
    """Mirror of `uniol.apt.adt.ts.TransitionSystem`."""

    def __init__(self, name: str = "") -> None:
        self.name = name
        self._states: Dict[str, State] = {}
        self._arcs: Dict[Tuple[str, str, str], Arc] = {}
        self._initial_state: Optional[State] = None
        self._extensions: Dict[str, Any] = {}
        self._counter = 0

    def create_state(self, state_id: Optional[str] = None) -> State:
        if state_id is None:
            state_id = f"s{self._counter}"
            self._counter += 1
        st = State(state_id)
        self._states[state_id] = st
        return st

    createState = create_state

    def create_arc(self, source_id: str, target_id: str, label: str) -> Arc:
        key = (source_id, target_id, label)
        if key in self._arcs:
            raise ArcExistsException(f"Arc {key} already exists")
        arc = Arc(source_id, target_id, label)
        self._arcs[key] = arc
        return arc

    createArc = create_arc

    def set_initial_state(self, state: State) -> None:
        self._initial_state = state

    setInitialState = set_initial_state

    def get_initial_state(self) -> Optional[State]:
        return self._initial_state

    getInitialState = get_initial_state

    def get_states(self) -> List[State]:
        return list(self._states.values())

    def get_arcs(self) -> List[Arc]:
        return list(self._arcs.values())

    def put_extension(self, key: str, value: Any) -> None:
        self._extensions[key] = value

    putExtension = put_extension
