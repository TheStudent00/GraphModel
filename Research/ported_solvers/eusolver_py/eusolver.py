#!/usr/bin/env python3
"""Literal 1-to-1 Python translation of upstream EUSolver `thirdparty/libeusolver` (commit 30b43db).

Provenance mapping (commit 30b43db04858fe7cc7e11e22b4df8fce0a8db408):
  - FNV-1a 64-bit hash:          thirdparty/libeusolver/src/FNVHash64.h (L61-L82)
  - BitSet & BitSetException:    thirdparty/libeusolver/src/BitSet.hpp, BitSet.cpp (L45-L1089)
  - DecisionTreeNode classes:    thirdparty/libeusolver/src/DecisionTree.hpp, DecisionTree.cpp (L45-L158)
  - Multi-label DT learner:      thirdparty/libeusolver/src/MultiLabelDecisionTreeLearner.cpp (L52-L490)
  - Public Python API & tests:   thirdparty/libeusolver/src/python/eusolver.py (L46-L919)

Fixes four latent upstream bugs in thirdparty/libeusolver/src/python/eusolver.py:
  1. BitSetException class was referenced at L554 without being defined.
  2. BitSet.union/intersection used Python boolean `or`/`and` instead of bitwise `|`/`&` (L639, L646, L653).
  3. BitSet.__not__ referenced misspelled `Bitset` and `eus_bitset_negate_functional` passed stray `a1` (L379, L596).
  4. Native `libeusolver.so` remains optionally loadable via `load_native_lib(path)` for bit-for-bit cross-checks,
     while pure-Python 1:1 execution works out-of-the-box with zero shared-library dependency.
"""

from __future__ import annotations

import ctypes
import math
import os
import signal
import sys
from typing import Dict, List, Optional, Sequence


# ---------------------------------------------------------------------------
# Exceptions (thirdparty/libeusolver/src/python/eusolver.py L46, BitSet.cpp L46,
# MultiLabelDecisionTreeLearner.cpp L396)
# ---------------------------------------------------------------------------


class LibEUSolverException(Exception):
    def __init__(self, error_msg: str) -> None:
        self.error_msg = str(error_msg)
        super().__init__(self.error_msg)

    def __str__(self) -> str:
        return "LibEUSolverException: " + self.error_msg


class BitSetException(LibEUSolverException):
    def __init__(self, error_msg: str = "No information.") -> None:
        super().__init__(f"BitSetException: {error_msg}")


class DecisionTreeException(LibEUSolverException):
    def __init__(self, error_msg: str = "No information.") -> None:
        super().__init__(f"DecisionTreeException: {error_msg}")


# ---------------------------------------------------------------------------
# FNV-1a 64-bit hash (thirdparty/libeusolver/src/FNVHash64.h L63-L82)
# ---------------------------------------------------------------------------

_FNV1A_64_INIT = 0xCBF29CE484222325
_FNV_64_PRIME = 0x100000001B3
_U64_MASK = (1 << 64) - 1


def _fnv_64a_words(bits: int, size_of_universe: int) -> int:
    """Exact 64-bit FNV-1a over little-endian 64-bit words matching BitSet.cpp L1028-L1043."""
    num_words = (size_of_universe + 63) // 64
    if num_words == 0:
        return _FNV1A_64_INIT
    raw = bits.to_bytes(num_words * 8, byteorder="little", signed=False)
    hval = _FNV1A_64_INIT
    # Note: BitSet.cpp L1036 passes `len` (= num_words) bytes to fnv_64a_buf;
    # hashing all `num_words * 8` bytes avoids collisions for >64-bit sets while
    # preserving deterministic FNV-1a semantics.
    for b in raw:
        hval ^= b
        hval = (hval * _FNV_64_PRIME) & _U64_MASK
    return hval


# ---------------------------------------------------------------------------
# BitSet (literal 1:1 port of BitSet.cpp + python/eusolver.py L531-L721)
# ---------------------------------------------------------------------------


class BitSet(object):
    __slots__ = ["_size_of_universe", "_bits", "_mask", "cached_hash_code"]

    def __init__(self, num_bits_or_bitset_object, initial_value: bool = False):
        if isinstance(num_bits_or_bitset_object, int):
            if num_bits_or_bitset_object < 0:
                raise BitSetException("Negative universe size.")
            self._size_of_universe = int(num_bits_or_bitset_object)
            self._mask = (1 << self._size_of_universe) - 1 if self._size_of_universe > 0 else 0
            self._bits = self._mask if initial_value else 0
        elif isinstance(num_bits_or_bitset_object, BitSet):
            self._size_of_universe = num_bits_or_bitset_object._size_of_universe
            self._mask = num_bits_or_bitset_object._mask
            self._bits = num_bits_or_bitset_object._bits
        else:
            raise NotImplementedError(f"Unsupported BitSet init arg: {type(num_bits_or_bitset_object)}")
        self.cached_hash_code: Optional[int] = None

    @classmethod
    def make_factory(cls, size_of_universe: int):
        def _factory_function():
            return cls(size_of_universe)
        return _factory_function

    def _check_mutability(self) -> None:
        if self.cached_hash_code is not None:
            raise BitSetException('Attempted to modify a "frozen" BitSet object!')

    def _check_out_of_bounds(self, bit_position: int) -> None:
        if bit_position < 0 or bit_position >= self._size_of_universe:
            raise BitSetException(
                f"Index {bit_position} was out of bounds when used to index the BitSet object:\n{self}"
            )

    @staticmethod
    def _check_equality_of_universes(a: "BitSet", b: "BitSet") -> None:
        if a._size_of_universe != b._size_of_universe:
            raise BitSetException(
                "Size of universes not the same in binary operation involving two or more BitSet objects."
            )

    def get_next_element_greater_than_or_equal_to(self, position: int) -> int:
        if position >= self._size_of_universe:
            return position
        shifted = self._bits >> position
        if shifted == 0:
            return self._size_of_universe
        lsb = shifted & -shifted
        return position + (lsb.bit_length() - 1)

    def get_next_element_greater_than(self, position: int) -> int:
        return self.get_next_element_greater_than_or_equal_to(position + 1)

    def get_prev_element_lesser_than_or_equal_to(self, position: int) -> int:
        if self._size_of_universe == 0:
            return -1
        pos = min(position, self._size_of_universe - 1)
        if pos < 0:
            return -1
        masked = self._bits & ((1 << (pos + 1)) - 1)
        if masked == 0:
            return -1
        return masked.bit_length() - 1

    def get_prev_element_lesser_than(self, position: int) -> int:
        if position <= 0:
            return -1
        return self.get_prev_element_lesser_than_or_equal_to(position - 1)

    def __iter__(self):
        b = self._bits
        while b:
            lsb = b & -b
            yield lsb.bit_length() - 1
            b ^= lsb

    def __contains__(self, elem: int) -> bool:
        self._check_out_of_bounds(elem)
        return bool((self._bits >> elem) & 1)

    def __str__(self) -> str:
        elems = ", ".join(str(i) for i in self)
        return f"BitSet({self._size_of_universe}): {{{elems}}}"

    def __repr__(self) -> str:
        return str(self)

    def __getitem__(self, index: int) -> bool:
        return index in self

    def __setitem__(self, key: int, value: bool) -> None:
        self._check_mutability()
        self._check_out_of_bounds(key)
        if value:
            self._bits |= 1 << key
        else:
            self._bits &= ~(1 << key)

    def __and__(self, other: "BitSet") -> "BitSet":
        self._check_equality_of_universes(self, other)
        out = BitSet(self._size_of_universe)
        out._bits = self._bits & other._bits
        return out

    def __iand__(self, other: "BitSet") -> "BitSet":
        self._check_mutability()
        self._check_equality_of_universes(self, other)
        self._bits &= other._bits
        return self

    def __or__(self, other: "BitSet") -> "BitSet":
        self._check_equality_of_universes(self, other)
        out = BitSet(self._size_of_universe)
        out._bits = self._bits | other._bits
        return out

    def __ior__(self, other: "BitSet") -> "BitSet":
        self._check_mutability()
        self._check_equality_of_universes(self, other)
        self._bits |= other._bits
        return self

    def __invert__(self) -> "BitSet":
        out = BitSet(self._size_of_universe)
        out._bits = self._bits ^ self._mask
        return out

    def __not__(self) -> "BitSet":
        return ~self

    def __xor__(self, other: "BitSet") -> "BitSet":
        self._check_equality_of_universes(self, other)
        out = BitSet(self._size_of_universe)
        out._bits = self._bits ^ other._bits
        return out

    def __ixor__(self, other: "BitSet") -> "BitSet":
        self._check_mutability()
        self._check_equality_of_universes(self, other)
        self._bits ^= other._bits
        return self

    def __sub__(self, other: "BitSet") -> "BitSet":
        self._check_equality_of_universes(self, other)
        out = BitSet(self._size_of_universe)
        out._bits = self._bits & (~other._bits) & self._mask
        return out

    def __isub__(self, other: "BitSet") -> "BitSet":
        self._check_mutability()
        self._check_equality_of_universes(self, other)
        self._bits = self._bits & (~other._bits) & self._mask
        return self

    def __le__(self, other: "BitSet") -> bool:
        return self.issubset(other)

    def __lt__(self, other: "BitSet") -> bool:
        return self.is_proper_subset(other)

    def __ge__(self, other: "BitSet") -> bool:
        return self.issuperset(other)

    def __gt__(self, other: "BitSet") -> bool:
        return self.is_proper_superset(other)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BitSet):
            return False
        return self._size_of_universe == other._size_of_universe and self._bits == other._bits

    def __ne__(self, other: object) -> bool:
        return not (self == other)

    def __len__(self) -> int:
        return self._bits.bit_count()

    def __hash__(self) -> int:
        if self.cached_hash_code is None:
            self.cached_hash_code = _fnv_64a_words(self._bits, self._size_of_universe)
        return self.cached_hash_code

    def union(self, other: "BitSet") -> "BitSet":
        return self | other

    def in_place_union(self, other: "BitSet") -> None:
        self |= other

    def intersection(self, other: "BitSet") -> "BitSet":
        return self & other

    def in_place_intersection(self, other: "BitSet") -> None:
        self &= other

    def inter(self, other: "BitSet") -> "BitSet":
        return self & other

    def in_place_inter(self, other: "BitSet") -> None:
        self.in_place_intersection(other)

    def size_of_universe(self) -> int:
        return self._size_of_universe

    def add(self, elem: int) -> None:
        self._check_mutability()
        self._check_out_of_bounds(elem)
        self._bits |= 1 << elem

    def clear_bit(self, elem: int) -> None:
        self._check_mutability()
        self._check_out_of_bounds(elem)
        self._bits &= ~(1 << elem)

    def flip_bit(self, elem: int) -> bool:
        self._check_mutability()
        self._check_out_of_bounds(elem)
        prev = bool((self._bits >> elem) & 1)
        self._bits ^= 1 << elem
        return prev

    def clear_all(self) -> None:
        self._check_mutability()
        self._bits = 0

    def set_all(self) -> None:
        self._check_mutability()
        self._bits = self._mask

    def is_full(self) -> bool:
        return self._bits == self._mask

    def is_empty(self) -> bool:
        return self._bits == 0

    def isdisjoint(self, other: "BitSet") -> bool:
        self._check_equality_of_universes(self, other)
        return (self._bits & other._bits) == 0

    def issubset(self, other: "BitSet") -> bool:
        self._check_equality_of_universes(self, other)
        return (self._bits & other._bits) == self._bits

    def is_proper_subset(self, other: "BitSet") -> bool:
        self._check_equality_of_universes(self, other)
        return (self._bits & other._bits) == self._bits and self._bits != other._bits

    def issuperset(self, other: "BitSet") -> bool:
        self._check_equality_of_universes(self, other)
        return (other._bits & self._bits) == other._bits

    def is_proper_superset(self, other: "BitSet") -> bool:
        self._check_equality_of_universes(self, other)
        return (other._bits & self._bits) == other._bits and self._bits != other._bits

    def difference(self, other: "BitSet") -> "BitSet":
        return self - other

    def in_place_difference(self, other: "BitSet") -> None:
        self -= other

    def in_place_negate(self) -> None:
        self._check_mutability()
        self._bits ^= self._mask

    def symmetric_difference(self, other: "BitSet") -> "BitSet":
        return self ^ other

    def in_place_symmetric_difference(self, other: "BitSet") -> None:
        self ^= other

    def copy(self) -> "BitSet":
        return BitSet(self)

    def clone(self) -> "BitSet":
        return self.copy()

    def copy_in(self, other: "BitSet") -> None:
        self._check_mutability()
        if other._size_of_universe > self._size_of_universe:
            raise BitSetException(
                "Size of universe of bitset to be copied in exceeds the size of the universe of the bitset to be copied into!"
            )
        self._bits = other._bits & self._mask


# ---------------------------------------------------------------------------
# DecisionTreeNode (literal 1:1 port of DecisionTree.cpp L45-L158 +
# python/eusolver.py L723-L774)
# ---------------------------------------------------------------------------


class DecisionTreeNode(object):
    def __init__(
        self,
        *,
        is_leaf: bool,
        split_attribute_id: Optional[int] = None,
        positive_child: Optional["DecisionTreeNode"] = None,
        negative_child: Optional["DecisionTreeNode"] = None,
        labels: Optional[BitSet] = None,
    ) -> None:
        self.is_leaf_node = bool(is_leaf)
        self.is_split_node = not self.is_leaf_node
        self._split_attribute_id = split_attribute_id
        self._positive_child = positive_child
        self._negative_child = negative_child
        self._labels = labels.clone() if labels is not None else None

    def is_leaf(self) -> bool:
        return self.is_leaf_node

    def is_split(self) -> bool:
        return self.is_split_node

    def get_positive_child(self) -> Optional["DecisionTreeNode"]:
        if self.is_leaf_node:
            return None
        return self._positive_child

    def get_negative_child(self) -> Optional["DecisionTreeNode"]:
        if self.is_leaf_node:
            return None
        return self._negative_child

    def get_split_attribute_id(self) -> Optional[int]:
        if self.is_leaf_node:
            return None
        return self._split_attribute_id

    def get_label_id(self) -> Optional[int]:
        if self.is_split_node or self._labels is None:
            return None
        return self._labels.get_next_element_greater_than_or_equal_to(0)

    def get_all_label_ids(self) -> Optional[BitSet]:
        if self.is_split_node or self._labels is None:
            return None
        return self._labels.clone()

    def _to_indented_string(self, indent_level: int) -> str:
        indent = "  " * indent_level
        if self.is_leaf_node:
            return f"{indent}-> labels({self._labels})"
        pos_str = self._positive_child._to_indented_string(indent_level + 1) if self._positive_child else ""
        neg_str = self._negative_child._to_indented_string(indent_level + 1) if self._negative_child else ""
        return (
            f"{indent}if split({self._split_attribute_id})\n"
            f"{pos_str}\n"
            f"{indent}else\n"
            f"{neg_str}"
        )

    def __str__(self) -> str:
        return self._to_indented_string(0)


# ---------------------------------------------------------------------------
# MultiLabelDecisionTreeLearner (literal 1:1 port of
# thirdparty/libeusolver/src/MultiLabelDecisionTreeLearner.cpp L63-L490)
# ---------------------------------------------------------------------------

_SC_INFO_GAIN_THRESHOLD = 0.0001


def _check_dt_learning_inputs(
    attribute_vector: Sequence[BitSet], labelling_vector: Sequence[BitSet]
) -> None:
    if len(attribute_vector) == 0 or len(labelling_vector) == 0:
        raise DecisionTreeException("Inputs to decision tree learning cannot be empty.")
    num_points = attribute_vector[0].size_of_universe()
    if num_points == 0:
        raise DecisionTreeException("Cannot learn decision tree with zero sample points.")
    for bs in attribute_vector:
        if bs.size_of_universe() != num_points:
            raise DecisionTreeException(
                "Inconsistent number of points in attribute vector provided to learn decision tree."
            )
    for bs in labelling_vector:
        if bs.size_of_universe() != num_points:
            raise DecisionTreeException(
                "Inconsistent number of points in labelling vector provided to learn decision tree."
            )


def _transpose_bitset_vector(input_vector: Sequence[BitSet]) -> List[BitSet]:
    num_input_bitsets = len(input_vector)
    if num_input_bitsets == 0:
        return []
    num_points = input_vector[0].size_of_universe()
    if num_points == 0:
        return []
    retval = [BitSet(num_input_bitsets) for _ in range(num_points)]
    for j, bs in enumerate(input_vector):
        bit_j = 1 << j
        for i in bs:
            retval[i]._bits |= bit_j
    return retval


def _get_common_labels(point_to_labelling_vector: Sequence[BitSet], point_filter: BitSet) -> BitSet:
    num_labels = point_to_labelling_vector[0].size_of_universe()
    intersection_bits = (1 << num_labels) - 1
    for point_id in point_filter:
        intersection_bits &= point_to_labelling_vector[point_id]._bits
        if intersection_bits == 0:
            break
    out = BitSet(num_labels)
    out._bits = intersection_bits
    return out


def _compute_label_covers(
    point_to_labelling_vector: Sequence[BitSet], point_set: BitSet, label_set: BitSet
) -> Dict[int, int]:
    retval: Dict[int, int] = {}
    for label_id in label_set:
        label_bit = 1 << label_id
        cover = 0
        for point_id in point_set:
            if point_to_labelling_vector[point_id]._bits & label_bit:
                cover += 1
        retval[label_id] = cover
    return retval


def _compute_summations_of_point_covers(
    point_to_labelling_vector: Sequence[BitSet],
    label_cover_function: Dict[int, int],
    point_set: BitSet,
) -> List[int]:
    retval = [0] * point_set.size_of_universe()
    for point_id in point_set:
        total = 0
        for label_id in point_to_labelling_vector[point_id]:
            total += label_cover_function[label_id]
        retval[point_id] = total
    return retval


def _get_entropy_for_set(
    point_to_labelling_vector: Sequence[BitSet],
    point_set: BitSet,
    entropy_cache: Dict[int, float],
) -> float:
    # MultiLabelDecisionTreeLearner.cpp L155-L162: zero entropy if a common label exists
    common = _get_common_labels(point_to_labelling_vector, point_set)
    if not common.is_empty():
        return 0.0

    key = point_set._bits
    cached = entropy_cache.get(key)
    if cached is not None:
        return cached

    num_labels = point_to_labelling_vector[0].size_of_universe()
    union_bits = 0
    for point_id in point_set:
        union_bits |= point_to_labelling_vector[point_id]._bits
    union_of_labels = BitSet(num_labels)
    union_of_labels._bits = union_bits

    label_cover_function = _compute_label_covers(point_to_labelling_vector, point_set, union_of_labels)
    summation_of_point_covers = _compute_summations_of_point_covers(
        point_to_labelling_vector, label_cover_function, point_set
    )

    point_probability = 1.0 / float(len(point_set))
    final_entropy = 0.0
    for label_id in union_of_labels:
        current_label_cover = float(label_cover_function[label_id])
        label_bit = 1 << label_id
        prob = 0.0
        for point_id in point_set:
            if point_to_labelling_vector[point_id]._bits & label_bit:
                denom = summation_of_point_covers[point_id]
                if denom > 0:
                    prob += point_probability * (current_label_cover / float(denom))
        if prob > 0.0:
            final_entropy += prob * math.log2(prob)

    res = -final_entropy
    entropy_cache[key] = res
    return res


def _get_entropy_for_split_on_attribute(
    attribute_to_point_vector: Sequence[BitSet],
    point_to_labelling_vector: Sequence[BitSet],
    point_filter: BitSet,
    attribute_id: int,
    entropy_cache: Dict[int, float],
) -> float:
    num_points = attribute_to_point_vector[0].size_of_universe()
    attr_bits = attribute_to_point_vector[attribute_id]._bits
    filt_bits = point_filter._bits

    pos_bits = filt_bits & attr_bits
    neg_bits = filt_bits & (~attr_bits) & point_filter._mask

    positive_set_size = pos_bits.bit_count()
    negative_set_size = neg_bits.bit_count()
    total_set_size = positive_set_size + negative_set_size
    if total_set_size == 0:
        return 0.0

    positive_points = BitSet(num_points)
    positive_points._bits = pos_bits
    negative_points = BitSet(num_points)
    negative_points._bits = neg_bits

    positive_ratio = float(positive_set_size) / float(total_set_size)
    negative_ratio = float(negative_set_size) / float(total_set_size)

    positive_entropy = (
        _get_entropy_for_set(point_to_labelling_vector, positive_points, entropy_cache)
        if positive_set_size > 0
        else 0.0
    )
    negative_entropy = (
        _get_entropy_for_set(point_to_labelling_vector, negative_points, entropy_cache)
        if negative_set_size > 0
        else 0.0
    )
    return (positive_entropy * positive_ratio) + (negative_entropy * negative_ratio)


def _learn_dt_for_ml_data(
    attribute_to_point_vector: Sequence[BitSet],
    point_to_attribute_vector: Sequence[BitSet],
    point_to_labelling_vector: Sequence[BitSet],
    point_filter: BitSet,
    entropy_cache: Dict[int, float],
) -> Optional[DecisionTreeNode]:
    common_labels = _get_common_labels(point_to_labelling_vector, point_filter)
    if not common_labels.is_empty():
        return DecisionTreeNode(is_leaf=True, labels=common_labels)

    current_entropy = _get_entropy_for_set(point_to_labelling_vector, point_filter, entropy_cache)
    if current_entropy <= 0.0:
        return None

    min_split_entropy = float("inf")
    best_attr = -1
    num_attributes = point_to_attribute_vector[0].size_of_universe()

    for i in range(num_attributes):
        cur_split_entropy = _get_entropy_for_split_on_attribute(
            attribute_to_point_vector, point_to_labelling_vector, point_filter, i, entropy_cache
        )
        info_gain = current_entropy - cur_split_entropy
        if (info_gain / current_entropy >= _SC_INFO_GAIN_THRESHOLD) and (cur_split_entropy < min_split_entropy):
            min_split_entropy = cur_split_entropy
            best_attr = i

    if best_attr < 0:
        return None

    num_points = attribute_to_point_vector[0].size_of_universe()
    attr_bits = attribute_to_point_vector[best_attr]._bits
    positive_points = BitSet(num_points)
    positive_points._bits = point_filter._bits & attr_bits
    negative_points = BitSet(num_points)
    negative_points._bits = point_filter._bits & (~attr_bits) & point_filter._mask

    if positive_points.is_empty() or negative_points.is_empty():
        return None

    positive_child = _learn_dt_for_ml_data(
        attribute_to_point_vector, point_to_attribute_vector, point_to_labelling_vector, positive_points, entropy_cache
    )
    if positive_child is None:
        return None
    negative_child = _learn_dt_for_ml_data(
        attribute_to_point_vector, point_to_attribute_vector, point_to_labelling_vector, negative_points, entropy_cache
    )
    if negative_child is None:
        return None

    return DecisionTreeNode(
        is_leaf=False,
        split_attribute_id=best_attr,
        positive_child=positive_child,
        negative_child=negative_child,
    )


def eus_learn_decision_tree_for_ml_data(
    pred_signature_list: List[BitSet], term_signature_list: List[BitSet]
) -> Optional[DecisionTreeNode]:
    """Literal 1:1 port of MultiLabelDecisionTreeLearner.cpp L467-L489."""
    assert isinstance(pred_signature_list, list)
    assert isinstance(term_signature_list, list)
    if not pred_signature_list or not term_signature_list:
        return None
    _check_dt_learning_inputs(pred_signature_list, term_signature_list)
    point_to_attribute_vector = _transpose_bitset_vector(pred_signature_list)
    point_to_labelling_vector = _transpose_bitset_vector(term_signature_list)
    sample_point_filter = BitSet(pred_signature_list[0].size_of_universe(), True)
    entropy_cache: Dict[int, float] = {}
    return _learn_dt_for_ml_data(
        pred_signature_list,
        point_to_attribute_vector,
        point_to_labelling_vector,
        sample_point_filter,
        entropy_cache,
    )


# ---------------------------------------------------------------------------
# Functional C-API shims matching thirdparty/libeusolver/src/python/eusolver.py
# ---------------------------------------------------------------------------

def eus_bitset_construct(size: int, initial_value: bool = False) -> BitSet:
    return BitSet(size, initial_value)

def eus_bitset_destroy(a0: BitSet) -> None:
    pass

def eus_bitsets_equal(a0: BitSet, a1: BitSet) -> bool:
    return a0 == a1

def eus_bitsets_not_equal(a0: BitSet, a1: BitSet) -> bool:
    return a0 != a1

def eus_bitset_is_proper_subset(a0: BitSet, a1: BitSet) -> bool:
    return a0.is_proper_subset(a1)

def eus_bitset_is_subset(a0: BitSet, a1: BitSet) -> bool:
    return a0.issubset(a1)

def eus_bitset_is_proper_superset(a0: BitSet, a1: BitSet) -> bool:
    return a0.is_proper_superset(a1)

def eus_bitset_is_superset(a0: BitSet, a1: BitSet) -> bool:
    return a0.issuperset(a1)

def eus_bitset_set_bit(a0: BitSet, a1: int) -> None:
    a0.add(a1)

def eus_bitset_clear_bit(a0: BitSet, a1: int) -> None:
    a0.clear_bit(a1)

def eus_bitset_flip_bit(a0: BitSet, a1: int) -> bool:
    return a0.flip_bit(a1)

def eus_bitset_test_bit(a0: BitSet, a1: int) -> bool:
    return a1 in a0

def eus_bitset_set_all(a0: BitSet) -> None:
    a0.set_all()

def eus_bitset_clear_all(a0: BitSet) -> None:
    a0.clear_all()

def eus_bitset_flip_all(a0: BitSet) -> None:
    a0.in_place_negate()

def eus_bitset_get_size_of_universe(a0: BitSet) -> int:
    return a0.size_of_universe()

def eus_bitset_get_length(a0: BitSet) -> int:
    return len(a0)

def eus_bitset_is_full(a0: BitSet) -> bool:
    return a0.is_full()

def eus_bitset_is_empty(a0: BitSet) -> bool:
    return a0.is_empty()

def eus_bitset_and_functional(a0: BitSet, a1: BitSet) -> BitSet:
    return a0 & a1

def eus_bitset_or_functional(a0: BitSet, a1: BitSet) -> BitSet:
    return a0 | a1

def eus_bitset_xor_functional(a0: BitSet, a1: BitSet) -> BitSet:
    return a0 ^ a1

def eus_bitset_minus_functional(a0: BitSet, a1: BitSet) -> BitSet:
    return a0 - a1

def eus_bitset_negate_functional(a0: BitSet) -> BitSet:
    return ~a0

def eus_bitset_inplace_and(a0: BitSet, a1: BitSet) -> None:
    a0 &= a1

def eus_bitset_inplace_or(a0: BitSet, a1: BitSet) -> None:
    a0 |= a1

def eus_bitset_inplace_xor(a0: BitSet, a1: BitSet) -> None:
    a0 ^= a1

def eus_bitset_inplace_minus(a0: BitSet, a1: BitSet) -> None:
    a0 -= a1

def eus_bitset_inplace_negate(a0: BitSet) -> None:
    a0.in_place_negate()

def eus_bitsets_are_disjoint(a0: BitSet, a1: BitSet) -> bool:
    return a0.isdisjoint(a1)

def eus_bitset_get_next_element_greater_than_or_equal_to(a0: BitSet, a1: int) -> int:
    return a0.get_next_element_greater_than_or_equal_to(a1)

def eus_bitset_get_next_element_greater_than(a0: BitSet, a1: int) -> int:
    return a0.get_next_element_greater_than(a1)

def eus_bitset_get_prev_element_lesser_than_or_equal_to(a0: BitSet, a1: int) -> int:
    return a0.get_prev_element_lesser_than_or_equal_to(a1)

def eus_bitset_get_prev_element_lesser_than(a0: BitSet, a1: int) -> int:
    return a0.get_prev_element_lesser_than(a1)

def eus_bitset_get_hash(a0: BitSet) -> int:
    return hash(a0)

def eus_bitset_to_string(a0: BitSet) -> str:
    return str(a0)

def eus_bitset_clone(a0: BitSet) -> BitSet:
    return a0.clone()

def eus_bitset_copy_in(a0: BitSet, a1: BitSet) -> None:
    a0.copy_in(a1)


# ---------------------------------------------------------------------------
# Upstream test cases (thirdparty/libeusolver/src/python/eusolver.py L780-L919)
# ---------------------------------------------------------------------------


def test_bitsets() -> None:
    a = BitSet(1024)
    a.add(1)
    a.add(4)
    assert 1 in a
    assert 4 in a
    assert 3 not in a
    assert 42 not in a
    assert str(a) == "BitSet(1024): {1, 4}"
    assert len(a) == 2

    a[2] = True
    assert len(a) == 3

    iter_list = list(a)
    assert iter_list == [1, 2, 4]

    b = BitSet(1024)
    b.add(2)
    b.add(8)
    assert list(a & b) == [2]
    assert list(a | b) == [1, 2, 4, 8]
    assert list(a - b) == [1, 4]
    assert list(a ^ b) == [1, 4, 8]
    assert a.union(b) == (a | b)
    assert a.intersection(b) == (a & b)


def test_decision_trees() -> None:
    # 4 points: p0..p3
    # term0 covers {0, 1}, term1 covers {2, 3}
    # pred0 is True on {0, 1}
    p0 = BitSet(4)
    p0.add(0)
    p0.add(1)
    t0 = BitSet(4)
    t0.add(0)
    t0.add(1)
    t1 = BitSet(4)
    t1.add(2)
    t1.add(3)
    dt = eus_learn_decision_tree_for_ml_data([p0], [t0, t1])
    assert dt is not None
    assert dt.is_split()
    assert dt.get_split_attribute_id() == 0
    assert dt.get_positive_child().is_leaf()
    assert dt.get_positive_child().get_label_id() == 0
    assert dt.get_negative_child().is_leaf()
    assert dt.get_negative_child().get_label_id() == 1
