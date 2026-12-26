"""Python mirror of `edu.utexas.hunter.model` data classes referenced by upstream SyPet
(`SootUtil.java`, `Sketcher.java`, `SyPetService.java`, `SynthUtil.java`).

Provides `CustomField`, `CustomMethod`, `CustomType`, and `DbItem` with full getter/setter parity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional


@dataclass
class CustomField:
    name: str = ""
    type: str = ""

    def get_name(self) -> str:
        return self.name

    getName = get_name

    def get_type(self) -> str:
        return self.type

    getType = get_type


@dataclass
class CustomMethod:
    name: str = ""
    declared_class: str = ""
    ret_type: str = "void"
    params: List[str] = field(default_factory=list)
    signature: str = ""
    is_constructor: bool = False
    is_static_method: bool = False
    is_public: bool = True
    # Python runtime binding metadata (not present in Java Soot, enables direct Python execution)
    py_callable: Optional[Callable[..., Any]] = None
    py_module: str = ""
    py_qualname: str = ""
    py_call_target: str = ""
    is_builtin_fn: bool = False
    is_module_fn: bool = False
    is_property: bool = False
    is_operator: bool = False
    operator_template: str = ""

    def get_name(self) -> str:
        return self.name

    getName = get_name

    def set_name(self, name: str) -> None:
        self.name = name

    setName = set_name

    def get_declared_class(self) -> str:
        return self.declared_class

    getDeclaredClass = get_declared_class

    def set_declared_class(self, cls_name: str) -> None:
        self.declared_class = cls_name

    setDeclaredClass = set_declared_class

    def get_ret_type(self) -> str:
        return self.ret_type

    getRetType = get_ret_type

    def set_ret_type(self, ret_type: str) -> None:
        self.ret_type = ret_type

    setRetType = set_ret_type

    def get_params(self) -> List[str]:
        return self.params

    getParams = get_params

    def set_params(self, params: List[str]) -> None:
        self.params = list(params)

    setParams = set_params

    def get_signature(self) -> str:
        return self.signature

    getSignature = get_signature

    def set_signature(self, sig: str) -> None:
        self.signature = sig

    setSignature = set_signature

    def isConstructor(self) -> bool:
        return self.is_constructor

    def setConstructor(self, val: bool) -> None:
        self.is_constructor = bool(val)

    def isStaticMethod(self) -> bool:
        return self.is_static_method

    def setStaticMethod(self, val: bool) -> None:
        self.is_static_method = bool(val)

    def getParameterCount(self) -> int:
        return len(self.params)


@dataclass
class CustomType:
    name: str = ""
    fields: List[CustomField] = field(default_factory=list)
    methods: List[CustomMethod] = field(default_factory=list)

    def get_name(self) -> str:
        return self.name

    getName = get_name

    def set_name(self, name: str) -> None:
        self.name = name

    setName = set_name

    def get_fields(self) -> List[CustomField]:
        return self.fields

    getFields = get_fields

    def get_methods(self) -> List[CustomMethod]:
        return self.methods

    getMethods = get_methods

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CustomType):
            return False
        return self.name == other.name

    def __hash__(self) -> int:
        return hash(self.name)


@dataclass
class DbItem:
    class_name: str = ""
    name: str = ""
    static: bool = False

    def get_class_name(self) -> str:
        return self.class_name

    getClassName = get_class_name

    def get_name(self) -> str:
        return self.name

    getName = get_name

    def is_static(self) -> bool:
        return self.static

    isStatic = is_static
