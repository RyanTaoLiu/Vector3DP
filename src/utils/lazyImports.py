from __future__ import annotations
import importlib, sys, types
from types import ModuleType
from typing import Dict, Any


class _LazyMod(types.ModuleType):
    """代理模块：第一次访问其属性时才真正 import"""
    def __init__(self, modname: str):
        super().__init__(modname)
        self.__module_name = modname
        self.__real: ModuleType | None = None

    def _load(self) -> ModuleType:
        if self.__real is None:
            self.__real = importlib.import_module(self.__module_name)
            # 将真实模块属性拷贝进代理，提高后续访问速度
            self.__dict__.update(self.__real.__dict__)
        return self.__real

    def __getattr__(self, item: str) -> Any:          # type: ignore[override]
        return getattr(self._load(), item)


class _LazyAttr:
    """代理对象：第一次被访问（或调用）时 import module 并取其属性"""
    __slots__ = ("_modname", "_attr", "_real")

    def __init__(self, modname: str, attr: str):
        self._modname = modname
        self._attr = attr
        self._real: Any | None = None

    def _load(self) -> Any:
        if self._real is None:
            module = importlib.import_module(self._modname)
            try:
                self._real = getattr(module, self._attr)
            except AttributeError as e:
                raise RuntimeError(
                    f"模块 '{self._modname}' 不含属性 '{self._attr}'"
                ) from e
        return self._real

    # ① 作为可调用（函数 / 类）时
    def __call__(self, *args, **kw):
        return self._load()(*args, **kw)

    # ② 作为其它对象使用时（如 isinstance / 取属性）
    def __getattr__(self, item):
        return getattr(self._load(), item)

    def __repr__(self) -> str:          # 方便调试
        return f"<LazyAttr {self._modname}:{self._attr} loaded={self._real is not None}>"


def require(ns: Dict[str, Any], **aliases: str) -> None:
    """
    将惰性对象注入到调用者的 namespace.

    参数：
        ns       —— 通常传 `globals()`
        aliases  —— 形如 key='module.path'  或  key='module.path:attr'

    示例：
        require(globals(),
                pv='pyvista',                         # 懒加载模块
                remesh='algorithms.utils.remesh:remesh')  # 懒加载函数
    """
    for alias, spec in aliases.items():
        if alias in ns:
            return
            # raise RuntimeError(f"name '{alias}' already defined in namespace")

        if ":" in spec:                 # 模块内的对象
            modname, attr = spec.split(":", 1)
            ns[alias] = _LazyAttr(modname, attr)
        else:                           # 整个模块
            ns[alias] = _LazyMod(spec)