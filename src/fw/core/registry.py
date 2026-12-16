from collections.abc import Callable
from typing import Any, TypeVar

T = TypeVar("T", bound=Callable[..., Any])


class Registry:
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: dict[str, Callable[..., Any]] = {}

    def register(self, name: str) -> Callable[[T], T]:
        def install(item: T) -> T:
            if not name or name in self._items or not callable(item):
                raise ValueError(f"{self.kind}: неверное или повторное имя {name}")
            self._items[name] = item
            return item

        return install

    def get(self, name: str) -> Callable[..., Any]:
        if name not in self._items:
            raise ValueError(f"{self.kind}: нет регистрации {name}")
        return self._items[name]

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._items))


sources = Registry("Источник")
features = Registry("Индикатор")
strategies = Registry("Стратегия")
metrics = Registry("Метрика")
rules = Registry("Правило")
