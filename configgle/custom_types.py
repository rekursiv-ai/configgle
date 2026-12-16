"""Custom types for config module."""

# ``ty`` type system feature overview: https://github.com/astral-sh/ty/issues/1889.

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Protocol,
    Self,
    override,
    runtime_checkable,
)
from typing_extensions import TypedDict, TypeVar


if TYPE_CHECKING:
    from collections.abc import Callable

    import dataclasses


__all__ = [
    "Configurable",
    "DataclassLike",
    "DefersCall",
    "Finalizeable",
    "HasConfig",
    "HasRelaxedConfig",
    "LateBound",
    "Makeable",
    "MutableNamespace",
    "PformatOptions",
    "RelaxedConfigurable",
    "RelaxedMakeable",
]


class PformatOptions(TypedDict, total=False, closed=True):
    """Optional keyword arguments accepted by config pretty formatting."""

    indent: int
    width: int
    depth: int | None
    compact: bool
    sort_dicts: bool
    underscore_numbers: bool
    finalize: bool
    mask_memory_addresses: bool
    extra_compact: bool
    continuation_pipe: int | None
    hide_default_values: bool
    short_sequence_max_width: int


@runtime_checkable
class Finalizeable(Protocol):
    """Non-generic protocol for isinstance checks in finalize_value.

    Using the generic Makeable protocol in isinstance causes basedpyright to
    leak Unknown into the negative branch. This simple non-generic protocol
    avoids that issue.
    """

    def finalize(self) -> Self:
        """Finalize."""
        ...


@runtime_checkable
class DefersCall(Protocol):
    """A config that stands for a call, rendered as that call."""

    def deferred_call(self) -> tuple[object, list[object], dict[str, object]]:
        """Return the callable, its positional arguments, and its keyword arguments."""
        ...


class LateBound:
    """A built object that needs a sibling it could not see at construction.

    A config is hermetic, so an object built from one knows nothing of its
    neighbours. ``make`` closes that gap once: after the OUTERMOST build
    completes it walks the built tree and calls ``bind(root)`` on every
    implementer, passing the root object. The implementer holds a configured
    accessor (a dotted path, say) and applies it to ``root`` itself; a parent
    writes no line, and the reference may point at something built later.

    Root-relative, by construction: ``make`` never learns which object built
    which, so a path names where the target lives in the outermost tree.

    A nominal base, NOT a ``runtime_checkable`` Protocol: ``isinstance`` on a
    runtime-checkable protocol tests member NAMES only, so every object with an
    unrelated ``bind`` matched -- a live ``socket`` has ``bind(address)``, and
    the walk called ``sock.bind(root)``. Subclassing is the opt-in.
    """

    def bind(self, root: object) -> None:
        """Wire this object to the finished tree rooted at ``root``.

        Args:
          root: Root.

        """
        del root
        raise NotImplementedError


@runtime_checkable
class MutableNamespace(Protocol):
    """Non-generic protocol for isinstance checks on dynamic-attribute configs.

    InlineConfig and PartialConfig support dynamic attribute access via
    __getattr__. However, isinstance(x, PartialConfig) narrows to
    PartialConfig[Unknown] in basedpyright, causing reportUnknownMemberType
    warnings. This non-generic protocol avoids that::

        assert isinstance(some.field, MutableNamespace)  # E.g., some.field is a PartialConfig.
        some.field.lr = 0.1  # No warning and no suppression needed.

    """

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401 -- the dynamic-attribute hook; its result is unknowable by construction.  # pyright: ignore[reportAny,reportExplicitAny] -- The dynamic-attribute hook; its result is unknowable by construction.
        """Get a dynamic attribute."""
        ...

    @override
    def __setattr__(self, name: str, value: object) -> None:
        """Set a dynamic attribute."""
        ...


_T_co = TypeVar("_T_co", covariant=True, default=object)
_T = TypeVar("_T")


# ``class`` _DataclassParamsProtocol(Protocol):
#     """Protocol for dataclasses._DataclassParams (private, Python 3.10+)."""
#
#     init: bool
#     repr: bool
#     eq: bool
#     order: bool
#     unsafe_hash: bool
#     frozen: bool
#     match_args: bool  # Python 3.10+
#     kw_only: bool  # Python 3.10+
#     slots: bool  # Python 3.10+
#     weakref_slot: bool  # Python 3.11+.


@runtime_checkable
class DataclassLike(Protocol):
    """Protocol for objects that behave like dataclasses."""

    __dataclass_fields__: ClassVar[dict[str, dataclasses.Field[object]]]
    # __dataclass_params__: ClassVar[_DataclassParamsProtocol]  # Python 3.10+
    # __match_args__: ClassVar[tuple[str, ...]]  # When match_args=True (default)


@runtime_checkable
class Makeable(Protocol[_T_co]):
    """Protocol for config-like objects.

    Requires the ``make()``/``finalize()``/``update()`` methods *and* the
    ``_finalized`` and ``parent_class`` members declared below, so
    ``isinstance(obj, Makeable)`` is False for a class that defines only the
    three methods.
    """

    # Read-only: implementers store `_finalized` however they like (a writable
    # slot on `Maker`, a mutable dataclass field on `InlineConfig`, or a frozen
    # dataclass field). Configgle only ever *writes* it on concrete types (via
    # `object.__setattr__`, which also bypasses frozen), never through a
    # `Makeable`-typed variable, so a writable member would falsely reject
    # frozen configs (`frozen=True` Figs) without buying any real capability.
    @property
    def _finalized(self) -> bool: ...

    @property
    def is_finalized(self) -> bool:
        """Whether ``finalize`` has run on this config."""
        ...

    # Ideally this would be a read-only class attribute -- covariant and
    # accessible on both class and instance. Python's type system has no such
    # concept, so we pick @property (covariant, instance-only) over the
    # alternatives:
    #   - ClassVar: class-accessible but invariant (breaks Makeable[Derived]
    #     assignable to Makeable[Base]).
    #   - Custom descriptor with __get__: works on concrete classes but pyright
    #     doesn't resolve __get__ during protocol structural matching.
    #   - Final: can't combine with ClassVar or use in protocols.
    # The tradeoff is that type[Makeable[X]].parent_class doesn't work
    # through protocol-typed variables. Use a cast for that rare case.
    # `type[_T_co]` alone fails a config whose `make()` returns a builder
    # (`_T_co = Callable[..., X]`): `type[Callable[...]]` is not a type. Without
    # it, basedpyright cannot solve `_T_co` from a constructor such as `tuple`.
    @property
    def parent_class(self) -> type[_T_co] | Callable[..., _T_co] | None:
        """Parent class."""
        ...

    def make(self) -> _T_co:
        """Make."""
        ...

    def finalize(self) -> Self:
        """Finalize."""
        ...

    def finalized(self) -> Self:
        """Return a finalized copy, finalizing only if still pending."""
        ...

    def copy_tree(self, visited: dict[int, object] | None = ...) -> Self:
        """Copy tree."""
        ...

    # Narrower than the implementations, which accept any object: widening the
    # parameter here makes ty stop treating `InlineConfig[T]` as a subtype of
    # `Makeable[T]`, while implementations may always accept more than this.
    def update(
        self,
        source: DataclassLike | Makeable[object] | None = None,
        /,
        *,
        skip_missing: bool = False,
        **kwargs: object,
    ) -> Self:
        """Overlay another config's or dataclass's attributes and keywords."""
        ...


Configurable = Makeable


@runtime_checkable
class HasConfig(Protocol[_T]):  # pyrefly: ignore[variance-mismatch] -- ty and basedpyright require ClassVar-held _T to stay invariant.
    """Protocol for classes with a typed Config nested class."""

    # Spec-illegal (PEP 526: no TypeVars in ClassVar) but semantically correct.
    Config: ClassVar[type[Makeable[_T]]]  # pyright: ignore[reportGeneralTypeIssues] -- PEP 526 forbids TypeVars inside ClassVar, but this class-level type is required to model each Configurable subtype.  # ty: ignore[invalid-type-form] -- PEP 526 forbids TypeVars inside ClassVar, but this class-level type is required to model each Configurable subtype.  # pyrefly: ignore[invalid-annotation] -- PEP 526 forbids TypeVars inside ClassVar, but this class-level type is required to model each Configurable subtype.


@runtime_checkable
class RelaxedMakeable(Makeable[_T_co], Protocol):
    """Makeable with dynamic field access.

    Extends Makeable with __init__ and __getattr__ to support
    dynamic field access without requiring suppressions in user code.
    """

    def __init__(self, *args: object, **kwargs: object) -> None:
        """Initialize the configurable."""
        ...

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401 -- the dynamic-attribute hook; its result is unknowable by construction.  # pyright: ignore[reportAny,reportExplicitAny] -- The dynamic-attribute hook; its result is unknowable by construction.
        """Get a dynamic attribute."""
        ...


RelaxedConfigurable = RelaxedMakeable


@runtime_checkable
class HasRelaxedConfig(Protocol[_T]):  # pyrefly: ignore[variance-mismatch] -- ty and basedpyright require ClassVar-held _T to stay invariant.
    """Protocol for classes decorated with @autofig."""

    # Spec-illegal (PEP 526: no TypeVars in ClassVar) but semantically correct.
    Config: ClassVar[type[RelaxedMakeable[_T]]]  # pyright: ignore[reportGeneralTypeIssues] -- PEP 526 forbids TypeVars inside ClassVar, but this class-level type is required to model each relaxed Configurable subtype.  # ty: ignore[invalid-type-form] -- PEP 526 forbids TypeVars inside ClassVar, but this class-level type is required to model each relaxed Configurable subtype.  # pyrefly: ignore[invalid-annotation] -- PEP 526 forbids TypeVars inside ClassVar, but this class-level type is required to model each relaxed Configurable subtype.
