"""Dataclass metaclasses and Maker base for the nested Config pattern.

Configs are mutable dataclasses (``Fig``) nested in their parent class as
``Config``; you build the parent with ``ParentClass.Config(...).make()``.

Lifecycle
---------
A config has three phases:

1. **Construct + mutate.** ``cfg = Foo.Config(); cfg.lr = 0.01``. Plain
   attribute assignment; nothing derived yet.
2. **Finalize.** ``cfg.finalize()`` applies derived defaults (fields computed
   from other fields) and cascades into nested child configs. It mutates the
   receiver IN PLACE and returns it -- it does NOT copy.
3. **Build.** ``cfg.make()`` constructs the parent class from the finalized
   config.

The copy that keeps a source config pristine happens ONCE, at the boundary:
``make()`` and ``pprint`` run ``config.copy_tree().finalize()``. So the source
you hand to ``make()`` is never mutated, while ``finalize`` itself stays a pure
in-place hook.

The free functions ``make``/``update`` and the matching ``Maker`` methods are
equivalent. Tree copying is exposed as ``Maker.copy_tree``; its shared traversal
implementation lives in ``configgle.walk``. ``finalize`` is method-only.

Key operations
--------------
- ``cfg.copy_tree()`` -- a "semi-deep" copy: every nested config and every
  mutable container holding configs is duplicated, while leaf values
  (primitives, tensors, loggers) are aliased. Immutable containers
  (tuple/frozenset) are preserved unless an element changed. This is the copy
  ``finalize`` needs before mutating; ``make``/``pprint`` apply it for you.
- ``finalize(cfg)`` -- apply derived defaults in place (see below).
- ``cfg.finalized()`` -- a finalized copy; ``finalize`` runs only if pending.
- ``make(cfg)`` -- ``finalized()`` then construct the parent.
- ``update(cfg, source, **kwargs)`` -- in-place attribute overrides from a
  source object and/or keywords (kwargs win); returns the config for chaining.

Writing a ``finalize`` override -- pre / super / post
-----------------------------------------------------
``super().finalize()`` cascades into the children, so it splits the method into
a PRE phase (before children finalize -- push values down) and a POST phase
(after -- derive values up)::

    @override
    def finalize(self) -> Self:
        if self.channels_in == -1:
            self.channels_in = self.channels_out  # own derived field (pre)
        self.norm.channels_in = self.channels_in  # inject into a child (pre)
        self = super().finalize()                 # children finalize here
        self.out_dim = self.norm.out_dim          # derive from a child (post)
        return self

Inject into a child BEFORE the super call (the child finalizes with it); derive
from a child AFTER it (read its finalized value). Pushdown dominates, so
``super()`` is usually last -- but it need not be.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextvars import ContextVar
from types import CellType, MethodType
from typing import (
    IO,
    TYPE_CHECKING,
    Any,
    ClassVar,
    Generic,
    Literal,
    Protocol,
    Self,
    Unpack,
    cast,
    dataclass_transform,
    overload,
    override,
)
from typing_extensions import TypedDict, TypeVar

import dataclasses


if TYPE_CHECKING:
    from ty_extensions import Intersection


from treekle import Dialect, Hooks, MutablePlainTree, PlainTree, from_plain, to_plain
from treekle.absent import ABSENT
from treekle.reflect import attribute_names

from configgle.custom_types import DataclassLike, Makeable, PformatOptions
from configgle.pprinting import (
    _DEFAULT_CONTINUATION_PIPE_THRESHOLD,
    _SHORT_SEQUENCE_MAX_WIDTH,
    format_diff,
    pformat,
    pprint,
)
from configgle.tree import attributes
from configgle.walk import _copy_walk, bind_late, finalize_value


__all__ = ["Dataclass", "Fig", "Maker", "Makes", "Makes2", "make", "update"]


_T = TypeVar("_T")
_ParentT_co = TypeVar(
    "_ParentT_co",
    covariant=True,  # Covariance allows bare Fig to work for Intersections.
    default=Any,  # pyright: ignore[reportExplicitAny] -- Bare `Maker`/`Makeable` means "builds anything"; `object` would force a cast on every unparameterized `.make()`.
)


class _IPythonPrinter(Protocol):
    """Protocol for IPython's RepresentationPrinter."""

    def text(self, text: str) -> None: ...


class _MakerParentClassDescriptor:
    """Descriptor that narrows parent_class return type via Generic inference."""

    def __get__(
        self,
        obj: Makeable[_ParentT_co] | None,
        owner: MakerMeta,
    ) -> type[_ParentT_co]:
        return cast(type[_ParentT_co], owner._parent_class())  # noqa: SLF001 -- The descriptor must call the metaclass's private binding created by __set_name__.


# `parent_class` is typed `type[ParentT]`, and the typing spec only guarantees a
# zero-argument constructor for an unbounded `type[T]`, so calling it with the
# config is unprovable from that annotation alone. These callback protocols name
# the constructor shape a parent class actually has; casting to one keeps the
# result traced as ParentT instead of discarding it behind a suppression.
class _MakesFromConfig(Protocol[_ParentT_co]):
    """Parent class whose ``__init__`` takes its own Config positionally."""

    def __call__(self, config: object, /) -> _ParentT_co: ...


class _MakesFromKwargs(Protocol[_ParentT_co]):
    """Parent class whose ``__init__`` takes its Config's fields as kwargs."""

    def __call__(self, **kwargs: object) -> _ParentT_co: ...


class _ParentClassBinding(Protocol):
    """Zero-argument callable that reports a Maker's owning class."""

    def __call__(self) -> type | None: ...


def _no_parent_class(_: MakerMeta) -> type | None:
    """Report no parent for a Maker never nested in a class."""
    return None


class MakerMeta(type):
    """Metaclass for the nested Config pattern.

    This metaclass (when combined with _MakerParentClassDescriptor) uses
    descriptor protocol to automatically bind the Config's parent class (when
    Config is defined as a nested class). The binding uses MethodType dynamic
    binding rather than an attribute to prevent infinite recursion sometimes
    seen in broken pickling implementations.

    __set_name__ captures the parent class when a Maker is defined as a nested
    class attribute (e.g., `class Config(Fig):` inside `MyClass`).

    __get__ narrows the type so that `MyClass.Config` is seen as both the
    Config type and a `Makeable[MyClass]`, giving `make()` the correct
    return type.

    """

    # An attribute, not a ``def``: ``__set_name__`` rebinds it, and every checker
    # rejects assigning over a method. The None default is bound once, on the
    # first class in a hierarchy, so a Config subclassed outside any class body
    # inherits its base's owner instead of shadowing it with None. A Protocol,
    # not ``Callable``: pyright binds a ``Callable`` metaclass attribute read
    # through a class object as a method, and the zero-argument binding fails.
    _parent_class: _ParentClassBinding

    def __init__(
        cls,
        name: str,
        bases: tuple[type, ...],
        attrs: dict[str, object],
        **kwargs: object,
    ) -> None:
        """Bind the None default unless a base already carries a binding."""
        super().__init__(name, bases, attrs, **kwargs)
        if not any("_parent_class" in vars(base) for base in cls.__mro__):
            cls._parent_class = MethodType(_no_parent_class, cls)

    def __set_name__(cls, owner: type[_ParentT_co], name: str) -> None:
        """Bind the parent class reference when Config is defined as a nested class.

        Python calls ``__set_name__`` on class-body attributes during class
        creation (PEP 487), so ``class Config(Fig): ...`` inside ``MyClass``
        triggers ``Config.__set_name__(MyClass, "Config")`` automatically.

        We store the parent reference via ``MethodType`` rather than a plain
        attribute to avoid reference cycles that break pickle/cloudpickle.

        See: https://docs.python.org/3/library/types.html#types.MethodType

        """

        def _returns_owner(_: MakerMeta) -> type[_ParentT_co]:
            return owner

        cls._parent_class = MethodType(_returns_owner, cls)
        # __set_name__ is only called when nested inside a class, so owner
        # is always a real class with __name__.
        cls.__name__ = f"{owner.__name__}.{name}"

    if TYPE_CHECKING:

        def __get__(
            cls: _T,
            obj: object,
            owner: type[_ParentT_co],
        ) -> Intersection[
            _T,
            # Returning Maker (vs Makeable) allows bare Fig to work for Intersections.
            type[Maker[_ParentT_co]],
        ]:
            # This return has been reviewed extensively. Do not replace it with
            # casts; the `& type[Maker[_ParentT_co]]` half of the intersection is
            # a design assertion. basedpyright resolves configgle's polyfill
            # (`typings/basedpyright.d`, `Intersection[A, B] = A`) and accepts the
            # return; ty resolves its real `ty_extensions` from the house typeshed
            # and cannot prove the second half. See the module docstring.
            return cls  # ty: ignore[invalid-explicit-return] -- `cls` is only `_T` at source level; ty's real Intersection cannot prove the `& type[Maker[_ParentT_co]]` half.


class Maker(Generic[_ParentT_co], metaclass=MakerMeta):
    """Base class providing make/finalize/update capabilities for configs.

    When nested inside a parent class, enables the pattern:
        instance = ParentClass.Config(...).make()

    """

    __slots__: ClassVar[tuple[str, ...]] = ("_finalized",)
    make_with_kwargs: ClassVar[bool] = False
    _finalized: bool  # pyright: ignore[reportUninitializedInstanceVariable] -- Set in ``__new__``, which pyright does not count; ``__init__`` is replaced by the dataclass one.

    if TYPE_CHECKING:

        @property
        def parent_class(self) -> type[_ParentT_co]:
            """Parent class."""
            ...

    else:
        parent_class = _MakerParentClassDescriptor()

        # Runtime-only: a checker that sees an untyped ``__new__`` infers a
        # generic config's parameters from it instead of from the dataclass
        # ``__init__``, and ``TrainLoop.Config(step=...)`` loses its step type.
        def __new__(cls, *args: object, **kwargs: object) -> Self:
            """Allocate a config whose ``_finalized`` starts False.

            ``__new__``, not ``__init__``: the dataclass-generated ``__init__``
            never chains to ``Maker``, while ``__new__`` runs on every path --
            construction, ``copy.copy``, pickle, and graph deserialization.
            """
            del args, kwargs
            self = super().__new__(cls)
            object.__setattr__(self, "_finalized", False)
            return self

    # Without this pair, ``copy``, ``copy_tree``, and pickle of a frozen config
    # drop ``_finalized`` and let ``finalized()`` re-run ``finalize``;
    # ``_DataclassMeta`` keeps it from being replaced by the generated one.
    @override
    def __getstate__(self) -> dict[str, object]:
        """Return every set slot by name, ``_finalized`` included."""
        return dict(attributes(self))

    def __setstate__(self, state: dict[str, object]) -> None:
        """Restore slots from ``__getstate__``, bypassing frozen ``__setattr__``."""
        for name, value in state.items():
            object.__setattr__(self, name, value)

    def make(self) -> _ParentT_co:
        """Finalize this config and instantiate its parent class.

        Returns:
          instance: Instance of the parent class.

        Raises:
          ValueError: If the config is not nested in a parent class.

        """
        return make(cast(Maker[_ParentT_co], self))

    def copy_tree(self, visited: dict[int, object] | None = None) -> Self:
        """Copy this config's tree down to leaf values.

        Override to customize copy semantics for a config -- the dual of
        overriding ``finalize`` -- and thread ``visited`` through any
        ``super().copy_tree(visited)`` / ``copy_tree(value, visited)`` calls so
        shared and cyclic references stay consistent.

        Args:
          visited: Maps ``id(obj)`` to its copy, so a config reached twice (a
            shared sub-config, or a cycle) yields one copy, not several. The free
            ``copy_tree`` supplies it; callers may omit it.

        Returns:
          copied: A structural copy with nested configs and containers fresh and
            leaf values aliased.

        """
        return _copy_walk(self, {} if visited is None else visited)

    @property
    def is_finalized(self) -> bool:
        """Whether ``finalize`` has run on this config.

        A template that a parent finalizes per use (a sampled family, a study
        per task) must arrive pending; this is how its owner checks.
        """
        return self._finalized

    def finalized(self) -> Self:
        """Return a finalized copy, running ``finalize`` only if still pending.

        This is the finalize-once boundary ``make`` uses. ``copy_tree`` preserves
        ``_finalized``, so a config already finalized by an enclosing cascade is
        copied without re-running a (possibly non-idempotent) ``finalize``. An
        override of ``make`` builds from ``self.finalized()``.

        Returns:
          finalized: A copy of this config tree with ``_finalized=True``.

        """
        copied = self.copy_tree()
        return copied if self._finalized else copied.finalize()

    def finalize(self) -> Self:
        """Apply derived defaults in place and mark this config finalized.

        Similar to ``__post_init__`` but deferred: only called automatically
        by ``make()`` and ``pprint``, not at construction time. This lets you
        mutate the config (``cfg.lr = 0.01``) before derived defaults are
        computed. Override to compute derived field values.

        Finalize mutates ``self`` and returns it -- it does **not** copy.
        Callers that must preserve the original (``make``, ``pprint``) call
        ``config.copy_tree().finalize()`` so the copy happens once, at the
        boundary, and ``finalize`` stays a pure in-place hook. Nested
        ``Finalizeable`` configs are finalized in place too (their own
        ``finalize`` runs); since the caller already copied the whole tree,
        no per-child copy is needed here.

        Overriding: ``super().finalize()`` cascades into the children, splitting
        the override into a PRE phase (before it -- push values down / inject
        into children) and a POST phase (after it -- derive values up from the
        now-finalized children). Pushdown is the common case, so ``super()`` is
        usually last, but it need not be. See the module docstring for the full
        lifecycle and an example.

        Returns:
          finalized: ``self``, mutated, with _finalized=True.

        """
        # Mark finalized BEFORE the cascade. A config is normally finalized once
        # (``make``/``pprint`` run ``copy_tree().finalize()`` on a fresh tree), so
        # this is the only write that matters -- but ``copy_tree`` preserves the
        # identity of a sub-config shared by two fields (a DAG), and the flag lets
        # ``finalize_value`` finalize that shared node exactly once. The flag
        # also drives pprint's display (finalize=True skips marked configs).
        # ``object.__setattr__`` bypasses frozen dataclass restrictions.
        object.__setattr__(self, "_finalized", True)

        # Cascade into nested Finalizeable attrs. A child finalize may return a
        # different object than it received, so the result is written back onto
        # this config.
        #
        # Partial mutation is NOT undone, and does not need to be: the isolation
        # is the CALLER'S COPY. ``make`` and ``pprint`` finalize ``copy_tree()``
        # output, so a raise here abandons a throwaway tree while the caller's
        # config stays untouched. Only ``_finalized`` is restored, because that
        # flag outlives the failure: it is copied onto the next tree, where a
        # stale ``True`` would make ``make`` skip finalization altogether and
        # silently build from underived defaults.
        try:
            fields = dict(attributes(self))
            for name, new in finalize_value(dict(fields)).items():
                if new is not fields[name]:
                    object.__setattr__(self, name, new)
        except Exception:
            object.__setattr__(self, "_finalized", False)
            raise

        return self

    def update(
        self,
        source: object = None,
        /,
        *,
        skip_missing: bool = False,
        **kwargs: object,
    ) -> Self:
        """Update this config's attributes in place from a source and/or kwargs.

        Mutates ``self`` (no copy) and returns it for chaining. Unlike
        ``finalize``, ``update`` computes nothing derived -- it only assigns the
        given attributes; run ``finalize`` (or ``make``) afterward to apply
        derived defaults.

        Args:
          source: Optional object whose attributes are copied onto this config.
          skip_missing: Skip keys that are not declared attributes of this config.
          **kwargs: Attribute overrides; take precedence over ``source``.

        Returns:
          self: This config, updated, for method chaining.

        """
        return update(self, source, skip_missing=skip_missing, **kwargs)

    @overload
    def serialize(
        self,
        *,
        dialect: Dialect = ...,
        mutable: Literal[True] = ...,
        hooks: Hooks | None = ...,
    ) -> MutablePlainTree: ...

    @overload
    def serialize(
        self,
        *,
        dialect: Dialect = ...,
        mutable: Literal[False],
        hooks: Hooks | None = ...,
    ) -> PlainTree: ...

    @overload
    def serialize(
        self,
        *,
        dialect: Dialect = ...,
        mutable: bool,
        hooks: Hooks | None = ...,
    ) -> PlainTree: ...

    def serialize(
        self,
        *,
        dialect: Dialect = "json",
        mutable: bool = True,
        hooks: Hooks | None = None,
    ) -> PlainTree:
        """Serialize this config tree to a plain tree.

        Returns plain data (nested dicts/lists/primitives), not a string -- the
        caller picks the transport. The tree is transport-agnostic: hand it to
        ``json.dumps``, ``yaml.safe_dump``, ``msgpack``, or embed it in a larger
        structure. Captures the config as-is: ``serialize`` does not finalize,
        so derived defaults are left for a later ``finalize``/``make`` on the
        loaded tree.

        Example:
          >>> import json
          >>> s = json.dumps(cfg.serialize(), indent=2)  # object -> JSON string
          >>> cfg = SomeClass.Config.deserialize(json.loads(s))  # string -> config
          >>> obj = cfg.make()

        Args:
          dialect: The target format; ``"json"`` tags non-finite floats, which
            ``"python"`` keeps native.
          mutable: Build dicts and lists when true; ``MappingProxyType`` and
            tuples when false.
          hooks: Optional ``{type: (encode, decode)}`` map for leaves with no
            plain form (tensors, arrays, etc.).

        Returns:
          tree: A plain tree that ``deserialize`` reverses into live objects.

        """
        return to_plain(self, dialect=dialect, mutable=mutable, hooks=hooks or {})

    @classmethod
    def deserialize(cls, tree: PlainTree, *, hooks: Hooks | None = None) -> Self:
        """Reconstruct a config from a tree produced by ``serialize``.

        Resolves config classes and callables by their recorded import path, so
        the defining modules must be importable. This imports and calls code
        named in the payload; deserialize only trusted data.

        Example:
          >>> import json
          >>> s = json.dumps(cfg.serialize(), indent=2)  # object -> JSON string
          >>> cfg = SomeClass.Config.deserialize(json.loads(s))  # string -> config
          >>> obj = cfg.make()

        Args:
          tree: An encodable tree produced by ``serialize`` (e.g. from
            ``json.loads`` of a stored string).
          hooks: The same ``{type: (encode, decode)}`` map used to serialize.

        Returns:
          config: The reconstructed config tree.

        """
        return cast(
            Self,
            from_plain(tree, object, hooks=hooks or {}, allow_imports=True),
        )

    def pformat(
        self,
        indent: int = 4,
        width: int = 80,
        depth: int | None = None,
        *,
        compact: bool = False,
        sort_dicts: bool = False,
        underscore_numbers: bool = True,
        finalize: bool = True,
        mask_memory_addresses: bool = True,
        extra_compact: bool = True,
        continuation_pipe: int | None = _DEFAULT_CONTINUATION_PIPE_THRESHOLD,
        hide_default_values: bool = True,
        short_sequence_max_width: int = _SHORT_SEQUENCE_MAX_WIDTH,
    ) -> str:
        """Format this config as a string with Fig-aware pretty printing.

        Args:
          indent: Spaces per indent level.
          width: Maximum line width.
          depth: Maximum nesting depth (None for unlimited).
          compact: Use compact format for sequences.
          sort_dicts: Sort dictionary keys.
          underscore_numbers: Use underscores in large numbers.
          finalize: Auto-finalize unfinalized configs before printing.
          mask_memory_addresses: Replace memory addresses with placeholder.
          extra_compact: Use extra compact formatting.
          continuation_pipe: Lines threshold for continuation pipes (0=always, None=never).
          hide_default_values: Omit fields matching literal defaults. Factory-backed
            fields remain visible without executing their factories.
          short_sequence_max_width: Max width for single-line sequences.

        Returns:
          formatted: Pretty-printed string representation.

        """
        return pformat(
            self,
            indent=indent,
            width=width,
            depth=depth,
            compact=compact,
            sort_dicts=sort_dicts,
            underscore_numbers=underscore_numbers,
            finalize=finalize,
            mask_memory_addresses=mask_memory_addresses,
            extra_compact=extra_compact,
            continuation_pipe=continuation_pipe,
            hide_default_values=hide_default_values,
            short_sequence_max_width=short_sequence_max_width,
        )

    def udiff(
        self,
        *others: Maker[object],
        mode: Literal["diff", "sxs", "sxs-compact", "sxs-full", "fields"] = "diff",
        color: bool | None = None,
        n: int = 3,
        **format_options: Unpack[PformatOptions],
    ) -> str:
        """Compare configs as unified lines, side-by-side trees, or field paths.

        Formats trees without mutating any source.
        Includes defaults so different config classes expose differing defaults.
        Use ``finalize=False`` to compare inputs instead of derived values.

        Args:
          *others: Configs to compare against this config, the shared baseline.
          mode: Unified diff, compact/full side-by-side trees, or changed paths.
            ``sxs`` means ``sxs-compact``.
          color: Highlight changes with ANSI terminal colors; ``None`` colors only
            when stdout is a terminal.
          n: Context lines in diff and compact side-by-side modes.
          **format_options: Options accepted by ``pformat``; defaults match
            ``pformat`` except ``hide_default_values=False``. Side-by-side width
            defaults to the live terminal width and covers the entire table.

        Returns:
          diff: Formatted differences without a trailing newline; empty when the
            configs render identically.

        Raises:
          ValueError: If no comparison config is given or ``n`` is negative.

        """
        if not others:
            raise ValueError("udiff requires at least one comparison config")
        if n < 0:
            raise ValueError("n must be nonnegative")
        # pragma: no mutate[truthiness] start -- Only `if self._hide_default_values:` reads it, for its truth.
        options = PformatOptions(hide_default_values=False)
        # pragma: no mutate end
        options.update(format_options)
        return format_diff(
            [self, *others],
            mode=mode,
            n=n,
            color=color,
            options=options,
        )

    def pprint(
        self,
        stream: IO[str] | None = None,
        indent: int = 4,
        width: int = 80,
        depth: int | None = None,
        *,
        color: bool | None = None,
        compact: bool = False,
        sort_dicts: bool = False,
        underscore_numbers: bool = True,
        finalize: bool = True,
        mask_memory_addresses: bool = True,
        extra_compact: bool = True,
        continuation_pipe: int | None = _DEFAULT_CONTINUATION_PIPE_THRESHOLD,
        hide_default_values: bool = True,
        short_sequence_max_width: int = _SHORT_SEQUENCE_MAX_WIDTH,
    ) -> None:
        """Pretty-print this config with Fig-aware formatting.

        Args:
          stream: Output stream (defaults to sys.stdout).
          color: Highlight config syntax with ANSI terminal colors; ``None``
            colors only a terminal stream.
          indent: Spaces per indent level.
          width: Maximum line width.
          depth: Maximum nesting depth (None for unlimited).
          compact: Use compact format for sequences.
          sort_dicts: Sort dictionary keys.
          underscore_numbers: Use underscores in large numbers.
          finalize: Auto-finalize unfinalized configs before printing.
          mask_memory_addresses: Replace memory addresses with placeholder.
          extra_compact: Use extra compact formatting.
          continuation_pipe: Lines threshold for continuation pipes (0=always, None=never).
          hide_default_values: Omit fields matching literal defaults. Factory-backed
            fields remain visible without executing their factories.
          short_sequence_max_width: Max width for single-line sequences.

        """
        pprint(
            self,
            stream=stream,
            color=color,
            indent=indent,
            width=width,
            depth=depth,
            compact=compact,
            sort_dicts=sort_dicts,
            underscore_numbers=underscore_numbers,
            finalize=finalize,
            mask_memory_addresses=mask_memory_addresses,
            extra_compact=extra_compact,
            continuation_pipe=continuation_pipe,
            hide_default_values=hide_default_values,
            short_sequence_max_width=short_sequence_max_width,
        )

    def _repr_pretty_(self, p: _IPythonPrinter, cycle: bool) -> None:
        """IPython pretty printer hook for rich display in notebooks."""
        if cycle:
            p.text(f"{type(self).__name__}(...)")
            return

        p.text(self.pformat())


class _Default:
    __slots__: ClassVar[tuple[str, ...]] = ("value",)

    def __init__(self, value: object) -> None:
        self.value = value

    def __bool__(self) -> bool:
        return bool(self.value)

    @override
    def __repr__(self) -> str:
        return f"{self.value!r}"


class _DataclassKwargs(TypedDict, closed=True):
    """The keywords ``dataclasses.dataclass`` takes, exactly and no others."""

    init: bool
    repr: bool
    eq: bool
    order: bool
    unsafe_hash: bool
    frozen: bool
    match_args: bool
    kw_only: bool
    slots: bool
    weakref_slot: bool


class _DataclassParams:
    __mro__: ClassVar[list[type]]
    __name__: ClassVar[str]
    __slots__: ClassVar[str | Iterable[str]] = (
        "eq",
        "frozen",
        "init",
        "kw_only",
        "match_args",
        "order",
        "repr",
        "slots",
        "unsafe_hash",
        "weakref_slot",
    )

    def __init__(
        self,
        *,
        init: bool = True,
        repr: bool = True,
        eq: bool = True,
        order: bool = False,
        unsafe_hash: bool = False,
        frozen: bool = False,
        match_args: bool = True,
        # The following differs from dataclasses.dataclass.
        kw_only: bool = True,
        slots: bool = True,
        weakref_slot: bool = True,
    ) -> None:
        self.init = init
        self.repr = repr
        self.eq = eq
        self.order = order
        self.unsafe_hash = unsafe_hash
        self.frozen = frozen
        self.match_args = match_args
        self.kw_only = kw_only
        self.slots = slots
        self.weakref_slot = weakref_slot

    @override
    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}("
            + ", ".join(f"{k}={self[k]!r}" for k in self.keys())
            + ")"
        )

    def __getitem__(self, key: str) -> bool:
        value: object = getattr(self, key)  # pyright: ignore[reportAny] -- Field lookup by runtime name; narrowed by the assert below.
        assert isinstance(value, bool)
        return value

    def __iter__(self) -> Iterator[str]:
        seen = set[str]()
        for c in type(self).__mro__:
            # CPython accepts ANY iterable of identifiers for ``__slots__`` --
            # a list and a set are as legal as a tuple -- so narrowing to
            # ``str | tuple`` would silently drop every field of such a class.
            raw_slots: object = getattr(c, "__slots__", ())
            if isinstance(raw_slots, str):
                slots: Iterable[str] = (raw_slots,)
            else:
                assert isinstance(raw_slots, Iterable)
                slots = (str(name) for name in cast(Iterable[object], raw_slots))
            for s in slots:
                if s in seen:
                    continue
                seen.add(s)
                yield s

    keys = __iter__

    def as_kwargs(self) -> _DataclassKwargs:
        """Return the declared parameters as ``dataclasses.dataclass`` keywords.

        Returns:
          kwargs: Every parameter, typed so it unpacks into ``dataclass``.

        """
        return _DataclassKwargs(
            init=self["init"],
            repr=self["repr"],
            eq=self["eq"],
            order=self["order"],
            unsafe_hash=self["unsafe_hash"],
            frozen=self["frozen"],
            match_args=self["match_args"],
            kw_only=self["kw_only"],
            slots=self["slots"],
            weakref_slot=self["weakref_slot"],
        )

    @classmethod
    def create(
        cls,
        existing: _DataclassParams,
        **kwargs: bool | _Default,
    ) -> _DataclassParams:
        new = _DataclassParams()
        for k in new:
            # Check kwargs first.
            v = kwargs.get(k, ABSENT)
            if v is ABSENT or isinstance(v, _Default):
                # Fall back to existing.
                v = getattr(existing, k, ABSENT)
            if v is ABSENT:
                continue
            setattr(new, k, bool(v))
        return new


_True = _Default(True)
_False = _Default(False)


class _DataclassMeta(type):
    """Metaclass that auto-applies ``@dataclass`` to subclasses.

    Using a metaclass instead of requiring ``@dataclass`` on each Config
    ensures consistent defaults and lets subclasses inherit dataclass
    settings without repeating the decorator.

    ``kw_only=True`` because the primary usage pattern is dotted assignment
    (``cfg.lr = 0.01``) rather than positional construction, and keyword-only
    args prevent accidental positional misuse.

    ``slots=True`` because configs are allocated frequently and slots give
    both memory savings and faster attribute access, and -- importantly --
    prevent typos from silently creating new attributes
    (``cfg.lrr = 0.01`` raises ``AttributeError``).
    """

    __classcell__: CellType | None = None
    __dataclass_params__: _DataclassParams = _DataclassParams()
    make_with_kwargs: bool = False

    def __new__(
        mcls: type[_DataclassMeta],
        name: str,
        bases: tuple[type, ...],
        attrs: dict[str, object],
        *,
        init: bool | _Default = _True,
        repr: bool | _Default = _True,
        eq: bool | _Default = _True,
        order: bool | _Default = _False,
        unsafe_hash: bool | _Default = _False,
        frozen: bool | _Default = _False,
        match_args: bool | _Default = _True,
        # The following differs from dataclasses.dataclass.
        kw_only: bool | _Default = _True,
        slots: bool | _Default = _True,
        weakref_slot: bool | _Default | None = None,
        require_defaults: bool = True,
        make_with_kwargs: bool | None = None,
        **class_kwargs: object,
    ) -> _DataclassMeta:
        cls = super().__new__(mcls, name, bases, attrs, **class_kwargs)
        if classcell := attrs.get("__classcell__"):
            cls.__classcell__ = cast(CellType, classcell)
        if "__slots__" in cls.__dict__:
            return cls
        kwargs = _DataclassParams.create(
            cls.__dataclass_params__,
            init=init,
            repr=repr,
            eq=eq,
            order=order,
            unsafe_hash=unsafe_hash,
            frozen=frozen,
            match_args=match_args,
            kw_only=kw_only,
            slots=slots,
            weakref_slot=slots if weakref_slot is None else weakref_slot,
        )
        inherited = _inherited_state_methods(cls)
        # ``type[object]``: a metaclass instance does not solve ``type[_T]`` for
        # pyrefly, and ``dataclass`` returns the same class it was given.
        cls = dataclasses.dataclass(cast(type[object], cls), **kwargs.as_kwargs())
        assert isinstance(cls, _DataclassMeta)
        # A frozen slotted dataclass gets a generated state pair that carries
        # declared fields only; restoring an inherited pair keeps base state such
        # as ``Maker._finalized`` through ``copy`` and pickle.
        for method, function in inherited.items():
            setattr(cls, method, function)

        if require_defaults:
            current_annotations = cast(
                dict[str, object],
                attrs.get("__annotations__", {}),
            )
            assert isinstance(cls, DataclassLike)
            for field in dataclasses.fields(cls):
                if field.name not in current_annotations:
                    continue
                if (
                    field.default is dataclasses.MISSING
                    and field.default_factory is dataclasses.MISSING
                ):
                    raise TypeError(
                        f"{name}.{field.name} has no default value. "
                        f"Add a default or use require_defaults=False to disable this check.",
                    )

        if make_with_kwargs is not None:
            cls.make_with_kwargs = make_with_kwargs

        cls.__dataclass_params__ = kwargs
        return cls


def _inherited_state_methods(cls: type) -> dict[str, object]:
    """Return the custom ``__getstate__``/``__setstate__`` ``cls`` inherits."""
    defaults = vars(object)
    return {
        method: function
        for method in ("__getstate__", "__setstate__")
        if method not in vars(cls)
        and (function := cast(object, getattr(cls, method, None))) is not None
        and function is not defaults.get(method)
    }


@dataclass_transform(kw_only_default=True)
class DataclassMeta(_DataclassMeta):
    """Public metaclass for creating dataclass-based config classes.

    This metaclass automatically applies @dataclass decorator with sensible
    defaults (kw_only=True, slots=True, etc.) to any class using it.

    """


class Dataclass(metaclass=DataclassMeta):
    """Base class that auto-applies @dataclass with sensible defaults."""

    __slots__: ClassVar[tuple[str, ...]] = ()


class FigMeta(_DataclassMeta, MakerMeta):
    """Combined metaclass for Fig.

    This metaclass combines _DataclassMeta (automatic dataclass conversion) and
    MakerMeta (parent class tracking) to enable the nested Config pattern where
    Config classes can call .make() to instantiate their parent class.

    """

    if TYPE_CHECKING:

        def __new__(
            mcls: type[FigMeta],
            name: str,
            bases: tuple[type, ...],
            attrs: dict[str, object],
            **kwargs: object,
        ) -> FigMeta: ...


@dataclass_transform(kw_only_default=True)
class Fig(Maker[_ParentT_co], metaclass=FigMeta):
    """Dataclass with make/finalize/update for the nested Config pattern.

    Build with ``ParentClass.Config(...).make()``. See the module docstring for
    the construct -> finalize -> make lifecycle, the role of ``copy_tree``, and
    how to write a ``finalize`` override (mutate first, ``super().finalize()``
    last).

    Example:
      >>> class MyClass:
      ...     class Config(Fig):
      ...         x: int = 0
      ...
      ...     def __init__(self, config: Config) -> None:
      ...         self.x = config.x
      ...
      >>> obj = MyClass.Config(x=1).make()

    """

    __slots__: ClassVar[tuple[str, ...]] = ()


class _NoMroMarker:
    """Runtime half of ``Makes``/``Makes2``: a subscript that leaves no MRO entry."""

    def __class_getitem__(cls, params: object) -> object:
        """Support subscript notation for parametrized generic types."""

        class _NoMroAlias:
            __origin__ = cls
            __args__ = (params,)

            @classmethod
            def __mro_entries__(cls, bases: object) -> tuple[()]:
                return ()

        return _NoMroAlias()


class Makes(_NoMroMarker, Generic[_ParentT_co]):
    """Type-only base for inherited Configs that fixes the make() return type.

    When a Config inherits from a parent Config, the make() return type is
    the parent's type, not the child's. Use Makes as the first base to
    re-specify the return type:

        class Animal:
            class Config(Fig["Animal"]):
                name: str = "animal"
            def __init__(self, config: Config):
                self.name = config.name

        class Dog(Animal):
            class Config(Makes["Dog"], Animal.Config):
                breed: str = "mutt"

        dog: Dog = Dog.Config(breed="mutt").make()  # returns Dog, not Animal

    At runtime, Makes["X"] contributes nothing to the MRO -- it exists
    purely for static type checking. A Config inheriting one that already
    uses ``Makes`` re-narrows with :class:`Makes2`.

    Workaround for Python's lack of Intersection types. If Intersection
    types are adopted, MakerMeta.__get__ could potentially narrow the
    inherited make() return type directly, making this class unnecessary.

    """

    if TYPE_CHECKING:

        @property
        def parent_class(self) -> type[_ParentT_co]:
            """Parent class."""
            ...

        def make(self) -> _ParentT_co:
            """Make."""
            ...


# A separate class, not a subclass of ``Makes``: checkers reject one generic base
# reached twice with two type arguments, so a grandchild needs its own marker.
class Makes2(_NoMroMarker, Generic[_ParentT_co]):
    """:class:`Makes` for a Config whose parent Config already uses ``Makes``.

    class Puppy(Dog):
        class Config(Makes2["Puppy"], Dog.Config):
            age: int = 0

    puppy: Puppy = Puppy.Config().make()  # returns Puppy, not Dog

    """

    if TYPE_CHECKING:

        @property
        def parent_class(self) -> type[_ParentT_co]:
            """Parent class."""
            ...

        def make(self) -> _ParentT_co:
            """Make."""
            ...


def make[ParentT](config: Maker[ParentT]) -> ParentT:
    """Finalize a config and instantiate its parent class.

    Args:
      config: The config to finalize and build.

    Returns:
      instance: An instance of the config's parent class.

    Raises:
      ValueError: If the config is not nested in a parent class.

    """
    # Finalize exactly once: a config already finalized by an enclosing cascade
    # -- the canonical parent whose ``__init__`` rebuilds a child via
    # ``config.child.make()`` -- is built without re-running its ``finalize``.
    # (Re-finalizing a config MUTATED after a prior finalize is out of contract
    # and not guarded here.)
    finalized = config.finalized()
    cls = finalized.parent_class
    if cls is None:  # pyright: ignore[reportUnnecessaryComparison] -- parent_class is non-None per its annotation, but a Maker not nested in a class has none at runtime; the guard is a real runtime check.
        raise ValueError("Maker must be nested in a parent class")
    # Bind at the OUTERMOST make only. A parent's ``__init__`` builds children
    # through inner ``make`` calls; binding there would hand each child itself
    # as root, before its siblings exist. So the flag is raised around the
    # whole construction, and only the call that raised it binds. A ContextVar,
    # so a build on another thread is its own outermost.
    outermost = not _building.get()
    token = _building.set(True)
    try:
        if type(finalized).make_with_kwargs:
            assert isinstance(finalized, DataclassLike)
            kwargs: dict[str, object] = {
                f.name: getattr(finalized, f.name)
                for f in dataclasses.fields(finalized)
            }
            instance = cast(_MakesFromKwargs[ParentT], cls)(**kwargs)
        else:
            instance = cast(_MakesFromConfig[ParentT], cls)(finalized)
        if outermost:
            bind_late(instance)
    finally:
        _building.reset(token)
    return instance


_building = ContextVar[bool]("configgle_building", default=False)


def update[MakerT: Maker[Any]](
    config: MakerT,
    source: object = None,
    /,
    *,
    skip_missing: bool = False,
    **kwargs: object,
) -> MakerT:
    """Update a config's attributes in place from a source and/or overrides.

    Args:
      config: The config to mutate.
      source: Optional object whose attributes are copied onto ``config``.
      skip_missing: Skip keys that are not declared attributes of ``config``.
      **kwargs: Attribute overrides; take precedence over ``source``.

    Returns:
      config: The same config, updated, for method chaining.

    """
    # ``_finalized`` is lifecycle state, not a field: only ``finalize`` sets it.
    valid_keys = set(attribute_names(config)) if skip_missing else None
    # ``None``, the default source, has no attributes, so it adds nothing.
    updates = {name: value for name, value in attributes(source) if name not in kwargs}
    updates.update(kwargs)
    for key, value in updates.items():
        if key == "_finalized" or (valid_keys is not None and key not in valid_keys):
            continue
        setattr(config, key, value)
    return config
