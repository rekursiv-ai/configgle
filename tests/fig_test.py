from __future__ import annotations

from dataclasses import field
from typing import TYPE_CHECKING, Literal, NamedTuple, Protocol, Self, cast, override

import copy
import dataclasses
import io
import logging
import operator
import pickle
import threading
import weakref

import cloudpickle
import pytest

from configgle import InlineConfig, LateBound, Makeable, PartialConfig, fig
from configgle.decorator import autofig
from configgle.fig import (
    Fig,
    Maker,
    MakerMeta,
    Makes,
    _DataclassParams,
    _Default,
    _inherited_state_methods,
)


if TYPE_CHECKING:
    from collections.abc import Callable

    from treekle import Dialect, Hooks, PlainTree


class BaseConfig(Fig):
    a: float = 1.6180


class Parent:
    class Config(BaseConfig):
        b: float = 2.1783

        @override
        def finalize(self) -> Self:
            x = super().finalize()
            x.a = -1
            return x

    def __init__(self, config: Config):
        self.a = config.a
        self.b = config.b


class Child(Parent):
    class Config(Parent.Config):
        c: complex = 3.1415j

        @override
        def finalize(self) -> Self:
            x = super().finalize()
            x.a = -1.6180
            x.b = -2.1783
            return x

    def __init__(self, config: Config):
        super().__init__(config)
        self.c = config.c


class Mutable:
    class Config(Fig, slots=False):
        a: int = 1


def test_standalone():
    assert BaseConfig.__name__ == "BaseConfig"
    assert BaseConfig.parent_class is None


def test_an_unnested_subclass_inherits_its_bases_parent_class() -> None:
    class Unnested(Parent.Config):
        pass

    assert Unnested.parent_class is Parent
    assert isinstance(Unnested().make(), Parent)


def test_cant_set_unknown_field():
    cfg = Parent.Config()
    name = "nonexistent_field"
    with pytest.raises(AttributeError):
        setattr(cfg, name, 1)
    assert isinstance(cfg.make(), Parent)


def test_cloudpickle():
    cfg = Child.Config()
    cfg_ = cast(Child.Config, pickle.loads(cloudpickle.dumps(cfg)))
    assert cfg == cfg_
    assert cfg.a == cfg_.a
    assert cfg.b == cfg_.b
    assert cfg.c == cfg_.c
    name = "nonexistent_field"
    with pytest.raises(AttributeError):
        setattr(cfg, name, 1)


def test_pickle_parent_class_restored():
    """Test that parent_class is correctly restored after pickle."""
    cfg = Parent.Config()

    # Verify parent_class is set before pickling.
    assert Parent.Config.parent_class is Parent

    # Pickle and unpickle.
    cfg_ = cast(Parent.Config, pickle.loads(pickle.dumps(cfg)))

    # Verify parent_class is restored after unpickling.
    assert type(cfg_).parent_class is Parent
    assert cfg_.make().__class__ is Parent  # pyright: ignore[reportAny] -- A bare `Fig` builds `Any`; the assertion is what pins the class.


def test_cloudpickle_parent_class_restored():
    """Test that parent_class is correctly restored after cloudpickle."""
    cfg = Child.Config()

    # Verify parent_class is set before pickling.
    assert Child.Config.parent_class is Child

    # Cloudpickle and unpickle.
    cfg_ = cast(Child.Config, pickle.loads(cloudpickle.dumps(cfg)))

    # Verify parent_class is restored after unpickling.
    assert type(cfg_).parent_class is Child
    assert cfg_.make().__class__ is Child  # pyright: ignore[reportAny] -- A bare `Fig` builds `Any`; the assertion is what pins the class.


def test_pickle_nested_class_with_parent():
    """Test pickling the parent class that contains the nested Config."""
    # When we pickle the parent class itself, Config should be preserved.
    Parent_pickled = cast(type[Parent], pickle.loads(pickle.dumps(Parent)))

    # Verify the Config class is accessible.
    assert hasattr(Parent_pickled, "Config")
    assert Parent_pickled.Config.parent_class is Parent_pickled

    # Verify we can create and use the config.
    cfg = Parent_pickled.Config(a=3.14, b=2.71)
    instance = cast(Parent, cfg.make())
    assert instance.__class__ is Parent_pickled
    # Note: Parent.Config.finalize() sets a=-1, so we check the finalized value.
    assert instance.a == -1
    assert instance.b == 2.71


def test_cloudpickle_nested_class_with_parent():
    """Test cloudpickling the parent class that contains the nested Config."""
    # When we cloudpickle the parent class itself, Config should be preserved.
    Child_pickled = cast(type[Child], pickle.loads(cloudpickle.dumps(Child)))

    # Verify the Config class is accessible.
    assert hasattr(Child_pickled, "Config")
    assert Child_pickled.Config.parent_class is Child_pickled

    # Verify we can create and use the config.
    cfg = Child_pickled.Config(a=1.0, b=2.0, c=3.0j)
    instance = cfg.make()  # pyright: ignore[reportAny] -- A bare `Fig` builds `Any`; the assertion is what pins the class.
    assert instance.__class__ is Child_pickled  # pyright: ignore[reportAny] -- A bare `Fig` builds `Any`; the assertion is what pins the class.


def test_mutable():
    cfg = Mutable.Config()
    name = "b"
    setattr(cfg, name, 2)
    assert getattr(cfg, name) == 2


def test_make_without_parent():
    """Test Maker.make() raises error when no parent class."""
    maker = Maker()
    with pytest.raises(ValueError, match="Maker must be nested in a parent class"):
        maker.make()


def test_default_bool_and_repr():
    """Test _Default.__bool__ and __repr__."""
    # Test truthy value.
    d_true = _Default(True)
    assert bool(d_true) is True
    assert repr(d_true) == "True"

    # Test falsy value.
    d_false = _Default(False)
    assert bool(d_false) is False
    assert repr(d_false) == "False"

    # Test non-boolean values.
    d_int = _Default(42)
    assert bool(d_int) is True
    assert repr(d_int) == "42"

    d_zero = _Default(0)
    assert bool(d_zero) is False
    assert repr(d_zero) == "0"


def test_dataclass_params_default_values_are_exact() -> None:
    """Dataclass compatibility defaults remain stable."""
    params = _DataclassParams()
    assert params.init is True
    assert params.repr is True
    assert params.eq is True
    assert params.order is False
    assert params.unsafe_hash is False
    assert params.frozen is False
    assert params.match_args is True
    assert params.kw_only is True
    assert params.slots is True
    assert params.weakref_slot is True


def test_dataclass_params_repr():
    """Test _DataclassParams.__repr__."""
    params = _DataclassParams(init=True, repr=False, eq=True, frozen=True)
    repr_str = repr(params)
    assert "_DataclassParams(" in repr_str
    assert "init=True" in repr_str
    assert "repr=False" in repr_str
    assert "eq=True" in repr_str
    assert "frozen=True" in repr_str


def test_dataclass_params_iter():
    """Test _DataclassParams.__iter__ with slot inheritance."""
    params = _DataclassParams()
    keys = list(params)
    # Should have all the standard dataclass params.
    assert "init" in keys
    assert "repr" in keys
    assert "eq" in keys
    assert "order" in keys
    assert "frozen" in keys
    assert "slots" in keys


def test_dataclass_params_create():
    """Test _DataclassParams.create with defaults and overrides."""
    existing = _DataclassParams(init=True, repr=True, frozen=False)

    # Override with explicit values.
    new = _DataclassParams.create(existing, init=False, frozen=True)
    assert new.init is False
    assert new.frozen is True
    # Should inherit from existing when not specified.
    assert new.repr is True

    # Test with _Default values
    # When v is _Default, the condition (v is missing or isinstance(v, _Default))
    # is True, so it falls through to try existing.
    new2 = _DataclassParams.create(
        existing,
        init=_Default(False),
        frozen=_Default(True),
    )
    # Should inherit from existing since _Default causes fallthrough.
    assert new2.init is True  # From existing.
    assert new2.frozen is False  # From existing.


def test_fig_update():
    """Test Fig.update method."""

    class TestConfig(Fig):
        x: int = 1
        y: float = 2.0

    cfg = TestConfig()
    assert cfg.x == 1
    assert cfg.y == 2.0

    # Update with kwargs.
    cfg.update(x=10, y=20.0)
    assert cfg.x == 10
    assert cfg.y == 20.0

    # Update from another dataclass.
    cfg2 = TestConfig(x=100, y=200.0)
    cfg.update(cfg2)
    assert cfg.x == 100
    assert cfg.y == 200.0

    # Update with both source and kwargs (kwargs override)
    cfg4 = TestConfig()
    cfg4.update(cfg2, x=5)
    assert cfg4.x == 5  # From kwargs.
    assert cfg4.y == 200.0  # From source.


def test_fig_finalize():
    """Test Fig finalize mutates in place and returns self."""

    class TestConfig(Fig):
        x: int = 1

    cfg = TestConfig()
    finalized = cfg.finalize()

    # Finalize is in-place: it returns the same object, now finalized.
    assert finalized is cfg
    assert cfg._finalized is True


class _MutableConfig(Fig):
    x: int = 1


class _FrozenConfig(Fig, frozen=True):
    x: int = 1


@pytest.mark.parametrize("config_type", [_MutableConfig, _FrozenConfig])
def test_constructed_config_starts_unfinalized(config_type: type[Fig]) -> None:
    """Every construction path yields a config whose ``_finalized`` is False."""
    assert config_type()._finalized is False
    assert config_type().copy_tree()._finalized is False
    unpickled = cast(Fig, pickle.loads(pickle.dumps(config_type())))
    assert unpickled._finalized is False
    assert config_type.deserialize(config_type().serialize())._finalized is False


@pytest.mark.parametrize("config_type", [_MutableConfig, _FrozenConfig])
def test_a_finalized_config_stays_finalized(config_type: type[Fig]) -> None:
    """Copy, pickle, and serialize keep a finalized config from re-finalizing."""
    config = config_type().finalize()

    copied = config.copy_tree()
    unpickled = cast(Fig, pickle.loads(pickle.dumps(config)))
    deserialized = config_type.deserialize(config.serialize())

    assert copied._finalized is True
    assert unpickled._finalized is True
    assert deserialized._finalized is True
    assert copied == unpickled == deserialized == config


def test_a_frozen_config_class_built_late_keeps_its_finalized_state_through_copy() -> (
    None
):
    # Built here, not at import, so a mutation run attributes the build to this test.
    namespace: dict[str, object] = {"__annotations__": {"x": int}, "x": 1}
    kind = cast(type[Fig], type("Frozen", (Fig,), namespace, frozen=True))

    copied = copy.copy(kind().finalize())

    assert copied._finalized is True


def test_copy_state_reads_each_present_attribute_once() -> None:
    reads: list[str] = []

    class Counting(Maker[object]):
        __slots__ = ("value",)

        def __init__(self) -> None:
            self.value = 7

        @override
        def __getattribute__(self, name: str) -> object:
            if name == "value":
                reads.append(name)
            return cast(object, object.__getattribute__(self, name))

    config = Counting()
    config.value = 7

    assert config.__getstate__() == {"_finalized": False, "value": 7}
    assert reads == ["value"]


@pytest.mark.parametrize("config_type", [_MutableConfig, _FrozenConfig])
def test_copy_state_omits_unset_slots_and_keeps_lifecycle_state(
    config_type: type[Fig],
) -> None:
    config = config_type().finalize()
    object.__delattr__(config, "x")

    assert config.__getstate__() == {"_finalized": True}
    copied = copy.copy(config)
    assert copied.__getstate__() == {"_finalized": True}
    assert not hasattr(copied, "x")


def test_copy_state_keeps_instance_dictionary_attributes() -> None:
    config = Mutable.Config()
    vars(config)["extra"] = None

    assert config.__getstate__() == {"_finalized": False, "a": 1, "extra": None}
    assert copy.copy(config).__getstate__() == config.__getstate__()


def test_finalized_copies_then_finalizes_a_pending_config() -> None:
    class TestConfig(Fig):
        x: int = 1

        @override
        def finalize(self) -> Self:
            self.x += 1
            return super().finalize()

    source = TestConfig()
    result = source.finalized()

    assert result is not source
    assert (result.x, result._finalized) == (2, True)
    assert (source.x, source._finalized) == (1, False)


def test_finalized_does_not_refinalize_a_finalized_config() -> None:
    class TestConfig(Fig):
        x: int = 1

        @override
        def finalize(self) -> Self:
            self.x += 1
            return super().finalize()

    source = TestConfig().finalize()
    result = source.finalized()

    assert result is not source
    assert (result.x, result._finalized) == (2, True)


def test_finalized_works_on_a_frozen_config() -> None:
    class TestConfig(Fig, frozen=True):
        x: int = 1

    assert TestConfig().finalized()._finalized is True


def test_is_finalized_reads_the_finalize_state() -> None:
    class TestConfig(Fig):
        x: int = 1

    pending = TestConfig()
    assert not pending.is_finalized
    assert pending.finalized().is_finalized
    assert not pending.is_finalized, "finalized() must leave the original pending"
    inline = InlineConfig(int)
    assert inline.is_finalized is False
    assert inline.finalize().is_finalized is True


def test_finalize_is_in_place():
    """Finalize mutates the receiver; copy_tree().finalize() isolates it."""

    class TestConfig(Fig):
        x: int = 1

        @override
        def finalize(self) -> Self:
            self = super().finalize()
            self.x = 99
            return self

    # Direct finalize mutates the original.
    cfg = TestConfig()
    cfg.finalize()
    assert cfg.x == 99
    assert getattr(cfg, "_finalized", False) is True

    # copy_tree().finalize() leaves the original untouched.
    pristine = TestConfig()
    finalized = pristine.copy_tree().finalize()
    assert pristine.x == 1
    assert getattr(pristine, "_finalized", False) is False
    assert finalized.x == 99
    assert finalized is not pristine


def test_make_does_not_mutate_original():
    """make() finalizes a copy; the source config stays pristine."""

    class Thing:
        class Config(Fig["Thing"]):
            x: int = 1

            @override
            def finalize(self) -> Self:
                self = super().finalize()
                self.x = 42
                return self

        def __init__(self, config: Config) -> None:
            self.x = config.x

    cfg = Thing.Config()
    obj = cfg.make()
    assert obj.x == 42  # `finalized` value reached the instance.
    assert cfg.x == 1  # Original config untouched.
    assert getattr(cfg, "_finalized", False) is False


def test_finalize_cascades_into_children_in_place():
    """Finalize finalizes nested children in place (no extra copy in finalize)."""

    class Inner(Fig):
        v: int = 0

        @override
        def finalize(self) -> Self:
            self = super().finalize()
            self.v = 7
            return self

    class Outer(Fig):
        inner: Inner = field(default_factory=Inner)

    cfg = Outer()
    finalized = cfg.finalize()
    # Finalize is in place: root identity preserved, child finalized in place.
    assert finalized is cfg
    assert cfg.inner.v == 7
    assert getattr(cfg.inner, "_finalized", False) is True


def test_make_isolates_nested_children():
    """make() (copy_tree first) finalizes children without touching the source."""

    class Inner(Fig):
        v: int = 0

        @override
        def finalize(self) -> Self:
            self = super().finalize()
            self.v = 7
            return self

    class Outer:
        class Config(Fig["Outer"]):
            inner: Inner = field(default_factory=Inner)

        def __init__(self, config: Config) -> None:
            self.inner = config.inner

    cfg = Outer.Config()
    cfg.make()
    # Source's nested child is untouched: copy_tree isolated it.
    assert cfg.inner.v == 0
    assert getattr(cfg.inner, "_finalized", False) is False


def test_dataclass_params_iter_skip_seen():
    """A slot name redeclared by a subclass is yielded once, not twice."""

    class RedeclaredSlotParams(_DataclassParams):
        __slots__ = ("frozen",)  # Same name the base class already declares.

    params = object.__new__(RedeclaredSlotParams)
    keys = list(params)
    assert keys.count("frozen") == 1
    assert len(keys) == len(set(keys))
    assert "weakref_slot" in keys


def test_dataclass_params_create_missing_value():
    """Test _DataclassParams.create with missing values (line 184)."""
    existing = _DataclassParams(init=True, repr=True)

    # Create new params without specifying all fields
    # The function should skip fields where v is missing.
    new = _DataclassParams.create(existing)

    # Should inherit from existing.
    assert new.init is True
    assert new.repr is True
    assert new.kw_only is True


def test_dataclass_params_create_preserves_nondefault_existing_values() -> None:
    """Creation inherits every explicit value from the existing parameters."""
    existing = _DataclassParams(
        init=False,
        repr=False,
        eq=False,
        order=True,
        unsafe_hash=True,
        frozen=True,
        match_args=False,
        kw_only=False,
        slots=False,
        weakref_slot=False,
    )
    new = _DataclassParams.create(existing)
    assert list(new) == list(existing)
    assert all(getattr(new, key) is getattr(existing, key) for key in new)


def test_dataclass_params_create_keeps_defaults_for_missing_values() -> None:
    """Creation leaves default values when existing fields are absent."""
    existing = object.__new__(_DataclassParams)
    existing.init = False
    new = _DataclassParams.create(existing)
    assert new.init is False
    assert new.repr is True
    assert new.kw_only is True


class _Probe(Protocol):
    x: int


def _fails(build: Callable[[], object], error: type[Exception]) -> bool:
    try:
        build()
    except error:
        return True
    return False


def _shows(flag: str, kind: type[_Probe]) -> bool:
    """Return whether ``kind`` shows ``flag`` as set, by what ``dataclass`` built."""
    generated = {
        "init": "__init__",
        "repr": "__repr__",
        "eq": "__eq__",
        "order": "__lt__",
        "match_args": "__match_args__",
    }
    if flag in generated:
        return generated[flag] in vars(kind)
    if flag == "unsafe_hash":
        # With ``eq`` and no ``unsafe_hash``, ``dataclass`` sets ``__hash__`` to None.
        return vars(kind).get("__hash__") is not None
    if flag == "frozen":
        return _fails(lambda: setattr(kind(), "x", 2), dataclasses.FrozenInstanceError)
    if flag == "kw_only":
        return _fails(lambda: cast("Callable[[int], object]", kind)(1), TypeError)
    if flag == "slots":
        return not hasattr(kind(), "__dict__")
    return not _fails(lambda: weakref.ref(kind()), TypeError)


@pytest.mark.parametrize(
    "flag",
    [
        "init",
        "repr",
        "eq",
        "order",
        "unsafe_hash",
        "frozen",
        "match_args",
        "kw_only",
        "slots",
        "weakref_slot",
    ],
)
@pytest.mark.parametrize("value", [True, False])
def test_each_dataclass_flag_reaches_the_built_class(flag: str, value: bool) -> None:
    namespace: dict[str, object] = {"__annotations__": {"x": int}, "x": 0}
    kind = cast(type[_Probe], type("Probe", (Fig,), namespace, **{flag: value}))

    assert _shows(flag, kind) is value


def test_fig_update_skip_missing():
    """Test Fig.update with skip_missing=True."""

    class TestConfig(Fig):
        x: int = 1
        y: float = 2.0

    cfg = TestConfig()

    # Update existing fields with skip_missing=True (should work)
    cfg.update(skip_missing=True, x=10, y=20)
    assert cfg.x == 10
    assert cfg.y == 20

    # Try to update non-existent field with skip_missing=True (should skip it)
    cfg.update(skip_missing=True, x=100, z=999)
    assert cfg.x == 100  # `x` was updated.
    assert cfg.y == 20  # `y` unchanged.
    assert not hasattr(cfg, "z")  # Z was skipped.


@pytest.mark.parametrize("skip_missing", [True, False])
def test_update_leaves_the_finalized_flag_alone(skip_missing: bool) -> None:
    cfg = _MutableConfig()

    cfg.update(skip_missing=skip_missing, _finalized=True)

    assert getattr(cfg, "_finalized", None) is False


def test_finalized_keeps_a_list_two_fields_share() -> None:
    class Pair(Fig):
        a: object = None
        b: object = None

    shared: list[int] = [1]

    finalized = Pair(a=shared, b=shared).finalized()

    assert finalized.a is finalized.b
    assert finalized.a is not shared


class Animal:
    class Config(Fig["Animal"]):
        name: str = "animal"

    def __init__(self, config: Config):
        self.name = config.name


class Dog(Animal):
    class Config(Makes["Dog"], Animal.Config):
        breed: str = "mutt"

    def __init__(self, config: Config):
        super().__init__(config)
        self.breed = config.breed


def test_inherited_config_make_returns_child():
    dog: Dog = Dog.Config(name="Rex", breed="labrador").make()
    assert dog.name == "Rex"
    assert dog.breed == "labrador"


def test_inherited_config_parent_class_tracks_child():
    assert Animal.Config.parent_class is Animal
    assert Dog.Config.parent_class is Dog


def test_inherited_config_base_still_makes_parent():
    animal: Animal = Animal.Config(name="Spot").make()
    assert type(animal) is Animal
    assert animal.name == "Spot"


def test_builds_not_in_mro():
    """Makes should not appear in the runtime MRO."""
    mro_names = [c.__name__ for c in Dog.Config.__mro__]
    assert "Makes" not in mro_names
    assert "Fig" in mro_names


# ---------------------------------------------------------------------------
# Patterns that exercise Makeable covariance + parent_class.
# Replicates the Base -> Derived -> Composite hierarchy from real usage.
# ---------------------------------------------------------------------------


class Base:
    """Base class with Config(Fig["Base"])."""

    class Config(Fig["Base"]):
        x: float = 1.0

    def __init__(self, config: Config) -> None:
        self.x = config.x


class Derived(Base):
    """Child whose Config uses Makes to re-bind parent_class."""

    class Config(Makes["Derived"], Base.Config):
        y: float = 2.0

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.y = config.y


class Composite:
    """Container whose Config has a field typed Makeable[Derived].

    This is the pattern that breaks: Derived.Config inherits from
    Base.Config, so the inherited parent_class is type[Base],
    but Makeable[Derived] expects parent_class -> type[Derived].
    """

    class Config(Fig["Composite"]):
        part: Makeable[Derived] = field(default_factory=Derived.Config)

    def __init__(self, config: Config) -> None:
        self.part = config.part.make()


def test_makeable_field_with_inherited_config():
    """Makeable[Derived] field accepts Derived.Config (inherits from Base.Config)."""
    cfg = Composite.Config()
    obj = cfg.make()
    assert isinstance(obj.part, Derived)


def test_makeable_field_assignment():
    """Assigning Derived.Config to a Makeable[Derived] field works."""
    cfg = Composite.Config()
    cfg.part = Derived.Config(x=0.1, y=0.2)
    obj = cfg.make()
    assert obj.part.x == 0.1
    assert obj.part.y == 0.2


def test_inherited_config_parent_class_is_child():
    """Makes re-binds parent_class to the child, not the parent."""
    assert Base.Config.parent_class is Base
    assert Derived.Config.parent_class is Derived


def test_makeable_covariance():
    """Makeable[Base] should accept Derived.Config (Derived <: Base)."""
    cfg: Makeable[Base] = Derived.Config()
    result = cfg.make()
    assert type(result) is Derived
    assert result.y == 2.0


def test_inline_config_satisfies_makeable():
    """InlineConfig/PartialConfig must satisfy Makeable (no parent_class needed)."""
    inline: Makeable[int] = InlineConfig(int, "42")
    assert inline.make() == 42

    partial_cfg: Makeable[Callable[..., int]] = PartialConfig(int, "42")
    assert partial_cfg.make()() == 42


def test_makeable_requires_more_than_the_three_methods():
    """make/finalize/update alone do not satisfy Makeable.

    Guards the documented contract: ``_finalized``, ``parent_class``,
    ``finalized`` and ``copy_tree`` belong to the protocol too, so a class
    carrying only the three obvious methods is rejected by isinstance.
    """

    class ThreeMethods:
        def make(self) -> object:
            return object()

        def finalize(self) -> Self:
            return self

        def update(self, *_args: object, **_kwargs: object) -> Self:
            return self

    class EveryMember(ThreeMethods):
        _finalized = False
        is_finalized = False
        parent_class: type | None = None

        def copy_tree(self, visited: dict[int, object] | None = None) -> Self:
            del visited
            return self

        def finalized(self) -> Self:
            return self

    assert not isinstance(ThreeMethods(), Makeable)
    assert isinstance(EveryMember(), Makeable)


def test_require_defaults_error_message():
    """Test that missing default raises TypeError with helpful message."""
    with pytest.raises(TypeError, match="has no default value"):

        class Bad(Fig, require_defaults=True):  # pyright: ignore[reportUnusedClass] -- The class definition is created only to assert the required-defaults error.
            x: int  # No default.


def test_fig_forwards_mixin_class_keywords() -> None:
    class ClassKeywordMixin:
        option = ""

        def __init_subclass__(
            cls,
            *,
            option: str | None = None,
            **kwargs: object,
        ) -> None:
            super().__init_subclass__(**kwargs)
            if option is not None:
                cls.option = option

    class Config(ClassKeywordMixin, Fig, option="configured"):
        value: int = 0

    assert Config.option == "configured"
    assert Config().value == 0


def test_finalize_with_nested_dict():
    """Test finalize recursively walks mapping values."""

    class Inner(Fig):
        v: int = 0

    class Outer(Fig):
        d: dict[str, Inner] = field(default_factory=lambda: {"a": Inner(v=1)})

    cfg = Outer()
    finalized = cfg.finalize()
    inner = finalized.d["a"]
    assert getattr(inner, "_finalized", False) is True


def test_finalize_with_nested_set():
    """Test finalize recursively walks set values."""

    class Container(Fig):
        s: frozenset[int] = frozenset({1, 2, 3})

    cfg = Container()
    finalized = cfg.finalize()
    assert finalized.s == frozenset({1, 2, 3})


def test_finalize_with_namedtuple():
    """Test finalize recursively walks namedtuple elements."""

    class Point(NamedTuple):
        x: int
        y: int

    class Config(Fig):
        p: Point = Point(1, 2)

    cfg = Config()
    finalized = cfg.finalize()
    assert finalized.p == Point(1, 2)


def test_finalize_with_plain_tuple():
    """Test finalize recursively walks plain tuples."""

    class Inner(Fig):
        v: int = 0

    class Config(Fig):
        t: tuple[Inner, ...] = (Inner(),)

    cfg = Config()
    finalized = cfg.finalize()
    assert getattr(finalized.t[0], "_finalized", False) is True


def test_finalize_skips_non_data_objects():
    """Test finalize skips objects without __dataclass_fields__ or own __slots__."""

    class Config(Fig):
        logger: logging.Logger = logging.getLogger("test")

    cfg = Config()
    # Should not crash when encountering a logger.
    finalized = cfg.finalize()
    assert finalized.logger is not None


def test_finalize_recurses_into_dataclass_objects():
    """Test finalize recurses into nested dataclass objects."""

    @dataclasses.dataclass  # house-ignore[dataclass] -- A plain stdlib dataclass is the subject under test.
    class PlainDC:
        value: int = 0

    class Config(Fig):
        nested: PlainDC = field(default_factory=PlainDC)

    cfg = Config()
    finalized = cfg.finalize()
    assert finalized.nested.value == 0


def test_update_source_with_attribute_error():
    """Test update handles source where getattr raises AttributeError."""

    class BadSource:
        __slots__ = ("x", "y")  # pyright: ignore[reportUninitializedInstanceVariable] -- The test deliberately leaves slot y uninitialized.

        def __init__(self):
            self.x = 1
            # ``y`` is intentionally uninitialized.

    class Config(Fig):
        x: int = 0
        y: int = 0

    cfg = Config()
    source = BadSource()
    # Should skip y since it raises AttributeError.
    cfg.update(source, skip_missing=True)
    assert cfg.x == 1


def test_update_propagates_target_assignment_error() -> None:
    @dataclasses.dataclass(slots=True, kw_only=True)
    class Source:
        x: int = 1

    class Config(Fig):
        @property
        def x(self) -> int:
            return 0

    with pytest.raises(AttributeError):
        Config().update(Source())


def test_repr_pretty_normal():
    """Test _repr_pretty_ IPython hook normal path."""

    class Config(Fig):
        x: int = 42

    class MockPrinter:
        def __init__(self):
            self.text_calls: list[str] = []

        def text(self, text: str) -> None:
            self.text_calls.append(text)

    cfg = Config()
    p = MockPrinter()
    cfg._repr_pretty_(p, cycle=False)
    assert len(p.text_calls) == 1
    assert "Config" in p.text_calls[0]


def test_repr_pretty_cycle():
    """Test _repr_pretty_ IPython hook cycle path."""

    class Config(Fig):
        x: int = 42

    class MockPrinter:
        def __init__(self):
            self.text_calls: list[str] = []

        def text(self, text: str) -> None:
            self.text_calls.append(text)

    cfg = Config()
    p = MockPrinter()
    cfg._repr_pretty_(p, cycle=True)
    assert len(p.text_calls) == 1
    assert "..." in p.text_calls[0]


def test_dataclass_params_iter_with_string_slots():
    """Test _DataclassParams.__iter__ handles string __slots__."""

    class StringSlotParams(_DataclassParams):
        __slots__ = "extra"  # noqa: PLC0205 -- The string form is the branch-test fixture.
        extra: bool

    params = StringSlotParams()
    params.extra = True
    keys = list(params)
    assert "extra" in keys


def test_finalize_with_uninitialized_slot():
    """Test finalize handles uninitialized slots gracefully."""

    class Config(Fig, slots=False):
        __slots__ = ("_lazy",)
        x: int = 1

    cfg = Config()
    # _lazy slot is not initialized -- finalize should skip it.
    finalized = cfg.finalize()
    assert finalized.x == 1


def test_update_source_skip_missing_filters_source_fields():
    """Test update with skip_missing filters source fields not in target."""

    class SmallConfig(Fig):
        x: int = 0

    class BigSource(Fig):
        x: int = 99
        extra: str = "not in target"

    cfg = SmallConfig()
    source = BigSource()
    cfg.update(source, skip_missing=True)
    assert cfg.x == 99
    assert not hasattr(cfg, "extra")


def test_dataclass_params_create_missing_from_both():
    """Test _DataclassParams.create when field missing from both existing and kwargs."""

    class SparseParams(_DataclassParams):
        __slots__ = ("custom_field",)  # pyright: ignore[reportUninitializedInstanceVariable] -- The test exercises an unset custom slot.

    existing = SparseParams()
    # custom_field is NOT set on existing → getattr returns missing → continue.
    new = _DataclassParams.create(existing)
    assert new.init is True  # Standard fields still work.


def test_finalize_value_recurses_into_slotted_object_with_nested_config():
    """Test finalize_value recurses into objects with own __slots__ containing configs."""

    class Inner(Fig):
        v: int = 0

    class Wrapper:
        __slots__ = ("child",)

        def __init__(self, child: object):
            self.child = child

    class Config(Fig):
        w: Wrapper = field(default_factory=lambda: Wrapper(Inner()))

    cfg = Config()
    finalized = cfg.finalize()
    assert getattr(finalized.w.child, "_finalized", False) is True


def test_finalize_value_slotted_object_with_uninitialized_slot():
    """Test finalize_value skips uninitialized slots on non-dataclass objects."""

    class Wrapper:
        __slots__ = ("initialized", "uninitialized")  # pyright: ignore[reportUninitializedInstanceVariable] -- The test exercises graceful handling of an unset slot.

        def __init__(self):
            self.initialized = 42
            # Uninitialized is intentionally not set.

    class Config(Fig):
        w: Wrapper = field(default_factory=Wrapper)

    cfg = Config()
    finalized = cfg.finalize()
    assert finalized.w.initialized == 42


def test_pformat_method():
    """Test the pformat method on Maker."""

    class MyClass:
        class Config(Fig):
            x: int = 0
            y: str = "hello"

        def __init__(self, config: Config):
            pass

    cfg = MyClass.Config(x=42)
    result = cfg.pformat()
    assert "Config" in result
    assert "x=42" in result


def test_diff_defaults_labels_and_direction() -> None:
    class Config(Fig):
        value: int = 2
        """Value to compare."""

    before = Config()
    after = Config()
    after.value = 3
    result = before.udiff(after, color=False)
    assert result == (
        "--- \n+++ \n@@ -1 +1 @@\n"
        f"-{Config.__qualname__}(value=2)\n+{Config.__qualname__}(value=3)"
    )
    assert before.udiff(Config(), color=False) == ""
    assert before.udiff(after, color=False).startswith("--- \n+++ \n")
    assert f"-{Config.__qualname__}()" in before.udiff(
        after,
        color=False,
        hide_default_values=True,
        width=12,
    )
    wrapped = before.udiff(after, indent=3, width=12)
    assert "-      value=2" in wrapped
    assert "+      value=3" in wrapped


def test_diff_format_options_and_context() -> None:
    before = Parent.Config()
    after = Parent.Config()
    after.b = 3
    result = before.udiff(
        after,
        color=False,
        n=0,
        indent=3,
        width=12,
        depth=None,
        compact=True,
        sort_dicts=True,
        underscore_numbers=False,
        finalize=False,
        mask_memory_addresses=False,
        extra_compact=True,
        continuation_pipe=None,
        hide_default_values=False,
        short_sequence_max_width=9,
    )
    assert result == ("--- \n+++ \n@@ -3 +3 @@\n-      b=2.1783\n+      b=3")
    assert "a=1.618" not in result


def test_udiff_multiple_variants_share_one_baseline() -> None:
    baseline = BaseConfig()
    first = BaseConfig()
    first.a = 2
    second = BaseConfig()
    second.a = 3
    result = baseline.udiff(first, second, finalize=False, color=False)
    assert "config[0] → config[1]" in result
    assert "config[0] → config[2]" in result
    assert result.count("-BaseConfig(a=1.618)") == 2
    assert "+BaseConfig(a=2)" in result
    assert "+BaseConfig(a=3)" in result
    assert baseline.udiff(BaseConfig(), first, color=False).count("config[0] →") == 1


def test_udiff_side_by_side_multiple_variants() -> None:
    baseline = BaseConfig()
    first = BaseConfig()
    first.a = 2
    second = BaseConfig()
    second.a = 3
    result = baseline.udiff(
        first,
        second,
        mode="sxs",
        finalize=False,
        color=False,
        width=120,
    )
    assert "config[0]" in result
    assert "config[1]" in result
    assert "config[2]" in result
    row = next(line for line in result.splitlines() if "BaseConfig(a=" in line)
    assert "BaseConfig(a=1.618)" in row
    assert "BaseConfig(a=2)" in row
    assert "BaseConfig(a=3)" in row
    assert baseline.udiff(BaseConfig(), mode="sxs") == ""


def test_udiff_fields_paths_missing_and_inline_arguments() -> None:
    class Before(Fig):
        value: object = None
        """Value to compare."""

        removed: int = 2
        """Removed field."""

    class After(Fig):
        value: object = None
        """Value to compare."""

        added: object = None
        """Added field."""

    before = Before()
    before.value = PartialConfig(int, base=10)
    after = After()
    after.value = PartialConfig(int, base=16)
    result = before.udiff(after, mode="fields", color=False, finalize=False)
    rows = [list(map(str.strip, line.split("│"))) for line in result.splitlines()]
    assert ["value.base", "10", "16"] in rows
    assert ["removed", "2", ""] in rows
    assert ["added", "", "None"] in rows
    assert "∅" not in result
    assert "Before" in result
    assert "After" in result
    assert before.udiff(before, mode="fields") == ""


def test_udiff_requires_a_comparison() -> None:
    with pytest.raises(
        ValueError,
        match=r"^udiff requires at least one comparison config$",
    ):
        BaseConfig().udiff()


def test_udiff_rejects_negative_context() -> None:
    with pytest.raises(ValueError, match=r"^n must be nonnegative$"):
        BaseConfig().udiff(BaseConfig(), n=-1)


def test_udiff_shows_three_lines_of_context_by_default() -> None:
    class Config(Fig):
        a: int = 1
        b: int = 1
        c: int = 1
        d: int = 1
        e: int = 1

    after = Config()
    after.e = 2

    lines = Config().udiff(after, color=False, width=8).splitlines()

    assert lines[2].startswith("@@")
    hunk = lines[3:]
    first_change = next(i for i, line in enumerate(hunk) if line[:1] in "-+")
    assert [line.strip() for line in hunk[:first_change]] == ["b=1,", "c=1,", "d=1,"]


def test_serialize_builds_mutable_containers_by_default() -> None:
    assert isinstance(BaseConfig().serialize(), dict)


class _Holding(Fig):
    child: BaseConfig = field(default_factory=BaseConfig)


def test_copy_tree_reuses_a_copy_the_caller_already_made() -> None:
    holder = _Holding()
    made = BaseConfig()

    copied = holder.copy_tree({id(holder.child): made})

    assert copied.child is made


class _Overriding(Fig):
    inner: BaseConfig = field(default_factory=BaseConfig)

    @override
    def copy_tree(self, visited: dict[int, object] | None = None) -> Self:
        return super().copy_tree(visited)


class _Across(Fig):
    outer: _Overriding = field(default_factory=_Overriding)
    leaf: BaseConfig = field(default_factory=BaseConfig)


def test_a_config_shared_across_an_overriding_copy_is_copied_once() -> None:
    across = _Across()
    across.leaf = across.outer.inner

    copied = across.copy_tree()

    assert copied.leaf is copied.outer.inner
    assert copied.leaf is not across.leaf


def test_a_config_built_outside_any_class_has_no_parent() -> None:
    # Built here, not at import, so a mutation run attributes the build to this test.
    kind = cast(type[Fig], type("Loose", (Fig,), {}))

    assert kind().parent_class is None
    with pytest.raises(ValueError, match=r"^Maker must be nested in a parent class$"):
        kind().make()


def test_maker_meta_passes_class_creation_on_to_the_next_metaclass() -> None:
    seen: list[tuple[str, tuple[type, ...], frozenset[str], dict[str, object]]] = []

    class Recording(type):
        def __init__(
            cls,
            name: str,
            bases: tuple[type, ...],
            attrs: dict[str, object],
            **kwargs: object,
        ) -> None:
            seen.append((name, bases, frozenset(attrs), kwargs))
            super().__init__(name, bases, attrs)

        def __new__(
            mcls,
            name: str,
            bases: tuple[type, ...],
            attrs: dict[str, object],
            **kwargs: object,
        ) -> Recording:
            del kwargs
            return super().__new__(mcls, name, bases, attrs)

    class Both(MakerMeta, Recording):
        pass

    made = Both("Made", (), {"x": 1}, flag=True)

    assert seen == [("Made", (), frozenset({"x"}), {"flag": True})]
    assert made.__name__ == "Made"


def test_inherited_state_methods_are_only_a_bases_custom_ones() -> None:
    class Plain:
        pass

    class Stateful:
        @override
        def __getstate__(self) -> object:
            return None

        def __setstate__(self, state: object) -> None:
            del state

    class Inheriting(Stateful):
        pass

    class Own(Stateful):
        @override
        def __getstate__(self) -> object:
            return None

    assert _inherited_state_methods(Plain) == {}
    assert _inherited_state_methods(Stateful) == {}
    assert _inherited_state_methods(Inheriting) == {
        "__getstate__": Stateful.__getstate__,
        "__setstate__": Stateful.__setstate__,
    }
    assert _inherited_state_methods(Own) == {"__setstate__": Stateful.__setstate__}


def test_a_root_maker_reports_no_parent_and_its_subclass_shares_it() -> None:
    """Only the first class of a hierarchy binds the None default."""
    # Built here, not at import, so a mutation run attributes the build to this test.
    root = MakerMeta("Root", (), {})
    child = MakerMeta("Child", (root,), {})

    assert "_parent_class" in vars(root)
    assert "_parent_class" not in vars(child)
    assert root._parent_class() is None


def test_udiff_colors_only_on_request_or_a_terminal() -> None:
    before = BaseConfig()
    after = BaseConfig()
    after.a = 2
    colored = before.udiff(after, color=True)
    assert "\x1b[31m-BaseConfig(a=1.618)\x1b[0m" in colored
    assert "\x1b[32m+BaseConfig(a=2)\x1b[0m" in colored
    plain = before.udiff(after)
    assert "\x1b[" not in plain
    assert "-BaseConfig(a=1.618)" in plain


@pytest.mark.parametrize("mode", ["bogus"])
def test_udiff_rejects_an_unknown_mode(mode: str) -> None:
    with pytest.raises(AssertionError, match="bogus"):
        BaseConfig().udiff(BaseConfig(), mode=cast(Literal["diff"], mode))


def test_diff_includes_different_class_defaults() -> None:
    class Before(Fig):
        value: int = 2
        """Original default."""

    class After(Fig):
        value: int = 3
        """Changed default."""

    result = Before().udiff(After(), color=False)
    assert f"-{Before.__qualname__}(value=2)" in result
    assert f"+{After.__qualname__}(value=3)" in result


def test_diff_finalization_and_nested_source_isolation() -> None:
    class Leaf(Fig):
        value: int = 2
        """Input value."""

        derived: int = 0
        """Derived value."""

        @override
        def finalize(self) -> Self:
            self.derived = self.value * 2
            return super().finalize()

    class Config(Fig):
        leaf: Leaf = field(default_factory=Leaf)
        """Nested configuration."""

    before = Config()
    after = Config()
    after.leaf.value = 3
    assert "derived=4" in before.udiff(after, color=False)
    assert "derived=6" in before.udiff(after, color=False)
    raw = before.udiff(after, finalize=False, color=False)
    assert "derived=0" in raw
    assert "derived=4" not in raw
    assert before.leaf.derived == after.leaf.derived == 0
    assert not before._finalized
    assert not after._finalized
    assert not before.leaf._finalized
    assert not after.leaf._finalized


def test_pprint_method(capsys: pytest.CaptureFixture[str]):
    """Test the pprint method on Maker."""

    class MyClass:
        class Config(Fig):
            x: int = 0

        def __init__(self, config: Config):
            pass

    cfg = MyClass.Config(x=42)
    cfg.pprint(color=False)
    captured = capsys.readouterr()
    assert "x=42" in captured.out


def test_pprint_method_with_stream():
    """Test pprint method with a custom stream."""

    class MyClass:
        class Config(Fig):
            x: int = 0

        def __init__(self, config: Config):
            pass

    cfg = MyClass.Config(x=42)
    buf = io.StringIO()
    cfg.pprint(stream=buf, color=False)
    assert "x=42" in buf.getvalue()


def test_pprint_method_colors_a_stream_when_asked() -> None:
    class MyClass:
        class Config(Fig):
            x: int = 0

        def __init__(self, config: Config):
            pass

    buf = io.StringIO()
    MyClass.Config(x=42).pprint(stream=buf, color=True)
    assert "\x1b[" in buf.getvalue()


def test_dataclass_params_create_missing_attr():
    """Test _DataclassParams.create skips keys missing from both kwargs and existing."""
    # Create an uninitialized _DataclassParams (no __init__ call, so slots are unset)
    existing = object.__new__(_DataclassParams)
    # Only set a subset of attributes.
    existing.init = True
    existing.repr = True
    # All other slots are unset -- getattr with default returns missing, so
    # they're skipped.
    result = _DataclassParams.create(existing)
    assert result.init is True
    assert result.repr is True


def test_make_twice_leaves_source_unmutated():
    """Two ``make()`` calls each finalize a fresh copy; the source stays pristine.

    ``make`` is ``copy_tree().finalize()``, so the source config is never
    mutated and each build applies derived defaults to its own copy.
    """

    class Thing:
        class Config(Fig["Thing"]):
            n: int = 0

            @override
            def finalize(self) -> Self:
                self = super().finalize()
                self.n += 1
                return self

        def __init__(self, config: Config) -> None:
            self.n = config.n

    cfg = Thing.Config()
    first = cfg.make()
    second = cfg.make()
    assert first.n == 1
    assert second.n == 1
    assert cfg.n == 0  # `source` config never mutated.


def test_failed_child_finalize_leaves_parent_retryable() -> None:
    class ChildConfig(Fig):
        fail: bool = True

        @override
        def finalize(self) -> Self:
            if self.fail:
                raise ValueError("child failed")
            return super().finalize()

    class Parent:
        class Config(Fig["Parent"]):
            child: ChildConfig = field(default_factory=ChildConfig)

        def __init__(self, config: Config) -> None:
            self.child = config.child

    config = Parent.Config()
    with pytest.raises(ValueError, match="child failed"):
        config.finalize()
    assert config._finalized is False
    config.child.fail = False

    made = config.make()

    assert made.child._finalized


def test_pformat_after_finalize_does_not_re_finalize():
    """``pformat`` skips an already-finalized config (its ``_finalized`` guard)."""

    class Cfg(Fig):
        n: int = 0

        @override
        def finalize(self) -> Self:
            self = super().finalize()
            self.n += 1
            return self

    cfg = Cfg()
    cfg.finalize()
    assert cfg.n == 1
    cfg.pformat()  # _try_to_finalize guards on _finalized; must not re-apply.
    assert cfg.n == 1


def test_finalize_finalizes_hashable_fig_in_frozenset():
    """A hashable (eq=False) Fig held in a frozenset is finalized.

    Set members must be hashable; an ``eq=False`` Fig is, so a frozenset can
    legally hold one. ``finalize_value`` must finalize it rather than skip the
    whole set.
    """

    class Leaf(Fig, eq=False):
        v: int = 0

        @override
        def finalize(self) -> Self:
            self = super().finalize()
            self.v = 99
            return self

    class Holder(Fig):
        s: frozenset[Leaf] = field(default_factory=frozenset[Leaf])

    holder = Holder(s=frozenset({Leaf()}))
    finalized = holder.copy_tree().finalize()
    member = next(iter(finalized.s))
    assert member.v == 99
    assert getattr(member, "_finalized", False) is True


def test_finalize_finalizes_hashable_fig_in_set():
    """A hashable (eq=False) Fig held in a mutable set is finalized."""

    class Leaf(Fig, eq=False):
        v: int = 0

        @override
        def finalize(self) -> Self:
            self = super().finalize()
            self.v = 99
            return self

    class Holder(Fig):
        s: set[Leaf] = field(default_factory=set[Leaf])

    holder = Holder(s={Leaf()})
    finalized = holder.copy_tree().finalize()
    member = next(iter(finalized.s))
    assert member.v == 99


def test_finalize_finalizes_hashable_fig_dict_key():
    """A hashable (eq=False) Fig used as a dict key is finalized and isolated.

    ``copy_tree`` copies the key and ``finalize_value`` finalizes it, so a
    Fig-keyed dict is handled like its values -- and the source is untouched.
    """

    class Key(Fig, eq=False):
        v: int = 0

        @override
        def finalize(self) -> Self:
            self = super().finalize()
            self.v = 99
            return self

    class Holder(Fig):
        d: dict[Key, str] = field(default_factory=dict[Key, str])

    source_key = Key()
    holder = Holder(d={source_key: "val"})
    finalized = holder.copy_tree().finalize()
    key = next(iter(finalized.d))
    assert key.v == 99
    assert finalized.d[key] == "val"
    assert key is not source_key  # `key` copied, source isolated.
    assert source_key.v == 0


def test_finalize_preserves_unchanged_tuple_identity():
    """A tuple whose elements finalize in place is preserved (not rebuilt).

    In-place finalize keeps each Fig's identity, so the tuple holding them is
    unchanged and is returned as-is -- matching ``copy_tree``'s preserve rule.
    """

    class Leaf(Fig):
        v: int = 0

        @override
        def finalize(self) -> Self:
            self = super().finalize()
            self.v = 99
            return self

    class Holder(Fig):
        t: tuple[Leaf, ...] = field(default_factory=lambda: (Leaf(),))

    holder = Holder()
    original_tuple = holder.t
    holder.finalize()
    assert holder.t is original_tuple  # Identity preserved.
    assert holder.t[0].v == 99  # Element finalized in place.


def test_finalize_finalizes_dict_with_leaf_keys():
    """A dict with ordinary (str) keys round-trips: values finalized, keys intact."""

    class Leaf(Fig):
        v: int = 0

        @override
        def finalize(self) -> Self:
            self = super().finalize()
            self.v = 99
            return self

    class Holder(Fig):
        d: dict[str, Leaf] = field(default_factory=lambda: {"k": Leaf()})

    finalized = Holder().copy_tree().finalize()
    assert finalized.d["k"].v == 99


def test_finalize_dag_finalizes_shared_child_once():
    """A config shared by two fields is finalized exactly once."""

    class Leaf(Fig):
        n: int = 0

        @override
        def finalize(self) -> Self:
            self.n += 1
            return super().finalize()

    class Root(Fig):
        a: Leaf = field(default_factory=Leaf)
        b: Leaf = field(default_factory=Leaf)

    shared = Leaf()
    root = Root(a=shared, b=shared)
    root.finalize()
    assert root.a is root.b
    assert root.a.n == 1  # `finalized` once, not twice.


class _RebuiltChild:
    """Child whose config's ``finalize`` increments a counter (non-idempotent)."""

    class Config(Fig["_RebuiltChild"]):
        n: int = 0

        @override
        def finalize(self) -> Self:
            self.n += 1  # non-idempotent: a second finalize is observable.
            return super().finalize()

    def __init__(self, config: Config) -> None:
        self.n = config.n


class _RebuildingParent:
    """Parent whose ``__init__`` rebuilds its child via ``child.make()``."""

    class Config(Fig["_RebuildingParent"]):
        child: _RebuiltChild.Config = field(default_factory=_RebuiltChild.Config)

    def __init__(self, config: Config) -> None:
        # Canonical build pattern: construct the nested component from its
        # already-finalized config.
        self.child = config.child.make()


class _Table:
    """A leaf that owns a value another leaf borrows."""

    class Config(Fig["_Table"]):
        value: int = 0

    def __init__(self, config: Config) -> None:
        self.value = config.value


class _Borrower(LateBound):
    """A LateBound leaf: reads a sibling named by path on the finished root."""

    class Config(Fig["_Borrower"]):
        tied: str = ""

    def __init__(self, config: Config) -> None:
        self.tied = config.tied
        self.bound_to: object = None
        self.bind_calls = 0

    @override
    def bind(self, root: object) -> None:
        self.bind_calls += 1
        self.bound_to = operator.attrgetter(self.tied)(root) if self.tied else root


class _Root:
    """A parent that builds its children in ``__init__`` via inner ``make``."""

    class Config(Fig["_Root"]):
        table: _Table.Config = field(default_factory=_Table.Config)
        head: _Borrower.Config = field(default_factory=_Borrower.Config)
        parts: list[Makeable[object]] = field(default_factory=list[Makeable[object]])

    def __init__(self, config: Config) -> None:
        # Built BEFORE ``table``: the reference points forward, so nothing
        # available at the borrower's own construction could resolve it.
        self.head = config.head.make()
        self.table = config.table.make()
        self.parts = [part.make() for part in config.parts]


def test_make_binds_late_bound_leaves_against_the_outermost_root():
    """``bind(root)`` runs once per leaf, after the whole tree is built.

    The borrower is built BEFORE the table it points at, so nothing available
    at its own construction could have resolved the reference. Only the
    outermost ``make`` binds; the root's inner ``make`` calls do not, else the
    leaf would be bound against itself (or bound twice).
    """
    cfg = _Root.Config()
    cfg.table.value = 7
    cfg.head.tied = "table"

    root = cfg.make()

    assert root.head.bound_to is root.table
    assert root.head.bind_calls == 1


def test_make_binds_late_bound_leaves_reached_through_containers():
    cfg = _Root.Config()
    cfg.head.tied = "table"
    cfg.parts = [_Borrower.Config(tied="table")]

    root = cfg.make()

    borrower = root.parts[0]
    assert isinstance(borrower, _Borrower)
    assert borrower.bound_to is root.table
    assert borrower.bind_calls == 1


def test_make_binding_walk_treats_foreign_objects_as_leaves():
    """The bind walk follows data carriers only; it never probes a stranger.

    A built object routinely holds a module, a function, or a stdlib object,
    and ``getattr(x, "modules")`` on one of those is not free: a module or a
    registry with a dynamic ``__getattr__`` manufactures an attribute on
    demand (pytest turns ``pytest.mark.modules`` into a warning-as-error).
    """

    class Probe:
        def __getattr__(self, name: str) -> object:
            raise AssertionError(f"probed for {name!r}")

    class Holder:
        class Config(Fig["Holder"]):
            pass

        def __init__(self, config: Config) -> None:
            del config
            self.module = pytest
            self.function = test_make_binding_walk_treats_foreign_objects_as_leaves
            self.lock = threading.Lock()
            self.probe = Probe()

    Holder.Config().make()


def test_make_of_a_bare_late_bound_leaf_binds_it_to_itself():
    """A leaf made on its own IS the root; ``bind`` sees itself."""
    borrower = _Borrower.Config().make()

    assert borrower.bound_to is borrower
    assert borrower.bind_calls == 1


def test_parent_rebuilding_child_in_init_finalizes_child_once():
    """A parent that builds its child via ``child.make()`` finalizes it once.

    The canonical build pattern is a parent whose ``__init__`` constructs each
    nested component with ``config.child.make()``. ``make()`` on the parent
    already finalizes the whole tree (the child included) in its cascade; the
    ``__init__`` rebuild must NOT finalize the child a second time. A
    non-idempotent ``finalize`` (e.g. one that prepends a path prefix on every
    call) is corrupted by a double finalize, so the contract is "exactly once
    per ``make()`` boundary", matching the DAG shared-child guarantee.
    """
    built = _RebuildingParent.Config().make()
    assert built.child.n == 1  # `finalized` once, not twice.


def test_make_with_kwargs_passes_every_dataclass_field() -> None:
    """Decorator-generated configs construct parents from exact field kwargs."""

    @autofig
    class KwargsParent:
        def __init__(self, alpha: int = 2, beta: str = "b"):
            self.values = (alpha, beta)

    obj = KwargsParent.Config(alpha=7, beta="chosen").make()  # pyrefly: ignore[missing-attribute] -- pyrefly#1180: autofig Config.
    assert obj.values == (7, "chosen")


def test_make_without_kwargs_passes_the_finalized_config() -> None:
    """Ordinary nested configs receive the same finalized config object shape."""
    seen: list[object] = []

    class Parent:
        class Config(Fig["Parent"]):
            value: int = 1

        def __init__(self, config: Config) -> None:
            seen.append(config)
            self.value = config.value

    config = Parent.Config(value=9)
    obj = config.make()
    assert obj.value == 9
    assert len(seen) == 1
    assert isinstance(seen[0], Parent.Config)
    assert seen[0]._finalized is True


def test_update_skip_missing_continues_after_unknown_source_field() -> None:
    """Unknown source fields do not prevent later accepted fields from copying."""

    class Source(Fig):
        extra: int = 1
        x: int = 8

    class Config(Fig):
        x: int = 0

    config = Config()
    config.update(Source(), skip_missing=True)
    assert config.x == 8
    assert not hasattr(config, "extra")


def test_repr_pretty_cycle_uses_the_config_type_name() -> None:
    """IPython cycle rendering identifies the concrete config class."""

    class Config(Fig):
        value: int = 0

    class Printer:
        def __init__(self) -> None:
            self.texts: list[str] = []

        def text(self, text: str) -> None:
            self.texts.append(text)

    config = Config()
    printer = Printer()
    config._repr_pretty_(printer, cycle=True)
    assert printer.texts == ["Config(...)"]


def test_pformat_forwards_all_options(monkeypatch: pytest.MonkeyPatch) -> None:
    """Config formatting forwards every public option unchanged."""
    calls: dict[str, object] = {}

    def fake_pformat(config: object, **kwargs: object) -> str:
        calls["config"] = config
        calls.update(kwargs)
        return "formatted"

    monkeypatch.setattr(fig, "pformat", fake_pformat)
    config = Parent.Config()
    assert (
        config.pformat(
            indent=3,
            width=41,
            depth=5,
            compact=True,
            sort_dicts=True,
            underscore_numbers=False,
            finalize=False,
            mask_memory_addresses=False,
            extra_compact=False,
            continuation_pipe=7,
            hide_default_values=False,
            short_sequence_max_width=9,
        )
        == "formatted"
    )
    assert calls == {
        "config": config,
        "indent": 3,
        "width": 41,
        "depth": 5,
        "compact": True,
        "sort_dicts": True,
        "underscore_numbers": False,
        "finalize": False,
        "mask_memory_addresses": False,
        "extra_compact": False,
        "continuation_pipe": 7,
        "hide_default_values": False,
        "short_sequence_max_width": 9,
    }


def test_pprint_forwards_all_options(monkeypatch: pytest.MonkeyPatch) -> None:
    """Config printing forwards every public option unchanged."""
    calls: dict[str, object] = {}

    def fake_pprint(config: object, **kwargs: object) -> None:
        calls["config"] = config
        calls.update(kwargs)

    monkeypatch.setattr(fig, "pprint", fake_pprint)
    config = Parent.Config()
    config.pprint(
        stream=io.StringIO(),
        indent=3,
        width=41,
        depth=5,
        compact=True,
        sort_dicts=True,
        underscore_numbers=False,
        finalize=False,
        mask_memory_addresses=False,
        extra_compact=False,
        continuation_pipe=7,
        hide_default_values=False,
        short_sequence_max_width=9,
    )
    assert calls["config"] is config
    assert calls["indent"] == 3
    assert calls["width"] == 41
    assert calls["depth"] == 5
    assert calls["stream"] is not None
    assert calls["compact"] is True
    assert calls["sort_dicts"] is True
    assert calls["underscore_numbers"] is False
    assert calls["finalize"] is False
    assert calls["mask_memory_addresses"] is False
    assert calls["extra_compact"] is False
    assert calls["continuation_pipe"] == 7
    assert calls["hide_default_values"] is False
    assert calls["short_sequence_max_width"] == 9


def test_make_reports_unbound_config() -> None:
    """Making a standalone Fig reports its missing parent class."""
    with pytest.raises(ValueError, match=r"^Maker must be nested in a parent class$"):
        Fig().make()


def test_make_with_kwargs_defaults_to_false() -> None:
    """Configs without an explicit kwargs mode use positional construction."""
    assert Fig.make_with_kwargs is False


def test_update_applies_all_source_and_keyword_fields() -> None:
    """Update continues past unknown source and keyword fields."""

    class Source(Fig):
        a: int = 4
        unknown: int = 5

    config = Parent.Config()
    config.update(Source(), skip_missing=True, unknown=7, b=8)
    assert config.a == 4
    assert config.b == 8


@pytest.mark.parametrize("skip_missing", [False, True])
def test_update_with_no_source_applies_only_the_keywords(skip_missing: bool) -> None:
    config = Parent.Config()

    updated = config.update(None, skip_missing=skip_missing, b=8)

    assert updated is config
    assert (config.a, config.b) == (Parent.Config().a, 8)
    assert config.update(None) == config


def test_update_defaults_to_rejecting_unknown_source_fields() -> None:
    """The default update mode does not silently discard unknown fields."""

    class Source(Fig):
        unknown: int = 1

    with pytest.raises(AttributeError):
        fig.update(Parent.Config(), Source())


def test_update_continues_after_a_source_attribute_error() -> None:
    """An unset source slot does not hide later source fields."""

    class Source:
        __slots__ = ("aaa_unset", "value")  # pyright: ignore[reportUninitializedInstanceVariable] -- The unset slot is the test subject.

        def __init__(self) -> None:
            self.value = 9

    class Config(Fig):
        value: int = 0

    assert Config().update(Source()).value == 9


def test_finalize_replaces_a_child_when_finalize_returns_a_new_object() -> None:
    """A child finalize result is stored back on its parent."""

    class Child:
        def finalize(self) -> Self:
            return type(self)()

    class ParentConfig(Fig):
        child: object = field(default_factory=Child)

    config = ParentConfig()
    original = config.child
    config.finalize()
    assert config.child is not original


def test_serialize_and_deserialize_forward_hooks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Serialization methods pass options, hooks, and the import grant through."""
    hooks: Hooks = {Parent: (str, str)}
    encoded: PlainTree = {"k": 1}

    def fake_encode(
        config: object,
        *,
        dialect: Dialect,
        mutable: bool,
        hooks: Hooks,
    ) -> tuple[object, Dialect, bool, Hooks]:
        return config, dialect, mutable, hooks

    def fake_decode(
        tree: PlainTree,
        target: object,
        *,
        hooks: Hooks,
        allow_imports: bool,
    ) -> tuple[object, object, Hooks, bool]:
        return tree, target, hooks, allow_imports

    monkeypatch.setattr(fig, "to_plain", fake_encode)
    monkeypatch.setattr(fig, "from_plain", fake_decode)
    config = Parent.Config()
    assert config.serialize(dialect="python", mutable=False, hooks=hooks) == (
        config,
        "python",
        False,
        hooks,
    )
    assert config.deserialize(encoded, hooks=hooks) == (encoded, object, hooks, True)


def test_makes_alias_exposes_origin_and_type_argument() -> None:
    """Makes subscription retains generic metadata without entering the MRO."""

    class Alias(Protocol):
        __origin__: object
        __args__: tuple[object, ...]

        def __mro_entries__(self, bases: object) -> tuple[()]: ...

    alias = cast(Alias, cast(object, Makes[Parent]))
    assert alias.__origin__ is Makes
    assert alias.__args__ == (Parent,)
    assert alias.__mro_entries__((alias,)) == ()


def test_pformat_default_options_are_forwarded(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pformat's defaults preserve the documented rendering policy."""
    calls: dict[str, object] = {}

    def fake_pformat(config: object, **kwargs: object) -> str:
        calls["config"] = config
        calls.update(kwargs)
        return "formatted"

    monkeypatch.setattr(fig, "pformat", fake_pformat)
    config = Parent.Config()
    assert config.pformat() == "formatted"
    assert calls == {
        "config": config,
        "indent": 4,
        "width": 80,
        "depth": None,
        "compact": False,
        "sort_dicts": False,
        "underscore_numbers": True,
        "finalize": True,
        "mask_memory_addresses": True,
        "extra_compact": True,
        "continuation_pipe": 50,
        "hide_default_values": True,
        "short_sequence_max_width": 40,
    }


def test_pprint_default_options_are_forwarded(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pprint's defaults preserve the documented rendering policy."""
    calls: dict[str, object] = {}

    def fake_pprint(config: object, **kwargs: object) -> None:
        calls["config"] = config
        calls.update(kwargs)

    monkeypatch.setattr(fig, "pprint", fake_pprint)
    config = Parent.Config()
    config.pprint()
    assert calls == {
        "config": config,
        "color": None,
        "stream": None,
        "indent": 4,
        "width": 80,
        "depth": None,
        "compact": False,
        "sort_dicts": False,
        "underscore_numbers": True,
        "finalize": True,
        "mask_memory_addresses": True,
        "extra_compact": True,
        "continuation_pipe": 50,
        "hide_default_values": True,
        "short_sequence_max_width": 40,
    }


if __name__ == "__main__":
    from configgle.lib.testing.runner import test_main

    test_main(__file__)
