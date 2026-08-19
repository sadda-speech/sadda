"""sadda.navigate — a walkable corpus surface.

The corpus rows returned by :class:`sadda.Project` (``Bundle``, ``Tier``,
``Interval``, …) are frozen views with no handle back to the project they
came from, so traversing a corpus means joining ids by hand and knowing that
audio paths resolve against ``Project.root``. This module adds the thin layer
that makes a corpus *walkable*::

    import sadda

    proj = sadda.open_project("study/")

    for bundle in proj.iter_bundles():
        print(bundle.name, bundle.audio_path, bundle.speaker)
        for tier in bundle.iter_tiers():
            for ann in tier:
                print(" ", ann.start, ann.end, ann.label)

and the corpus-wide form a training loop wants, which spans bundles::

    for seg in proj.iter_annotations(tier="stress", label=["S0", "S1", "S2"]):
        x = seg.samples          # the excerpt, as a NumPy array
        y = seg.label
        who = seg.speaker_name

Nothing here is a new capability — it is ergonomics over
:meth:`sadda.Project.annotation_rows` and the existing accessors, so the
methods are attached to ``Project`` from Python (the same monkey-patch route
:meth:`sadda.Project.query` already takes).

**Audio is decoded lazily, and one file at a time.**
:meth:`Project.annotation_rows` returns rows bundle-major, so
``iter_annotations`` walks a corpus holding a single decoded WAV in memory
regardless of how many segments it yields. That only holds if you consume the
segments as you go: materialise the slices you need (``[s.samples for s in
…]``), not the segments themselves — a retained ``Segment`` keeps its
bundle's decoded audio alive.

**A whole file is decoded even for a short excerpt.** ``bundle.samples(a, b)``
slices an in-memory decode rather than reading a window off disk. That is fine
for utterance-length bundles and wrong for hour-long ones; the windowed reader
that would fix it is the deferred 2026-06-02 design.

Stability tier: PROVISIONAL.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator, Sequence

from sadda import _native
from sadda._stability import provisional

__all__ = [
    "AnnotationView",
    "BundleView",
    "Segment",
    "SpeakerView",
    "TierView",
]


def _parse_extra(extra: str | None) -> dict[str, Any]:
    """Parses a freeform JSON ``extra`` payload into a dict.

    Unset → ``{}``. A JSON object → itself. Anything else (a bare string, a
    list, unparseable text) → ``{"_raw": <the original text>}``, so the
    payload is never silently dropped.
    """
    if not extra:
        return {}
    try:
        parsed = json.loads(extra)
    except (TypeError, ValueError):
        return {"_raw": extra}
    return parsed if isinstance(parsed, dict) else {"_raw": extra}


class _AudioCache:
    """Holds at most one decoded bundle.

    Sized at one deliberately: the corpus query returns rows bundle-major, so
    a single slot is all a forward walk ever needs, and a larger cache would
    quietly hold a corpus's worth of audio.
    """

    __slots__ = ("_project", "_bundle_id", "_audio")

    def __init__(self, project: Any) -> None:
        self._project = project
        self._bundle_id: int | None = None
        self._audio: Any = None

    def get(self, bundle_id: int) -> Any:
        if bundle_id != self._bundle_id or self._audio is None:
            self._audio = self._project.load_audio(bundle_id)
            self._bundle_id = bundle_id
        return self._audio


class _Walk:
    """State shared by everything one traversal yields.

    Holds the single-slot audio cache plus lazily-built id→row lookups, so a
    walk over N segments costs one `bundles()` / `speakers()` listing rather
    than one per segment. Its lifetime is the traversal: two calls to
    `iter_annotations` don't share a cache, which is the honest scope — a
    longer-lived one would quietly pin a corpus's worth of audio.
    """

    __slots__ = ("project", "audio", "_bundles", "_speakers")

    def __init__(self, project: Any) -> None:
        self.project = project
        self.audio = _AudioCache(project)
        self._bundles: dict[int, Any] | None = None
        self._speakers: dict[int, Any] | None = None

    def bundle_view(self, bundle_id: int) -> BundleView:
        if self._bundles is None:
            self._bundles = {b.id: b for b in self.project.bundles()}
        row = self._bundles.get(bundle_id)
        if row is None:
            raise KeyError(f"no bundle {bundle_id} in this project")
        return BundleView(self.project, row, self.audio)

    def speaker_view(self, speaker_id: int) -> SpeakerView:
        if self._speakers is None:
            self._speakers = {s.id: s for s in self.project.speakers()}
        row = self._speakers.get(speaker_id)
        if row is None:
            raise KeyError(f"no speaker {speaker_id} in this project")
        return SpeakerView(self.project, row)


class _Bound:
    """A frozen corpus row plus the project it came from.

    Unknown attributes forward to the wrapped row, so every field of the
    underlying ``Bundle`` / ``Tier`` / ``Interval`` stays reachable.
    """

    __slots__ = ("_project", "_row")

    def __init__(self, project: Any, row: Any) -> None:
        self._project = project
        self._row = row

    def __getattr__(self, name: str) -> Any:
        # Private names are never forwarded: `self._row` is looked up inside
        # this method, so forwarding them would recurse if a slot is unset.
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return getattr(self._row, name)
        except AttributeError:
            raise AttributeError(
                f"{type(self).__name__} has no attribute {name!r}"
            ) from None

    @property
    def project(self) -> Any:
        """The :class:`sadda.Project` this object was reached through."""
        return self._project

    @property
    def row(self) -> Any:
        """The wrapped frozen corpus row."""
        return self._row

    @property
    def meta(self) -> dict[str, Any]:
        """The row's ``extra`` JSON payload, parsed. See :func:`_parse_extra`."""
        return _parse_extra(getattr(self._row, "extra", None))


# [docs:sadda.SpeakerView]  — re-exported from `sadda/__init__.py`, so the
# source-link scanner can't derive it from the PyO3 bindings.
@provisional
class SpeakerView(_Bound):
    """A :class:`sadda.Speaker` that can reach its own recordings."""

    __slots__ = ()

    def bundles(self) -> list[BundleView]:
        """The bundles recorded by this speaker."""
        return list(self._project.iter_bundles(speaker=self._row.id))

    def __repr__(self) -> str:
        return f"SpeakerView(id={self._row.id}, name={self._row.name!r})"


# [docs:sadda.BundleView]  — re-exported from `sadda/__init__.py`, so the
# source-link scanner can't derive it from the PyO3 bindings.
@provisional
class BundleView(_Bound):
    """A :class:`sadda.Bundle` that knows its project: where its audio lives,
    who recorded it, and what is annotated on it.
    """

    __slots__ = ("_cache",)

    def __init__(self, project: Any, row: Any, cache: _AudioCache | None = None) -> None:
        super().__init__(project, row)
        self._cache = cache if cache is not None else _AudioCache(project)

    @property
    def audio_path(self) -> Path:
        """Absolute path to the bundle's WAV."""
        return Path(self._project.root) / self._row.audio_relative_path

    @property
    def duration_seconds(self) -> float:
        """Duration from the stored header — no decode."""
        return self._row.n_frames / self._row.sample_rate

    def audio(self) -> Any:
        """The decoded :class:`sadda.Audio`. Decodes the *whole* file on first
        use and caches it; see the module docstring on cache lifetime.
        """
        return self._cache.get(self._row.id)

    def samples(self, start: float | None = None, end: float | None = None) -> Any:
        """The interleaved samples between ``start`` and ``end`` seconds, as a
        NumPy array. Both bounds are optional and are clamped to the file.
        """
        audio = self.audio()
        data = audio.samples
        if start is None and end is None:
            return data
        rate, channels = audio.sample_rate, audio.channels
        n_frames = self._row.n_frames
        lo = 0 if start is None else min(max(int(round(start * rate)), 0), n_frames)
        hi = n_frames if end is None else min(max(int(round(end * rate)), lo), n_frames)
        return data[lo * channels : hi * channels]

    @property
    def speaker(self) -> SpeakerView | None:
        """The speaker who recorded this bundle, or ``None``."""
        if self._row.speaker_id is None:
            return None
        return SpeakerView(self._project, self._project.get_speaker(self._row.speaker_id))

    @property
    def session(self) -> Any | None:
        """The session this bundle belongs to, or ``None``."""
        if self._row.session_id is None:
            return None
        return self._project.get_session(self._row.session_id)

    def tiers(self) -> list[TierView]:
        """Every tier on this bundle."""
        return list(self.iter_tiers())

    def iter_tiers(self) -> Iterator[TierView]:
        """Yields each tier on this bundle."""
        for tier in self._project.tiers(self._row.id):
            yield TierView(self._project, tier, self)

    def tier(self, name: str) -> TierView:
        """The tier with this name. Tier names are unique within a bundle.

        Raises ``KeyError`` if the bundle has no such tier — naming what is
        actually there, since a silent ``None`` here usually surfaces much
        later as an empty training set.
        """
        for tier in self.iter_tiers():
            if tier.name == name:
                return tier
        available = [t.name for t in self.iter_tiers()]
        raise KeyError(f"bundle {self._row.name!r} has no tier {name!r}; has {available}")

    def __repr__(self) -> str:
        return (
            f"BundleView(id={self._row.id}, name={self._row.name!r}, "
            f"duration={self.duration_seconds:.3f}s)"
        )


# [docs:sadda.TierView]  — re-exported from `sadda/__init__.py`, so the
# source-link scanner can't derive it from the PyO3 bindings.
@provisional
class TierView(_Bound):
    """A :class:`sadda.Tier` that iterates its own annotations.

    Iterating a sparse tier yields :class:`AnnotationView`. Iterating a dense
    tier raises — its samples live in a Parquet sidecar, reachable through
    :meth:`frame`.
    """

    __slots__ = ("_bundle",)

    _SPARSE = ("interval", "point", "reference")

    def __init__(self, project: Any, row: Any, bundle: BundleView | None = None) -> None:
        super().__init__(project, row)
        self._bundle = bundle

    @property
    def bundle(self) -> BundleView:
        """The bundle this tier hangs off."""
        if self._bundle is None:
            self._bundle = BundleView(self._project, self._get_bundle_row())
        return self._bundle

    def _get_bundle_row(self) -> Any:
        for bundle in self._project.bundles():
            if bundle.id == self._row.bundle_id:
                return bundle
        raise KeyError(f"tier {self._row.id} references missing bundle {self._row.bundle_id}")

    def annotations(self) -> list[AnnotationView]:
        """Every annotation on this tier, in time order."""
        return list(self)

    def __iter__(self) -> Iterator[AnnotationView]:
        kind = self._row.type
        if kind == "interval":
            rows = self._project.intervals(self._row.id)
        elif kind == "point":
            rows = self._project.points(self._row.id)
        elif kind == "reference":
            rows = self._project.references_for(self._row.id)
        else:
            raise TypeError(
                f"tier {self._row.name!r} is dense ({kind}); iterate its samples "
                f"via tier.frame() or Project.read_{kind}(...)"
            )
        for row in rows:
            yield AnnotationView(self._project, row, self)

    def __len__(self) -> int:
        # Counted off the iterator, not `annotations()` — `list(self)` consults
        # `__len__` as a length hint, so routing through it would recurse.
        return sum(1 for _ in self)

    def frame(self) -> Any:
        """This tier's rows as a ``polars.DataFrame`` (:meth:`sadda.Project.query`).
        Works for dense tiers too, reading the Parquet sidecar.
        """
        return self._project.query(self._row.id)

    def __repr__(self) -> str:
        return (
            f"TierView(id={self._row.id}, name={self._row.name!r}, type={self._row.type!r})"
        )


# [docs:sadda.AnnotationView]  — re-exported from `sadda/__init__.py`, so the
# source-link scanner can't derive it from the PyO3 bindings.
@provisional
class AnnotationView(_Bound):
    """One annotation that knows its tier, its bundle, and its audio.

    ``start`` / ``end`` / ``time`` are normalised across interval and point
    rows: an interval fills ``start`` and ``end`` and leaves ``time`` ``None``;
    a point does the reverse. Reference rows leave all three ``None``.
    """

    __slots__ = ("_tier",)

    def __init__(self, project: Any, row: Any, tier: TierView) -> None:
        super().__init__(project, row)
        self._tier = tier

    @property
    def tier(self) -> TierView:
        """The tier this annotation sits on."""
        return self._tier

    @property
    def bundle(self) -> BundleView:
        """The bundle this annotation sits in."""
        return self._tier.bundle

    @property
    def start(self) -> float | None:
        """Interval start in seconds; ``None`` on a point or reference row."""
        return getattr(self._row, "start_seconds", None)

    @property
    def end(self) -> float | None:
        """Interval end in seconds; ``None`` on a point or reference row."""
        return getattr(self._row, "end_seconds", None)

    @property
    def time(self) -> float | None:
        """Point time in seconds; ``None`` on an interval or reference row."""
        return getattr(self._row, "time_seconds", None)

    @property
    def duration(self) -> float | None:
        """Interval duration in seconds; ``None`` if the row has no extent."""
        if self.start is None or self.end is None:
            return None
        return self.end - self.start

    @property
    def parent(self) -> AnnotationView | None:
        """The parent annotation in the parent tier, or ``None``.

        Resolved through the *parent tier's* type — annotation ids are only
        unique within their own table, so the parent tier is what says which
        table to look in.
        """
        parent_id = self._row.parent_annotation_id
        parent_tier_id = self._tier.row.parent_id
        if parent_id is None or parent_tier_id is None:
            return None
        parent_tier = TierView(
            self._project, self._project.get_tier(parent_tier_id), self._tier._bundle
        )
        for candidate in parent_tier:
            if candidate.row.id == parent_id:
                return candidate
        return None

    @property
    def samples(self) -> Any:
        """The audio under this annotation, as a NumPy array.

        An interval yields its window; a point yields the single frame at its
        time. Raises ``TypeError`` on a reference row, which has no extent.
        """
        if self.start is not None and self.end is not None:
            return self.bundle.samples(self.start, self.end)
        if self.time is not None:
            rate = self.bundle.row.sample_rate
            return self.bundle.samples(self.time, self.time + 1.0 / rate)
        raise TypeError("a reference annotation has no time extent, so no audio")

    def __repr__(self) -> str:
        where = f"start={self.start}" if self.start is not None else f"time={self.time}"
        return f"AnnotationView(id={self._row.id}, label={self._row.label!r}, {where})"


# [docs:sadda.Segment]  — re-exported from `sadda/__init__.py`, so the
# source-link scanner can't derive it from the PyO3 bindings.
@provisional
class Segment(_Bound):
    """One row of :meth:`Project.iter_annotations` — an annotation joined to
    its bundle, speaker, session, and parent label.

    Every column of the underlying ``AnnotationRow`` is reachable directly
    (``bundle_name``, ``speaker_name``, ``parent_label``, ``status``, …); this
    class adds the audio and the resolved objects on top.
    """

    __slots__ = ("_walk", "_bundle")

    def __init__(self, project: Any, row: Any, walk: _Walk) -> None:
        super().__init__(project, row)
        self._walk = walk
        self._bundle: BundleView | None = None

    @property
    def audio_path(self) -> Path:
        """Absolute path to the WAV this segment came from."""
        return Path(self._project.root) / self._row.audio_relative_path

    @property
    def start(self) -> float | None:
        """Interval start in seconds; ``None`` on a point row."""
        return self._row.start_seconds

    @property
    def end(self) -> float | None:
        """Interval end in seconds; ``None`` on a point row."""
        return self._row.end_seconds

    @property
    def time(self) -> float | None:
        """Point time in seconds; ``None`` on an interval row."""
        return self._row.time_seconds

    @property
    def duration(self) -> float | None:
        """Interval duration in seconds; ``None`` on a point row."""
        if self._row.start_seconds is None or self._row.end_seconds is None:
            return None
        return self._row.end_seconds - self._row.start_seconds

    @property
    def bundle(self) -> BundleView:
        """The bundle this segment came from, sharing the walk's audio cache."""
        if self._bundle is None:
            self._bundle = self._walk.bundle_view(self._row.bundle_id)
        return self._bundle

    @property
    def speaker(self) -> SpeakerView | None:
        """The speaker behind this segment, or ``None``."""
        if self._row.speaker_id is None:
            return None
        return self._walk.speaker_view(self._row.speaker_id)

    @property
    def samples(self) -> Any:
        """The audio under this segment, as a NumPy array."""
        if self._row.start_seconds is not None:
            return self.bundle.samples(self._row.start_seconds, self._row.end_seconds)
        rate = self._row.sample_rate
        return self.bundle.samples(self._row.time_seconds, self._row.time_seconds + 1.0 / rate)

    def __repr__(self) -> str:
        return (
            f"Segment(bundle={self._row.bundle_name!r}, tier={self._row.tier_name!r}, "
            f"label={self._row.label!r}, start={self._row.start_seconds}, "
            f"time={self._row.time_seconds})"
        )


# --------------------------------------------------------------------------
# Methods patched onto the PyO3 `Project`. PyO3 classes aren't subclass- or
# attribute-friendly, so — as with `Project.query` — the class object gets the
# methods directly. The type stubs don't reflect them; see the note in
# `sadda/__init__.py`.
# --------------------------------------------------------------------------


def _resolve_speaker_id(project: Any, speaker: int | str | None) -> int | None:
    """Accepts a speaker id or name and returns the id (``None`` passes through)."""
    if speaker is None or isinstance(speaker, int):
        return speaker
    for candidate in project.speakers():
        if candidate.name == speaker:
            return candidate.id
    raise KeyError(f"no speaker named {speaker!r} in this project")


# [docs:sadda.Project.iter_bundles]
def _iter_bundles(
    self: Any, *, speaker: int | str | None = None, session: int | None = None
) -> Iterator[BundleView]:
    """Yields every bundle as a :class:`~sadda.navigate.BundleView`, in id order.

    ``speaker`` accepts an id or a name; ``session`` accepts an id. The yielded
    bundles share one audio cache, so a walk that touches audio holds a single
    decoded file at a time.
    """
    speaker_id = _resolve_speaker_id(self, speaker)
    walk = _Walk(self)
    for bundle in self.bundles():
        if speaker_id is not None and bundle.speaker_id != speaker_id:
            continue
        if session is not None and bundle.session_id != session:
            continue
        yield BundleView(self, bundle, walk.audio)


# [docs:sadda.Project.bundle]
def _bundle(self: Any, key: int | str) -> BundleView:
    """One bundle by id or by name, as a :class:`~sadda.navigate.BundleView`.

    Raises ``KeyError`` if there is no such bundle, or if a name is ambiguous
    (bundle names are not enforced unique — reach for the id in that case).
    """
    matches = [
        b for b in self.bundles() if (b.id == key if isinstance(key, int) else b.name == key)
    ]
    if not matches:
        raise KeyError(f"no bundle {key!r} in this project")
    if len(matches) > 1:
        ids = [b.id for b in matches]
        raise KeyError(f"bundle name {key!r} is ambiguous: ids {ids}")
    return BundleView(self, matches[0])


# [docs:sadda.Project.iter_speakers]
def _iter_speakers(self: Any) -> Iterator[SpeakerView]:
    """Yields every speaker as a :class:`~sadda.navigate.SpeakerView`, in id order."""
    for speaker in self.speakers():
        yield SpeakerView(self, speaker)


# [docs:sadda.Project.iter_annotations]
def _iter_annotations(
    self: Any,
    *,
    tier: str | None = None,
    label: str | Sequence[str] | None = None,
    bundle: int | None = None,
    speaker: int | str | None = None,
) -> Iterator[Segment]:
    """Yields every matching annotation across the whole corpus as a
    :class:`~sadda.navigate.Segment` — the shape a training loop wants.

    Filters compose (AND) and are all optional: ``tier`` is a tier name,
    ``label`` one label or a sequence of them, ``bundle`` a bundle id, and
    ``speaker`` a speaker id or name. Reference and dense tiers never match.

    Segments arrive bundle-major and share one audio cache, so the walk holds
    a single decoded file at a time — provided segments are consumed rather
    than accumulated (see the module docstring).
    """
    labels = [label] if isinstance(label, str) else (list(label) if label is not None else None)
    rows = self.annotation_rows(
        tier=tier,
        label=labels,
        bundle_id=bundle,
        speaker_id=_resolve_speaker_id(self, speaker),
    )
    walk = _Walk(self)
    for row in rows:
        yield Segment(self, row, walk)


# [docs:sadda.Project.annotations]
def _annotations(
    self: Any,
    *,
    tier: str | None = None,
    label: str | Sequence[str] | None = None,
    bundle: int | None = None,
    speaker: int | str | None = None,
) -> Any:
    """The same query as :meth:`iter_annotations`, as a ``polars.DataFrame``.

    One row per annotation; columns are the joined
    :class:`sadda.AnnotationRow` fields plus an absolute ``audio_path``. Use
    this when the whole table is wanted at once — for a train/test split, a
    label histogram, or a hand-off to another tool — and ``iter_annotations``
    when the audio is wanted alongside.
    """
    import polars as pl

    labels = [label] if isinstance(label, str) else (list(label) if label is not None else None)
    rows = self.annotation_rows(
        tier=tier,
        label=labels,
        bundle_id=bundle,
        speaker_id=_resolve_speaker_id(self, speaker),
    )
    root = Path(self.root)
    columns: dict[str, list[Any]] = {
        "annotation_id": [r.annotation_id for r in rows],
        "tier_id": [r.tier_id for r in rows],
        "tier_name": [r.tier_name for r in rows],
        "tier_type": [r.tier_type for r in rows],
        "bundle_id": [r.bundle_id for r in rows],
        "bundle_name": [r.bundle_name for r in rows],
        "audio_path": [str(root / r.audio_relative_path) for r in rows],
        "sample_rate": [r.sample_rate for r in rows],
        "start_seconds": [r.start_seconds for r in rows],
        "end_seconds": [r.end_seconds for r in rows],
        "time_seconds": [r.time_seconds for r in rows],
        "label": [r.label for r in rows],
        "parent_annotation_id": [r.parent_annotation_id for r in rows],
        "parent_label": [r.parent_label for r in rows],
        "status": [r.status for r in rows],
        "note": [r.note for r in rows],
        "extra": [r.extra for r in rows],
        "speaker_id": [r.speaker_id for r in rows],
        "speaker_name": [r.speaker_name for r in rows],
        "session_id": [r.session_id for r in rows],
    }
    schema = {
        "annotation_id": pl.Int64,
        "tier_id": pl.Int64,
        "tier_name": pl.Utf8,
        "tier_type": pl.Utf8,
        "bundle_id": pl.Int64,
        "bundle_name": pl.Utf8,
        "audio_path": pl.Utf8,
        "sample_rate": pl.Int64,
        "start_seconds": pl.Float64,
        "end_seconds": pl.Float64,
        "time_seconds": pl.Float64,
        "label": pl.Utf8,
        "parent_annotation_id": pl.Int64,
        "parent_label": pl.Utf8,
        "status": pl.Utf8,
        "note": pl.Utf8,
        "extra": pl.Utf8,
        "speaker_id": pl.Int64,
        "speaker_name": pl.Utf8,
        "session_id": pl.Int64,
    }
    return pl.DataFrame(columns, schema=schema)


def _install() -> None:
    """Attaches the navigation methods to the PyO3 ``Project`` class."""
    _native.Project.iter_bundles = _iter_bundles  # type: ignore[attr-defined]
    _native.Project.bundle = _bundle  # type: ignore[attr-defined]
    _native.Project.iter_speakers = _iter_speakers  # type: ignore[attr-defined]
    _native.Project.iter_annotations = _iter_annotations  # type: ignore[attr-defined]
    _native.Project.annotations = _annotations  # type: ignore[attr-defined]
