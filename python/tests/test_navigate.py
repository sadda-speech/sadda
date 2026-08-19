"""Python-surface tests for the corpus-navigation layer (`sadda.navigate`):
walkable bundles / tiers / annotations, the corpus-wide `iter_annotations`
query, and the one-decode-at-a-time audio discipline it promises.

See the 2026-08-18 DEVLOG entry for the design.
"""

from __future__ import annotations

import json
import struct
import tempfile
import wave
from pathlib import Path

import pytest
import sadda


def _write_wav(path: Path, sample_rate: int = 16_000, seconds: float = 0.5) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        frames = b"".join(
            struct.pack("<h", int(10_000 * ((i % 100) / 100.0 - 0.5)))
            for i in range(int(sample_rate * seconds))
        )
        w.writeframes(frames)


def _stress_project(td: Path) -> sadda.Project:
    """Two bundles with a word→stress hierarchy plus a point tier. Only the
    first bundle is attributed to a speaker.
    """
    proj = sadda.new_project(td / "study", "study")
    alice = proj.add_speaker("Alice", sex="f")
    for name, speaker_id in [("b1", alice), ("b2", None)]:
        src = td / f"{name}.wav"
        _write_wav(src)
        bundle = proj.add_bundle(
            name, src, speaker_id=speaker_id, extra=json.dumps({"take": 1})
        )
        words = proj.add_tier(bundle, "word", "interval")
        word = proj.add_interval(words, 0.0, 0.2, label="above")
        stress = proj.add_tier(
            bundle, "stress", "interval", parent_id=words, cardinality="one_to_many"
        )
        proj.add_interval(stress, 0.0, 0.09, label="S0", parent_annotation_id=word)
        proj.add_interval(stress, 0.09, 0.20, label="S1", parent_annotation_id=word)
        pulses = proj.add_tier(bundle, "pulses", "point")
        proj.add_point(pulses, 0.05, label="p")
    return proj


# --------------------------------------------------------------------------
# Walking down: bundles → tiers → annotations
# --------------------------------------------------------------------------


def test_iter_bundles_resolves_audio_speaker_and_meta() -> None:
    with tempfile.TemporaryDirectory() as td:
        proj = _stress_project(Path(td))
        bundles = list(proj.iter_bundles())

        assert [b.name for b in bundles] == ["b1", "b2"]
        first = bundles[0]
        # The audio path is absolute and resolvable without joining by hand.
        assert first.audio_path.is_absolute()
        assert first.audio_path.is_file()
        # Duration comes from the stored header, so it costs no decode.
        assert first.duration_seconds == pytest.approx(0.5)
        assert first.speaker is not None
        assert first.speaker.name == "Alice"
        assert first.speaker.sex == "f"
        assert first.meta == {"take": 1}
        # Unattributed bundles report no speaker rather than raising.
        assert bundles[1].speaker is None


def test_bundle_view_forwards_the_underlying_row() -> None:
    with tempfile.TemporaryDirectory() as td:
        proj = _stress_project(Path(td))
        bundle = proj.bundle("b1")

        # Every field of the frozen row stays reachable through the wrapper.
        assert bundle.sample_rate == 16_000
        assert bundle.channels == 1
        assert bundle.n_frames == 8_000
        assert bundle.audio_relative_path.endswith(".wav")
        assert bundle.row.id == bundle.id

        with pytest.raises(AttributeError, match="no attribute 'nope'"):
            _ = bundle.nope


def test_bundle_lookup_by_id_and_name_and_the_misses() -> None:
    with tempfile.TemporaryDirectory() as td:
        proj = _stress_project(Path(td))
        by_name = proj.bundle("b1")
        by_id = proj.bundle(by_name.id)
        assert by_id.name == by_name.name

        with pytest.raises(KeyError, match="no bundle"):
            proj.bundle("nope")


def test_iter_bundles_filters_by_speaker_id_and_name() -> None:
    with tempfile.TemporaryDirectory() as td:
        proj = _stress_project(Path(td))
        alice = proj.speakers()[0]

        assert [b.name for b in proj.iter_bundles(speaker=alice.id)] == ["b1"]
        assert [b.name for b in proj.iter_bundles(speaker="Alice")] == ["b1"]
        with pytest.raises(KeyError, match="no speaker named"):
            list(proj.iter_bundles(speaker="Nobody"))


def test_tier_lookup_names_what_is_available_on_a_miss() -> None:
    with tempfile.TemporaryDirectory() as td:
        proj = _stress_project(Path(td))
        bundle = proj.bundle("b1")

        assert {t.name for t in bundle.iter_tiers()} == {"word", "stress", "pulses"}
        assert bundle.tier("stress").type == "interval"
        # A miss says what the bundle actually has — an empty result here
        # otherwise surfaces much later as an empty training set.
        with pytest.raises(KeyError, match="stres"):
            bundle.tier("stres")


def test_tier_iteration_yields_annotations_in_time_order() -> None:
    with tempfile.TemporaryDirectory() as td:
        proj = _stress_project(Path(td))
        stress = proj.bundle("b1").tier("stress")

        assert len(stress) == 2
        labels = [a.label for a in stress]
        assert labels == ["S0", "S1"]

        first = stress.annotations()[0]
        assert first.start == pytest.approx(0.0)
        assert first.end == pytest.approx(0.09)
        assert first.duration == pytest.approx(0.09)
        assert first.time is None  # interval row: no point time
        assert first.bundle.name == "b1"
        assert first.tier.name == "stress"


def test_point_tier_normalises_to_time_not_start_end() -> None:
    with tempfile.TemporaryDirectory() as td:
        proj = _stress_project(Path(td))
        point = proj.bundle("b1").tier("pulses").annotations()[0]

        assert point.time == pytest.approx(0.05)
        assert point.start is None
        assert point.end is None
        assert point.duration is None
        # A point's audio is the single frame at its time.
        assert len(point.samples) == 1


def test_annotation_parent_resolves_through_the_parent_tier() -> None:
    with tempfile.TemporaryDirectory() as td:
        proj = _stress_project(Path(td))
        stress = proj.bundle("b1").tier("stress")

        for annotation in stress:
            assert annotation.parent is not None
            assert annotation.parent.label == "above"
            assert annotation.parent.tier.name == "word"

        # A tier with no parent tier reports no parent rather than guessing.
        word = proj.bundle("b1").tier("word").annotations()[0]
        assert word.parent is None


def test_annotation_samples_cover_the_annotated_window() -> None:
    with tempfile.TemporaryDirectory() as td:
        proj = _stress_project(Path(td))
        stress = proj.bundle("b1").tier("stress").annotations()

        # 0.09 s at 16 kHz mono = 1440 samples.
        assert len(stress[0].samples) == 1_440
        assert len(stress[1].samples) == pytest.approx(1_760, abs=1)
        # The whole file is still reachable.
        assert len(proj.bundle("b1").samples()) == 8_000


def test_bundle_samples_clamp_out_of_range_bounds() -> None:
    with tempfile.TemporaryDirectory() as td:
        proj = _stress_project(Path(td))
        bundle = proj.bundle("b1")

        assert len(bundle.samples(-5.0, 0.1)) == 1_600
        assert len(bundle.samples(0.4, 99.0)) == 1_600
        assert len(bundle.samples(0.3, 0.1)) == 0  # end before start → empty


def test_dense_tier_iteration_points_at_the_sidecar_instead() -> None:
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        proj = _stress_project(tdp)
        bundle_id = proj.bundle("b1").id
        proj.add_tier(bundle_id, "f0", "continuous_numeric")

        f0 = proj.bundle("b1").tier("f0")
        with pytest.raises(TypeError, match="dense"):
            list(f0)


# --------------------------------------------------------------------------
# Walking across: the corpus-wide query
# --------------------------------------------------------------------------


def test_iter_annotations_spans_bundles_and_joins_context() -> None:
    with tempfile.TemporaryDirectory() as td:
        proj = _stress_project(Path(td))
        segments = list(proj.iter_annotations(tier="stress"))

        assert len(segments) == 4  # 2 annotations × 2 bundles
        assert [s.bundle_name for s in segments] == ["b1", "b1", "b2", "b2"]
        assert [s.label for s in segments] == ["S0", "S1", "S0", "S1"]
        # The joined context arrives without a second query.
        assert all(s.parent_label == "above" for s in segments)
        assert segments[0].speaker_name == "Alice"
        assert segments[-1].speaker_name is None
        assert segments[0].audio_path.is_file()
        assert segments[0].duration == pytest.approx(0.09)
        assert len(segments[0].samples) == 1_440
        assert segments[0].speaker is not None
        assert segments[0].bundle.name == "b1"


def test_iter_annotations_filters_compose() -> None:
    with tempfile.TemporaryDirectory() as td:
        proj = _stress_project(Path(td))

        # A bare string label is accepted as well as a sequence.
        assert len(list(proj.iter_annotations(tier="stress", label="S1"))) == 2
        assert len(list(proj.iter_annotations(tier="stress", label=["S0", "S1"]))) == 4
        assert len(list(proj.iter_annotations(tier="stress", label=[]))) == 0

        by_speaker = list(proj.iter_annotations(tier="stress", speaker="Alice"))
        assert {s.bundle_name for s in by_speaker} == {"b1"}

        both = list(proj.iter_annotations(tier="stress", label="S1", speaker="Alice"))
        assert len(both) == 1

        one_bundle = list(proj.iter_annotations(bundle=proj.bundle("b2").id))
        assert {s.bundle_name for s in one_bundle} == {"b2"}

        assert list(proj.iter_annotations(tier="nope")) == []


def test_iter_annotations_covers_point_tiers_too() -> None:
    with tempfile.TemporaryDirectory() as td:
        proj = _stress_project(Path(td))
        points = list(proj.iter_annotations(tier="pulses"))

        assert len(points) == 2
        assert points[0].tier_type == "point"
        assert points[0].time == pytest.approx(0.05)
        assert points[0].start is None
        assert points[0].duration is None
        assert len(points[0].samples) == 1


def test_iter_annotations_decodes_each_bundle_once() -> None:
    """The design claim: a corpus walk holds one decoded file at a time, so
    the decode count is the bundle count — not the segment count.
    """
    with tempfile.TemporaryDirectory() as td:
        proj = _stress_project(Path(td))

        original = sadda.Project.load_audio
        calls: list[int] = []

        def counting_load_audio(self, bundle_id):  # type: ignore[no-untyped-def]
            calls.append(bundle_id)
            return original(self, bundle_id)

        sadda.Project.load_audio = counting_load_audio
        try:
            # 4 segments across 2 bundles, every one of them touching audio.
            lengths = [len(s.samples) for s in proj.iter_annotations(tier="stress")]
        finally:
            sadda.Project.load_audio = original

        assert len(lengths) == 4
        assert calls == [1, 2], f"expected one decode per bundle, got {calls}"


def test_iter_annotations_lists_bundles_and_speakers_once_per_walk() -> None:
    """The joined row is one query; resolving `.bundle` / `.speaker` off it
    must not turn that back into a per-segment listing.
    """
    with tempfile.TemporaryDirectory() as td:
        proj = _stress_project(Path(td))

        original_bundles = sadda.Project.bundles
        original_speakers = sadda.Project.speakers
        counts = {"bundles": 0, "speakers": 0}

        def counting_bundles(self):  # type: ignore[no-untyped-def]
            counts["bundles"] += 1
            return original_bundles(self)

        def counting_speakers(self):  # type: ignore[no-untyped-def]
            counts["speakers"] += 1
            return original_speakers(self)

        sadda.Project.bundles = counting_bundles
        sadda.Project.speakers = counting_speakers
        try:
            resolved = [
                (s.bundle.name, s.speaker.name if s.speaker else None)
                for s in proj.iter_annotations(tier="stress")
            ]
        finally:
            sadda.Project.bundles = original_bundles
            sadda.Project.speakers = original_speakers

        assert len(resolved) == 4
        assert counts["bundles"] == 1, counts
        assert counts["speakers"] == 1, counts


# --------------------------------------------------------------------------
# The frame
# --------------------------------------------------------------------------


def test_annotations_frame_carries_absolute_audio_paths() -> None:
    with tempfile.TemporaryDirectory() as td:
        proj = _stress_project(Path(td))
        frame = proj.annotations(tier="stress")

        assert frame.height == 4
        assert {
            "bundle_name",
            "audio_path",
            "start_seconds",
            "label",
            "parent_label",
            "speaker_name",
        } <= set(frame.columns)
        assert frame["label"].to_list() == ["S0", "S1", "S0", "S1"]
        assert frame["parent_label"].to_list() == ["above"] * 4
        for path in frame["audio_path"].to_list():
            assert Path(path).is_file()

        # An empty match is an empty frame with the same schema, not an error.
        empty = proj.annotations(tier="nope")
        assert empty.height == 0
        assert set(empty.columns) == set(frame.columns)


# --------------------------------------------------------------------------
# `extra` payloads
# --------------------------------------------------------------------------


def test_meta_parses_json_objects_and_never_drops_the_payload() -> None:
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        proj = sadda.new_project(tdp / "p", "p")
        src = tdp / "a.wav"
        _write_wav(src)

        obj = proj.add_bundle("obj", src, extra=json.dumps({"session": "am"}))
        assert proj.bundle("obj").meta == {"session": "am"}

        plain = tdp / "b.wav"
        _write_wav(plain)
        bare = proj.add_bundle("bare", plain)
        assert proj.bundle("bare").meta == {}

        # Non-object JSON is surfaced rather than silently dropped.
        scalar = tdp / "c.wav"
        _write_wav(scalar)
        proj.add_bundle("scalar", scalar, extra='"just a string"')
        assert proj.bundle("scalar").meta == {"_raw": '"just a string"'}

        assert obj != bare  # ids are distinct; keeps the linter honest
