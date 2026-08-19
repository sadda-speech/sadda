# sadda.corpus

The corpus surface — projects, bundles, tiers, annotations. STABLE
tier: won't break across minor versions.

Project loaders live at the top of the `sadda` package:

::: sadda.new_project
    options:
      show_root_heading: true

::: sadda.open_project
    options:
      show_root_heading: true

## Project

::: sadda.Project
    options:
      show_root_heading: true
      members:
        - root
        - name
        - add_bundle
        - add_bundle_split
        - bundles
        - rename_bundle
        - delete_bundle
        - load_audio
        - add_speaker
        - speakers
        - get_speaker
        - add_session
        - sessions
        - get_session
        - add_instrument
        - instruments
        - get_instrument
        - bundle_calibration
        - add_tier
        - tiers
        - get_tier
        - rename_tier
        - delete_tier
        - add_interval
        - intervals
        - add_point
        - points
        - add_reference
        - references_for
        - query
        - annotation_rows
        - iter_bundles
        - bundle
        - iter_speakers
        - iter_annotations
        - annotations
        - write_continuous_numeric
        - write_continuous_vector
        - write_categorical_sampled
        - read_continuous_numeric
        - read_continuous_vector
        - read_categorical_sampled
        - dense_path
        - derived_signal
        - import_textgrid
        - export_textgrid
        - import_eaf
        - export_eaf
        - record_processing_run
        - processing_runs
        - citations
        - extract_embeddings
        - pin_refdist
        - refdist_pins
        - remove_refdist_pin
        - audit_user
        - set_audit_user

## Data types

::: sadda.Audio

::: sadda.AudioProbe

::: sadda.Bundle

::: sadda.Tier

::: sadda.Interval

::: sadda.Point

::: sadda.Reference

::: sadda.AnnotationRow

::: sadda.DerivedSignal

::: sadda.Speaker

::: sadda.Session

::: sadda.Instrument

::: sadda.Calibration

::: sadda.ProcessingRun

::: sadda.Citation

## Navigation

The walkable layer over the frozen rows above: objects that know which project
they came from, so a corpus can be traversed instead of id-joined by hand. See the
[2026-08-18 DEVLOG entry](https://github.com/sadda-speech/sadda/blob/main/DEVLOG.md)
for the design. PROVISIONAL tier.

Audio is decoded lazily and one file at a time: `iter_annotations` walks a
corpus bundle-major, holding a single decoded WAV however many segments it
yields — provided the segments are consumed rather than accumulated. A whole
file is decoded even for a short excerpt; the windowed reader that would fix
that is still deferred.

::: sadda.navigate
    options:
      show_root_heading: false
      members: []

::: sadda.BundleView

::: sadda.TierView

::: sadda.AnnotationView

::: sadda.Segment

::: sadda.SpeakerView
