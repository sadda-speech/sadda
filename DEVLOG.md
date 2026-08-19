# DEVLOG

A running log of research, decisions, and development for the SpeechAnalysisTool project — a planned next-generation phonetics / speech-science tool.

Newest entries at the top. Each entry is dated `YYYY-MM-DD` and tagged with a short topic. This file holds the **current month**; earlier months are rotated into [`devlog/`](devlog/) (index at the bottom).

---

## 2026-08-18 — Design: corpus navigation (a walkable Python surface) + one corpus-wide annotation query

Prompted by a plain question: *I've annotated a corpus for stress categories and
want to train a model in Python — how does Python find the audio files and their
labels?* Everything needed is reachable today; none of it is **walkable**.

**The gap.** `Bundle` / `Tier` / `Interval` are frozen data views with no handle
back to the `Project`, and there is no `__iter__` anywhere on the Python surface.
`Project.query(tier_id)` returns a polars frame for exactly **one tier of one
bundle**. `export_csv` is per-bundle and carries neither the audio path nor the
speaker. So the answer to the question above starts with a hand-rolled triple
loop over `bundles() × tiers() × intervals()`, plus `Path(proj.root) /
b.audio_relative_path` — project-layout knowledge leaking into every consumer.

**Prior art.** The standard problem is **manifest generation**: the
corpus→training-set interface. Speech ML has settled conventions —

- **Lhotse** (`RecordingSet` + `SupervisionSet` → `CutSet`): a cut is *(recording
  reference, start, duration, channel, supervisions)*. Reference-not-copy. The
  dominant modern shape (k2 / icefall).
- **Kaldi data dirs**: `wav.scp` + `segments` + `utt2spk` + `text`. The same idea
  with 2011 ergonomics.
- **HF `datasets` / WebDataset**: materialise audio into shards. Buys throughput
  at the cost of duplicating the corpus and freezing the annotation state.

All three agree on the row: **one labelled segment carrying a resolvable audio
reference plus a time window** — never pre-cut audio, never in-memory samples.
We follow that. (The same pile was surveyed for the deferred windowed-reader design,
2026-06-02.)

**Decision — two layers, split by where the cost actually is.**

1. **Engine: one corpus-wide join.** `Project::annotation_rows(&AnnotationQuery)`
   — filter by tier name, label set, bundle, speaker; return rows already joined
   to bundle (name, audio path, sample rate), speaker (id, name), session, and
   the parent annotation's label. This is in Rust because the Python-loop version
   is an N+1 query against SQLite: one `SELECT` per tier per bundle, times the
   corpus.
2. **Python: navigation wrappers.** Objects that know where they came from, so
   traversal reads like traversal. No new capability — pure binding ergonomics —
   so this layer is Python-only and stays in `python/sadda/`, following the
   `Project.query` monkey-patch precedent.

**The shape.**

```python
proj = sadda.open_project("study/")

for b in proj.iter_bundles():                 # optional speaker= / session= filter
    b.audio_path                              # absolute Path — no root-joining by hand
    b.audio()                                 # Audio, decoded once, cached on the bundle
    b.samples(0.4, 0.9)                       # numpy f32 slice
    b.speaker, b.session                      # objects, not ids (None if unset)
    b.meta                                    # `extra` parsed to dict, {} if unset
    for tier in b.iter_tiers():
        for ann in tier:                      # intervals or points, per tier.type
            ann.start, ann.end, ann.label, ann.parent, ann.meta, ann.samples

# and the corpus-wide form — the one a training loop wants
for seg in proj.iter_annotations(tier="stress", label=["S0", "S1", "S2"]):
    seg.label, seg.samples, seg.sample_rate
    seg.bundle.name, seg.speaker.sex, seg.parent_label
```

`proj.annotations(...)` returns the same query as a polars DataFrame for when the
whole table is wanted at once rather than a loop.

**Audio decode discipline** — the reason this belongs in sadda rather than in
each user's notebook. `iter_annotations` walks **bundle-major** and holds exactly
one decoded file at a time, so a 500-file corpus decodes 500 times, not once per
segment. The naive version of this loop is the mistake people actually make.

**Deliberate non-goals.**

- **No torch / HF-`datasets` / Lhotse adapters.** A `CutSet` or a
  `torch.utils.data.Dataset` is ~10 lines on top of the frame. sadda has twice
  paid real cost to stay torch-free (faster-whisper over whisper 2026-07-07;
  kokoro-onnx over kokoro 2026-07-05) and a `sadda[torch]` extra would undo that
  for something the user writes in a minute.
- **Reference + dense tiers stay out of the corpus query**, matching what the
  tidy-CSV / TextGrid / EAF exporters already skip. Dense samples live in Parquet
  sidecars and arrive through `Project.query(tier_id)`.

**Compatibility.** `bundles()` / `tiers()` / `intervals()` keep their current
return types — the corpus surface is STABLE. The rich objects arrive under **new
names** (`iter_bundles`, `iter_tiers`, `iter_annotations`, `iter_speakers`). An
attribute-forwarding wrapper returned from the existing methods would have been
source-compatible, but it breaks `isinstance(b, sadda.Bundle)`; new names cost
one extra name and break nothing.

**Limits, stated up front.** `bundle.audio()` decodes the *whole* file, and
`samples(start, end)` slices that decode rather than reading a window off disk.
Fine for utterance-length bundles, wrong for hour-long ones — the real fix is the
deferred windowed-reader design (2026-06-02), and the docstrings say so
rather than implying the slice is cheap. On the three-surface rule: navigation is
a language-binding layer, so no GUI surface is owed; the *filter* is a genuine
capability and lands in the engine, where a future GUI corpus-search can reach it.

---

## Archives

Older months are rotated into [`devlog/`](devlog/) to keep this file lean
(one file per month). Newest first:

- **[2026-07](devlog/2026-07.md)** — compositional-DSP perf spike → headless doc-image pipeline → TTS T1 → the A-series (ASR + forced alignment A1–A5) → the G-series (publication figure export G0–G4)
- **[2026-06](devlog/2026-06.md)** — annotation suite S4c–S7 shipped → perf arc P1–P3 + aggregate concordance → scan ergonomics + keyboard navigation → CSV/JSON round-trip → DSP method diversity + preset registries
- **[2026-05](devlog/2026-05.md)** — project genesis → 0.2.0 / 0.3.0 releases → annotation suite S1–S7 → perf arc + large-file ingest guard
