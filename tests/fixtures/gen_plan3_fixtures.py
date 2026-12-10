"""HISTORICAL: the Python reference was deleted after commit e455626; check out
that commit to re-run this script.

Generate golden fixtures for Plan 3 (EventTrail + Query Hypothesis grounding).

Runs the Python reference that the Rust port replaces and writes JSON under
tests/fixtures/plan3/. Re-run only while the Python reference still exists:

    python3 tests/fixtures/gen_plan3_fixtures.py

The EventTrail decoder is the real ``TemporalConstraintDecoder``; only its
``TemporalSearchService`` dependency is replaced by a thin adapter that calls
the same ``align_video`` / ``align_video_conditioned`` the service calls, minus
the corpus lookup (identity is materialized from the fixture's frame ids).
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
# Package __init__ files import faiss; none of the functions used here need it.
sys.modules.setdefault("faiss", types.ModuleType("faiss"))

from hcmai.event_trail.config import EventTrailSettings  # noqa: E402
from hcmai.event_trail.decoding.decoder import (  # noqa: E402
    ConstraintSnapshot,
    TemporalConstraintDecoder,
    derive_mode_intervals,
)
from hcmai.kis.hypothesis.grounding import align_source_fragments  # noqa: E402
from hcmai.retrieval.retriever.video_scores import VideoEventScores  # noqa: E402
from hcmai.temporal.constraints import Conditions, build_mask, merge_intervals  # noqa: E402
from hcmai.temporal.dp import AlignedPath, align_video, align_video_conditioned  # noqa: E402

OUT = ROOT / "tests" / "fixtures" / "plan3"
SEED = 20261210
DECIMALS = 4
LAMBDA_GAP = 1e-5
EVENT_POWER = 1.0


def as_list(array) -> list:
    return np.asarray(array).tolist()


def write(name: str, payload: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n")


def video(video_id: str, scores: np.ndarray, times: list[int]) -> VideoEventScores:
    return VideoEventScores(
        video_id=video_id,
        frame_ids=np.asarray([f"{video_id}/{t}" for t in times]),
        frame_idx=np.arange(len(times)),
        timestamps_ms=np.asarray(times, dtype=np.int64),
        scores=scores,
    )


def materialize(row, v: VideoEventScores) -> AlignedPath:
    idx = tuple(int(i) for i in row.frame_idx)
    return AlignedPath(
        video_id=v.video_id,
        score=float(row.score),
        frame_ids=tuple(str(v.frame_ids[i]) for i in idx),
        frame_idxs=idx,
        timestamps_ms=tuple(int(v.timestamps_ms[i]) for i in idx),
    )


class FixtureTemporal:
    """Same DP calls as TemporalSearchService, identity from the fixture."""

    def decode_video(self, v, *, allowed, decoder_config=None):
        rows = align_video(
            v,
            lambda_gap=LAMBDA_GAP,
            paths=1,
            event_power=EVENT_POWER,
            min_separation_ms=0,
            allowed=allowed,
        )
        return tuple(materialize(row, v) for row in rows)

    def decode_event_alternatives(
        self, v, *, allowed, focus_event_index, max_paths, min_separation_ms, decoder_config=None
    ):
        rows = align_video_conditioned(
            v,
            focus_event_index,
            allowed=allowed,
            lambda_gap=LAMBDA_GAP,
            event_power=EVENT_POWER,
            max_paths=max_paths,
            min_separation_ms=min_separation_ms,
        )
        return tuple(
            SimpleNamespace(
                path=materialize(item.path, v),
                focus_frame_position=int(item.focus_frame_position),
                focus_timestamp_ms=int(item.focus_timestamp_ms),
                score=float(item.score),
            )
            for item in rows
        )


def path_json(path) -> dict | None:
    if path is None:
        return None
    return {
        "score": float(path.score),
        "frame_ids": list(path.frame_ids),
        "timestamps_ms": [int(t) for t in path.timestamps_ms],
    }


def mask_cases() -> list[dict]:
    times = [0, 1_000, 2_000, 3_000, 4_000, 5_000, 6_000]
    raw = [
        ("unconstrained", (0, 6_000), [None, None], [[], []]),
        ("confirmed_point", (0, 6_000), [(2_000, 2_000), None], [[], []]),
        ("rejection_splits_domain", (0, 6_000), [None, None], [[(1_500, 3_500)], []]),
        ("adjacent_rejections_merge", (0, 6_000), [None, None], [[(1_000, 1_999), (2_000, 2_500)], []]),
        ("rejection_covers_window", (0, 6_000), [None, None], [[(0, 6_000)], []]),
        ("confirmed_outside_window", (1_000, 3_000), [(5_000, 5_000), None], [[], []]),
        ("unsampled_interval", (0, 6_000), [(1_200, 1_800), None], [[], []]),
        ("contradiction_outranks_unsampled", (0, 6_000), [(1_200, 1_800), None], [[], [(0, 6_000)]]),
    ]
    cases = []
    for name, window, confirmed, rejected in raw:
        conditions = Conditions(
            window=window,
            confirmed=tuple(confirmed),
            rejected=tuple(tuple(r) for r in rejected),
        )
        mask, status = build_mask(np.asarray(times, dtype=np.int64), conditions)
        cases.append(
            {
                "name": name,
                "timestamps_ms": times,
                "window": list(window),
                "confirmed": [None if c is None else list(c) for c in confirmed],
                "rejected": [[list(i) for i in r] for r in rejected],
                "mask": as_list(mask),
                "status": status,
            }
        )
    return cases


def merge_cases() -> list[dict]:
    inputs = [
        [],
        [(5, 9), (0, 3)],
        [(0, 3), (4, 6)],
        [(0, 10), (2, 3), (11, 12), (20, 25)],
    ]
    return [
        {"input": [list(i) for i in case], "expected": [list(i) for i in merge_intervals(tuple(case))]}
        for case in inputs
    ]


def rejection_cases(decoder: TemporalConstraintDecoder) -> list[dict]:
    videos = {
        "regular": [0, 1_000, 2_000, 3_000],
        "uneven": [100, 1_101, 1_102, 9_000],
        "duplicates": [0, 2_000, 2_000, 5_000],
        "single": [7_000, 7_000],
    }
    cases = []
    for name, times in videos.items():
        v = video(name, np.zeros((1, len(times)), dtype=np.float32), times)
        for frame_id in dict.fromkeys(v.frame_ids.tolist()):
            cases.append(
                {
                    "name": name,
                    "timestamps_ms": times,
                    "frame_id": frame_id,
                    "expected": list(decoder.rejection_cell(v, frame_id)),
                }
            )
    return cases


def mode_interval_cases() -> list[dict]:
    inputs = [
        ([10_000], 8_000, None),
        ([10_000, 13_000], 8_000, None),
        ([30_000, 10_000, 20_000], 8_000, None),
        ([1_000, 2_001], 8_000, (0, 50_000)),
        ([500, 40_000], 8_000, (0, 41_000)),
    ]
    return [
        {
            "peaks": peaks,
            "max_radius_ms": radius,
            "domain": None if domain is None else list(domain),
            "expected": [list(i) for i in derive_mode_intervals(peaks, radius, domain)],
        }
        for peaks, radius, domain in inputs
    ]


def trail_cases(rng: np.random.Generator, decoder: TemporalConstraintDecoder) -> dict:
    times = list(range(0, 24_000, 2_000))
    scores = np.round(rng.uniform(0.0, 1.0, size=(3, len(times))), DECIMALS).astype(np.float32)
    v = video("v", scores, times)
    settings = EventTrailSettings()

    def snapshot(anchors, rejected):
        return ConstraintSnapshot(
            anchors=tuple(anchors),
            rejected_cells=tuple(tuple(tuple(i) for i in r) for r in rejected),
            window=None,
        )

    raw = [
        ("unconstrained", [None, None, None], [[], [], []]),
        ("keep_middle", [None, "v/10000", None], [[], [], []]),
        ("reject_first_event", [None, None, None], [[(0, 9_000)], [], []]),
        ("anchors_out_of_order", ["v/20000", "v/4000", None], [[], [], []]),
        ("reject_everything", [None, None, None], [[], [(0, 22_000)], []]),
        ("anchor_and_rejection", ["v/2000", None, None], [[], [(3_000, 13_000)], []]),
    ]
    decodes = []
    alternatives = []
    for name, anchors, rejected in raw:
        constraints = snapshot(anchors, rejected)
        outcome = decoder.decode(v, constraints, decoder_config=None)
        decodes.append(
            {
                "name": name,
                "anchors": anchors,
                "rejected": [[list(i) for i in r] for r in rejected],
                "status": outcome.status,
                "path": path_json(outcome.path),
            }
        )
        for focus in range(3):
            modes = decoder.alternatives(
                v,
                constraints,
                decoder_config=None,
                event_idx=focus,
                event_id=f"E{focus + 1}",
                settings=settings,
                current_path=outcome.path,
            )
            alternatives.append(
                {
                    "name": name,
                    "anchors": anchors,
                    "rejected": [[list(i) for i in r] for r in rejected],
                    "focus_event": focus,
                    "current_timestamps_ms": None
                    if outcome.path is None
                    else [int(t) for t in outcome.path.timestamps_ms],
                    "expected": [
                        {
                            "frame_id": m.representative_frame_id,
                            "timestamp_ms": int(m.representative_timestamp_ms),
                            "interval": list(m.interval),
                            "score": float(m.score),
                            "is_current": bool(m.is_current),
                            "path": path_json(m.path),
                        }
                        for m in modes
                    ],
                }
            )
    return {
        "settings": {
            "alternative_count": settings.alternative_count,
            "mode_min_separation_ms": settings.mode_min_separation_ms,
            "mode_max_radius_ms": settings.mode_max_radius_ms,
            "lambda_gap_per_ms": LAMBDA_GAP,
            "event_power": EVENT_POWER,
        },
        "video": {
            "video_id": v.video_id,
            "frame_ids": as_list(v.frame_ids),
            "timestamps_ms": times,
            "scores": as_list(scores),
        },
        "decode": decodes,
        "alternatives": alternatives,
    }


def grounding_cases() -> list[dict]:
    raw = [
        (
            "The camera starts on a framed certificate, then pans right to a craftsperson engraving a metal plate.",
            ["a framed certificate", "a craftsperson engraving a metal plate"],
        ),
        (
            "Người đàn ông bước vào phòng, sau đó lấy chiếc cốc, rồi ngồi xuống bàn.",
            ["Người đàn ông bước vào phòng", "sau đó lấy chiếc cốc", "rồi ngồi xuống bàn"],
        ),
        ("a dog runs then a dog sleeps", ["a dog", "a dog"]),
        ("a red   car", ["a  red   car"]),
        ("a cat then a dog", ["a dog", "a cat"]),
        ("a cat then a dog", ["a horse"]),
    ]
    cases = []
    for query, fragments in raw:
        try:
            spans = align_source_fragments(query, fragments)
            expected = [
                {"text": s.source_text, "start_char": s.start_char, "end_char": s.end_char}
                for s in spans
            ]
        except ValueError:
            expected = None
        cases.append({"query": query, "fragments": fragments, "expected": expected})
    return cases


def main() -> None:
    rng = np.random.default_rng(SEED)
    decoder = TemporalConstraintDecoder(FixtureTemporal())
    write("constraints.json", {"merge": merge_cases(), "mask": mask_cases()})
    write(
        "trail.json",
        {
            "rejection_cells": rejection_cases(decoder),
            "mode_intervals": mode_interval_cases(),
            **trail_cases(rng, decoder),
        },
    )
    write("grounding.json", {"cases": grounding_cases()})
    print(f"wrote fixtures to {OUT}")


if __name__ == "__main__":
    main()
