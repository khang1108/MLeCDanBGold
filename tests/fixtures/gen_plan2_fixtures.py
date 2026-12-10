"""HISTORICAL: the Python reference was deleted after commit e455626; check out
that commit to re-run this script.

Generate Plan 2 golden fixtures from the Python reference implementation.

Run from the repository root while ``src/hcmai/retrieval`` and
``src/hcmai/temporal`` still exist:

    python3 tests/fixtures/gen_plan2_fixtures.py

Writes ``tests/fixtures/plan2/{calibrate,fuse,asr_projection,dp}.json``. The
Rust unit tests in ``src/score/`` and ``src/decode/`` replay these files, so the
Rust port is checked against the exact numbers of the Python system. After the
Python modules are deleted this script no longer runs; the JSON files are the
permanent record.

Inputs are rounded to ``DECIMALS`` places so they are exactly representable
once parsed back as float32.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
# Package __init__ files import faiss; none of the functions used here need it.
sys.modules.setdefault("faiss", types.ModuleType("faiss"))

from hcmai.common.config import AdaptiveTemporalFusionConfig, RobustCalibrationConfig  # noqa: E402
from hcmai.retrieval.evidence.asr_projected import SegmentProjectedASRIndex  # noqa: E402
from hcmai.retrieval.evidence.calibration import calibrate_component  # noqa: E402
from hcmai.retrieval.evidence.components import (  # noqa: E402
    TemporalScoreBundle,
    TemporalScoreComponent,
)
from hcmai.retrieval.evidence.fusion import (  # noqa: E402
    EventEvidenceProfile,
    TemporalFusionScorer,
)
from hcmai.retrieval.retriever.segment.projector import SegmentFrameProjector  # noqa: E402
from hcmai.retrieval.retriever.video_scores import VideoEventScores  # noqa: E402
from hcmai.temporal.dp import align_video, align_video_conditioned, rank_paths  # noqa: E402

OUT = ROOT / "tests" / "fixtures" / "plan2"
SEED = 20261209
DECIMALS = 4
ASR_MAX_GAP_MS = 5000
VECTOR_DIM = 4

# The Rust component set: OCR/title components no longer exist and the
# FrameContext BM25 component is named bm25_context (was bm25_caption).
RUST_WEIGHTS = {
    "visual_dense": 0.35,
    "context_dense": 0.35,
    "visual_image": 0.35,
    "asr_dense": 0.08,
    "bm25_context": 0.10,
    "bm25_asr": 0.06,
}


def rounded(rng: np.random.Generator, shape, low: float = -0.2, high: float = 0.9) -> np.ndarray:
    return np.round(rng.uniform(low, high, size=shape), DECIMALS).astype(np.float32)


def sparse_hits(rng: np.random.Generator, shape, hit_fraction: float = 0.15) -> np.ndarray:
    values = np.round(rng.uniform(0.5, 8.0, size=shape), DECIMALS)
    mask = rng.random(shape) < hit_fraction
    return np.where(mask, values, 0.0).astype(np.float32)


def as_list(array) -> list:
    return np.asarray(array).tolist()


def write(name: str, payload: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- calibrate


def calibrate_cases(rng: np.random.Generator) -> list[dict]:
    config = RobustCalibrationConfig()
    cases: list[dict] = []

    def add(name: str, raw: np.ndarray, support: str, mode: str, coverage=None) -> None:
        if support == "coverage":
            mask = np.broadcast_to(np.asarray(coverage, dtype=bool), raw.shape)
        elif support == "positive":
            mask = raw > 0.0
        else:
            mask = None
        result = calibrate_component(raw, config, support=mask, reliability_mode=mode)
        cases.append(
            {
                "name": name,
                "raw": as_list(raw),
                "support": support,
                "coverage": None if coverage is None else as_list(coverage),
                "mode": mode,
                "scores": as_list(result.scores),
                "reliability": as_list(result.reliability),
            }
        )

    add("contrast_random", rounded(rng, (3, 40)), "all", "contrast")

    constant = rounded(rng, (3, 30))
    constant[0] = 0.3
    constant[2, 7] = 5.0
    add("contrast_constant_row_and_outlier", constant, "all", "contrast")

    coverage = rng.random(30) < 0.5
    add("contrast_coverage", rounded(rng, (2, 30)), "coverage", "contrast", coverage)

    single = np.zeros(12, dtype=bool)
    single[4] = True
    one = rounded(rng, (2, 12))
    one[0, 4] = 0.6
    one[1, 4] = -0.1
    add("coverage_single_frame", one, "coverage", "contrast", single)

    hits = sparse_hits(rng, (3, 40))
    hits[2] = 0.0
    add("binary_sparse_hits", hits, "positive", "binary")

    equal = np.zeros((1, 20), dtype=np.float32)
    equal[0, [3, 9, 15]] = 2.5
    add("binary_equal_hits", equal, "positive", "binary")

    add("contrast_large_topk", rounded(rng, (2, 500)), "all", "contrast")
    return cases


# --------------------------------------------------------------------------- fuse


def fuse_case(name: str, profiles: list[EventEvidenceProfile], components: dict) -> dict:
    config = AdaptiveTemporalFusionConfig(base_component_weights=RUST_WEIGHTS)
    scorer = TemporalFusionScorer(config)
    bundle = TemporalScoreBundle(components)
    fused = scorer.fuse_profiles(profiles=profiles, bundle=bundle)
    return {
        "name": name,
        "profiles": [
            {"text": p.original_text, "has_images": p.has_images} for p in profiles
        ],
        "components": [
            {
                "name": component.name,
                "raw": as_list(component.raw_scores),
                "coverage": None if component.coverage is None else as_list(component.coverage),
            }
            for component in components.values()
        ],
        "multipliers": [
            {key: float(value) for key, value in scorer.router.multipliers_for_profile(p).items()}
            for p in profiles
        ],
        "fused": as_list(fused),
    }


def profile(text: str | None, has_images: bool) -> EventEvidenceProfile:
    return EventEvidenceProfile(
        original_text=text,
        retrieval_text=None,
        has_text=text is not None,
        has_images=has_images,
    )


def fuse_cases(rng: np.random.Generator) -> list[dict]:
    frames = 24
    events = 3
    asr_coverage = rng.random(frames) < 0.5
    image_rows = np.zeros((events, frames), dtype=np.float32)
    image_rows[1] = rounded(rng, frames)
    image_rows[2] = rounded(rng, frames)

    def full_components() -> dict:
        # Insertion order mirrors the Rust component order.
        return {
            "visual_dense": TemporalScoreComponent("visual_dense", rounded(rng, (events, frames))),
            "context_dense": TemporalScoreComponent("context_dense", rounded(rng, (events, frames))),
            "asr_dense": TemporalScoreComponent(
                "asr_dense", rounded(rng, (events, frames)), coverage=asr_coverage
            ),
            "bm25_context": TemporalScoreComponent("bm25_context", sparse_hits(rng, (events, frames))),
            "bm25_asr": TemporalScoreComponent("bm25_asr", sparse_hits(rng, (events, frames))),
            "visual_image": TemporalScoreComponent("visual_image", image_rows.copy()),
        }

    english = [
        profile("A man wearing a red shirt holds a plate.", False),
        profile("The reporter says the bridge is closed", True),
        profile(None, True),
    ]
    vietnamese = [
        profile("Người đàn ông nói về thời tiết", False),
        profile("Cô gái trả lời phỏng vấn", True),
        profile("một con mèo trên mái nhà", True),
    ]

    plateau = np.ones((1, 40), dtype=np.float32)
    plateau[0, [5, 30]] = 0.0
    fallback = {
        "visual_dense": TemporalScoreComponent("visual_dense", plateau.copy()),
        "context_dense": TemporalScoreComponent("context_dense", plateau.copy()),
    }

    return [
        fuse_case("english_cues_and_image_only_event", english, full_components()),
        fuse_case("vietnamese_cues", vietnamese, full_components()),
        fuse_case("zero_reliability_falls_back_to_visual", [profile("a dog", False)], fallback),
    ]


# --------------------------------------------------------------------------- asr projection


def asr_projection_case(rng: np.random.Generator) -> dict:
    frame_videos = ["vA"] * 10 + ["vB"] * 4
    frame_times = list(range(0, 10_000, 1_000)) + [0, 2_000, 4_000, 6_000]
    segments = [
        ("vA", 1_500, 3_500),  # covers 2000, 3000
        ("vA", 3_000, 3_200),  # covers 3000 (start is inclusive)
        ("vA", 9_500, 9_800),  # no frame inside; nearest to midpoint 9650 is 9000
        ("vB", 7_000, 20_000),  # nearest to midpoint is 7500 ms away: beyond the gap
        ("vB", 2_500, 3_500),  # tie at 1000 ms between 2000 and 4000: earlier wins
        ("vC", 0, 1_000),  # unknown video
    ]
    frame_count = len(frame_videos)
    queries = rounded(rng, (2, VECTOR_DIM))
    segment_vectors = rounded(rng, (len(segments), VECTOR_DIM))

    mapping = pd.DataFrame(
        {
            "video_id": [s[0] for s in segments],
            "start_ms": [s[1] for s in segments],
            "end_ms": [s[2] for s in segments],
        }
    )
    segment_index = types.SimpleNamespace(
        mapping=mapping,
        vectors=segment_vectors,
        metadata=types.SimpleNamespace(embedding_dim=VECTOR_DIM),
    )
    canonical = types.SimpleNamespace(
        frame_ids=np.asarray([f"{v}/{t}" for v, t in zip(frame_videos, frame_times)]),
        video_ids=np.asarray(frame_videos),
        frame_idx=np.arange(frame_count),
        timestamps=np.asarray(frame_times),
    )
    frames = [
        types.SimpleNamespace(frame_id=f"{v}/{t}", video_id=v, frame_idx=i, timestamp_ms=t)
        for i, (v, t) in enumerate(zip(frame_videos, frame_times))
    ]
    projector = SegmentFrameProjector(frames, max_projection_gap_ms=ASR_MAX_GAP_MS)
    index = SegmentProjectedASRIndex(
        segment_index=segment_index, canonical_index=canonical, projector=projector
    )
    scores, coverage = index.score_subset_masked(queries, np.arange(frame_count))

    offsets = index.interval_coverage_offsets
    covered = [
        as_list(index.interval_coverage_positions[offsets[i] : offsets[i + 1]])
        for i in range(len(segments))
    ]
    return {
        "max_gap_ms": ASR_MAX_GAP_MS,
        "frame_videos": frame_videos,
        "frame_times": frame_times,
        "segments": [{"video_id": v, "start_ms": s, "end_ms": e} for v, s, e in segments],
        "queries": as_list(queries),
        "segment_vectors": as_list(segment_vectors),
        "segment_scores": as_list(queries @ segment_vectors.T),
        "covered": covered,
        "coverage": as_list(coverage),
        "scores": as_list(scores),
    }


# --------------------------------------------------------------------------- dp


def video(video_id: str, scores: np.ndarray, times: list[int]) -> VideoEventScores:
    return VideoEventScores(
        video_id=video_id,
        frame_ids=np.asarray([f"{video_id}/{t}" for t in times]),
        frame_idx=np.arange(len(times)),
        timestamps_ms=np.asarray(times, dtype=np.int64),
        scores=scores,
    )


def path_json(path) -> dict:
    return {"positions": [int(p) for p in path.frame_idx], "score": float(path.score)}


def dp_cases(rng: np.random.Generator) -> dict:
    v1 = video("v1", rounded(rng, (3, 8), 0.0, 1.0), list(range(0, 8_000, 1_000)))
    v2_scores = rounded(rng, (3, 6), -0.3, 1.0)
    v2 = video("v2", v2_scores, [0, 500, 4_000, 4_500, 9_000, 20_000])
    v3 = video("v3", rounded(rng, (3, 2), 0.0, 1.0), [0, 1_000])
    v4 = video("v4", rounded(rng, (3, 10), 0.0, 1.0), list(range(0, 20_000, 2_000)))
    allowed = rng.random((3, 8)) < 0.7
    videos = {"v1": v1, "v2": v2, "v3": v3, "v4": v4}

    align = []

    def add_align(name, vid, *, paths, lambda_gap=1e-5, event_power=1.0, min_sep=0, mask=None):
        result = align_video(
            videos[vid],
            lambda_gap=lambda_gap,
            paths=paths,
            event_power=event_power,
            min_separation_ms=min_sep,
            allowed=mask,
        )
        align.append(
            {
                "name": name,
                "video": vid,
                "paths": paths,
                "lambda_gap": lambda_gap,
                "event_power": event_power,
                "min_separation_ms": min_sep,
                "allowed": None if mask is None else as_list(mask),
                "expected": [path_json(p) for p in result],
            }
        )

    add_align("three_paths", "v1", paths=3)
    add_align("three_paths_separated", "v1", paths=3, min_sep=2_500)
    add_align("strong_gap_penalty", "v2", paths=2, lambda_gap=1e-4)
    add_align("event_power_clips_negatives", "v2", paths=2, event_power=0.5)
    add_align("allowed_mask", "v1", paths=2, mask=allowed)
    add_align("fewer_frames_than_events", "v3", paths=1)

    conditioned = []

    def add_conditioned(name, vid, focus, *, max_paths=4, min_sep=0, mask=None):
        result = align_video_conditioned(
            videos[vid],
            focus,
            allowed=mask,
            lambda_gap=1e-5,
            event_power=1.0,
            max_paths=max_paths,
            min_separation_ms=min_sep,
        )
        conditioned.append(
            {
                "name": name,
                "video": vid,
                "focus_event": focus,
                "max_paths": max_paths,
                "min_separation_ms": min_sep,
                "allowed": None if mask is None else as_list(mask),
                "expected": [
                    {
                        **path_json(c.path),
                        "focus_position": int(c.focus_frame_position),
                        "focus_timestamp_ms": int(c.focus_timestamp_ms),
                    }
                    for c in result
                ],
            }
        )

    for focus in range(3):
        add_conditioned(f"focus_{focus}", "v1", focus)
    add_conditioned("focus_1_separated", "v4", 1, min_sep=3_000)
    add_conditioned("focus_2_allowed", "v1", 2, mask=allowed)

    ranking = []
    for per_video, min_sep in ((1, 0), (2, 1_500)):
        rows = rank_paths(
            [v1, v2, v3, v4],
            lambda_gap=1e-5,
            max_rows=5,
            event_power=1.0,
            paths_per_video=per_video,
            path_min_separation_ms=min_sep,
        )
        ranking.append(
            {
                "name": f"paths_per_video_{per_video}",
                "max_rows": 5,
                "paths_per_video": per_video,
                "path_min_separation_ms": min_sep,
                "expected": [{"video": row.video_id, **path_json(row)} for row in rows],
            }
        )

    return {
        "videos": {
            vid: {"scores": as_list(v.scores), "timestamps_ms": as_list(v.timestamps_ms)}
            for vid, v in videos.items()
        },
        "align": align,
        "conditioned": conditioned,
        "rank": ranking,
    }


def main() -> None:
    rng = np.random.default_rng(SEED)
    write("calibrate.json", {"cases": calibrate_cases(rng)})
    write("fuse.json", {"cases": fuse_cases(rng)})
    write("asr_projection.json", asr_projection_case(rng))
    write("dp.json", dp_cases(rng))
    print(f"wrote fixtures to {OUT}")


if __name__ == "__main__":
    main()
