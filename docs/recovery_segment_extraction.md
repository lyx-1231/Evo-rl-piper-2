# Recovery segment dataset extraction

`scripts/extract_recovery_segments.py` creates a new LeRobot v3 dataset from two
kinds of recovery data already present in a source rollout dataset:

- manual intervention: contiguous frames where
  `complementary_info.is_intervention=1`;
- successful recovery policy: contiguous frames where both
  `complementary_info.is_recoverypolicy=1` and
  `complementary_info.is_recovery_success=1`, grouped by
  `complementary_info.recovery_attempt_id`.

Every source segment becomes one independent output episode. The source dataset is
opened read-only. The command rejects an output path equal to or inside the source
root, and also rejects an existing non-empty output directory.

## Usage

Run the extraction with the `evo-rl` environment:

```bash
PYTHONPATH=src "$HOME/miniconda3/envs/evo-rl/bin/python" \
  scripts/extract_recovery_segments.py \
  --source-root datas/eval_kettle_auto_rollout1_merge \
  --output-root datas/kettle_recovery_segments \
  --output-repo-id local/kettle_recovery_segments \
  --original-task "Put the kettle in the center of the green plate." \
  --decode-batch-size 64 \
  --video-backend pyav \
  --vcodec h264
```

Use `--dry-run` to inspect segment boundaries and language assignments without
decoding videos or creating the output dataset.

`--source-root` and `--output-root` are required. Other useful options are:

```text
--fallback-language
--max-segments
--source-repo-id
--output-repo-id
```

## Segmentation

A segment ends when any of these changes:

```text
source episode changes
frame_index is no longer consecutive
the source-kind predicate becomes false
recovery_attempt_id changes for a recovery-policy segment
```

Frames shared by both source predicates are rejected as ambiguous. They are never
duplicated or assigned to both output episode classes.

## Recovery language

A source language is accepted when it normalizes to one of the fixed IDs in
`lerobot.utils.recovery_language.RECOVERY_LANGUAGES`.

If a segment has no non-empty language, an unsupported language, or multiple
conflicting normalized IDs, the whole segment uses:

```text
Put the kettle in the center of the green plate.
```

The fallback text is written to both `complementary_info.recovery_language_id` and
`complementary_info.recovery_language`. The frame task becomes:

```text
Original task: Put the kettle in the center of the green plate.
Recovery task: Put the kettle in the center of the green plate.
```

The default can be overridden with `--fallback-language`.

## Episode sequence reports

After successful extraction, the output directory contains:

- `recovery_segments_manifest.json`: machine-readable mapping from every output
  episode index to source kind, source episode, source frame interval, recovery
  attempt ID, recovery language, fallback status, and fallback reason.
- `RECOVERY_SEGMENTS.md`: a table listing the same mappings by output episode
  sequence number for manual inspection.

The dataset itself also records these source fields in episode metadata:

```text
source_kind
source_episode_index
source_start_frame
source_end_frame
source_recovery_attempt_id
recovery_language_id
language_source
language_fallback
fallback_reason
```

For non-recovery-source segments, `source_recovery_attempt_id` is stored as `-1`.
