# VLAC complete intervention video replay

`scripts/vlac_intervention_replay.py` streams head RGB videos through the same
`VLACInterventionDetector` used by `lerobot-human-inloop-record`. It does not
connect a robot or load either policy.

The detector still runs VLAC and, when enabled, Grounded SAM 2 in their isolated
Python environments. Run the replay script itself in the `evo-rl` environment.

## SAM2 modes

Select the offline SAM2 correctness predicate with:

```text
--sam2.mode=center_distance
--sam2.mode=containment
--sam2.mode=center_distance --sam2.mode=containment
```

- `center_distance`: preserves the existing single-object behavior used for
  kettle/plate checks. This mode uses the normal `--vlac.placement.*` settings.
- `containment`: runs the offline
  `scripts/sam2_containment_video_worker.py` before VLAC replay. It detects
  multiple fruit instances and the basket on the prompt frame, tracks all masks
  with SAM2 video propagation, and checks that every fruit mask is inside the
  basket mask. VLAC still controls when SAM2 correctness is requested.

Containment mode uses the whole basket mask as the target region. The initial
object detections are written to `initial_detections.json` for manual audit.
The combined online-decision behavior remains in `VLACInterventionDetector`;
only the offline placement verifier is replaced before replay.
- Repeated `--sam2.mode` values create a composite verifier. Both child
  verifiers must reach `success`; any explicit child `fail` makes the composite
  fail. A confirmed composite failure remains latched until both children
  recover to success, preventing transient child-state changes from repeatedly
  re-emitting interventions. Missing/tracking-lost masks remain uncertain.

In composite mode, center-distance uses the existing
`--vlac.placement.source_query`, `--vlac.placement.target_query`, and
`--vlac.placement.center_distance_threshold_px` configuration. Containment uses
the `--sam2.*` multi-object settings.

`events.jsonl` and terminal intervention messages use the configured object
names. For example, a center-distance failure reports `orange cup` and
`green plate`, while containment reports the configured object prompt and
target prompt. Continuous `placement_misaligned` state emits one intervention
until the placement recovers or the episode/segment is reset.

Before containment is evaluated, the basket mask is converted to a solid
interior region: external contours are extracted, small disconnected contours
are discarded, and the retained basket contours are filled. This is required
for wicker baskets whose original SAM2 mask is hollow or ring-shaped. Fruit
instances are tracked independently by their initial object IDs; class names
are recorded for diagnostics but do not affect the all-inside decision.

## Command

```bash
PYTHONPATH=src "$HOME/miniconda3/envs/evo-rl/bin/python" \
  scripts/vlac_intervention_replay.py \
  --video "$HOME/project/Evo-RL/datas/pick_ref/videos/chunk-000/observation.images.head" \
  --task "Pick up all of the fruits and put them in the basket." \
  --output_dir ./outputs/vlac_pick_replay \
  --realtime_speed 1.0 \
  --log_level DEBUG \
  --vlac.enable=true \
  --vlac.python_executable="$HOME/miniconda3/envs/vlac/bin/python" \
  --vlac.vlac_root="$HOME/project/VLAC" \
  --vlac.model_path="$HOME/project/VLAC/models/VLAC" \
  --vlac.reference_video="$HOME/project/Evo-RL/datas/pick_ref/pick_long_task_ref.mp4" \
  --vlac.camera_key=head \
  --vlac.decision_mode=value \
  --vlac.reference_frames=6 \
  --vlac.sample_interval_s=1.0 \
  --vlac.value_smoothing_samples=3 \
  --vlac.value_min_progress=2 \
  --vlac.value_trend_s=2 \
  --vlac.value_confirm_samples=3 \
  --vlac.startup_grace_s=10 \
  --vlac.stall_window_s=18 \
  --vlac.stall_confirm_s=5 \
  --vlac.stall_min_samples=10 \
  --vlac.value_high_threshold=90 \
  --vlac.value_high_confirm_s=3 \
  --vlac.alert_cooldown_s=5 \
  --vlac.log_scores=true
```

Multi-object containment example:

```bash
PYTHONPATH=src "$HOME/miniconda3/envs/evo-rl/bin/python" \
  scripts/vlac_intervention_replay.py \
  --video "$HOME/project/Evo-RL/datas/pick_ref/videos/chunk-000/observation.images.head" \
  --task "Pick up all of the fruits and put them in the basket." \
  --sam2.mode=containment \
  --sam2.python_executable="$HOME/miniconda3/envs/grounded_sam2/bin/python" \
  --sam2.grounded_sam_root="$HOME/project/Grounded-SAM-2" \
  --sam2.object_prompt="apple. orange. tangerine. onion." \
  --sam2.target_prompt="basket." \
  --sam2.containment_threshold=0.60 \
  --sam2.confirm_s=2.0 \
  --sam2.confirm_samples=3 \
  --vlac.enable=true \
  --vlac.python_executable="$HOME/miniconda3/envs/vlac/bin/python" \
  --vlac.vlac_root="$HOME/project/VLAC" \
  --vlac.model_path="$HOME/project/VLAC/models/VLAC" \
  --vlac.reference_video="$HOME/project/Evo-RL/datas/pick_ref/pick_long_task_ref.mp4" \
  --vlac.task="Pick up all of the fruits and put them in the basket." \
  --vlac.decision_mode=value
```

Composite example for "apple in basket + cup on plate":

```bash
PYTHONPATH=src "$HOME/miniconda3/envs/evo-rl/bin/python" \
  scripts/vlac_intervention_replay.py \
  --video /path/to/two_object_episode.mp4 \
  --task "Put the apple in the basket and place the cup on the plate." \
  --sam2.mode=containment \
  --sam2.mode=center_distance \
  --sam2.object_prompt="apple." \
  --sam2.target_prompt="basket." \
  --vlac.placement.enable=true \
  --vlac.placement.source_query="cup" \
  --vlac.placement.target_query="plate" \
  --vlac.placement.center_distance_threshold_px=12 \
  --vlac.enable=true \
  --vlac.python_executable="$HOME/miniconda3/envs/vlac/bin/python" \
  --vlac.vlac_root="$HOME/project/VLAC" \
  --vlac.reference_video=/path/to/success_reference.mp4 \
  --vlac.task="Put the apple in the basket and place the cup on the plate."
```

SAM2 placement checking can be enabled with the same parameters used during
recording:

```bash
  --vlac.placement.enable=true \
  --vlac.placement.python_executable="$HOME/miniconda3/envs/grounded_sam2/bin/python" \
  --vlac.placement.grounded_sam_root="$HOME/project/Grounded-SAM-2" \
  --vlac.placement.source_query=fruit \
  --vlac.placement.target_query=basket \
  --vlac.placement.relation=center_distance \
  --vlac.placement.center_distance_threshold_px=13 \
  --vlac.placement.sample_interval_s=1 \
  --vlac.placement.redetect_interval_s=2 \
  --vlac.placement.confirm_s=2 \
  --vlac.placement.confirm_samples=3 \
  --vlac.placement.localization_timeout_s=3 \
  --vlac.placement.debug_dir=./outputs/placement_debug
```

For the current multi-fruit task, single-object center distance only validates
SAM2 localization and tracking. It is not a mathematically correct final
predicate for "all fruits inside the basket".

## Behavior

- `--video` accepts one video or a directory searched recursively for video files.
- Frames are read in video order and paced at the source FPS.
- The detector is started once and reused across all videos. `begin_episode()` is
  called for each video.
- The whole replay is treated as one monitored segment so the same level-triggered
  VLAC+SAM2 completion state can be queried.
- `--realtime_speed=1.0` is required for faithful time-window behavior. Larger
  values compress startup grace, stall windows and confirmation intervals.
- Pending model results are polled for `--flush_timeout_s` after each video so the
  final asynchronous VLAC/SAM2 result is not silently discarded.

## Outputs

Each run creates a timestamped directory under `--output_dir`:

```text
run_YYYYMMDD_HHMMSS_microseconds/
  run.log
  run_config.json
  events.jsonl
  episode_summaries.jsonl
  summary.json
  sam2_containment_000/
    initial_detections.json
    containment_frames.jsonl
    containment_frames.csv
    snapshots/
    summary.json
```

- `run.log`: terminal-equivalent logs, including VLAC debug values when enabled.
- `events.jsonl`: intervention events and detector state transitions with video
  time and absolute wall-clock time.
- `episode_summaries.jsonl`: per-video final completion, placement state, event
  counts and worker log paths.
- `summary.json`: all per-video summaries.
- `sam2_containment_*`: raw multi-object detection, per-frame containment,
  snapshots and worker summary for containment mode.

VLM recovery, robot policies, keyboard control and episode success/failure
labels are not involved in this replay script.
