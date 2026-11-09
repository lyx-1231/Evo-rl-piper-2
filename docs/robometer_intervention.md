# Robometer online intervention monitoring

Robometer can replace VLAC as a non-blocking rollout monitor. It currently uses
only the `head` RGB camera. Robometer runs in an independent inference service so
the Evo-RL recording process does not import the Robometer model or its Python
dependencies.

## Start the Robometer service

In the Robometer repository:

```bash
uv run python robometer/evals/eval_server.py \
  server_url=0.0.0.0 \
  server_port=8000
```

The server should preferably use a GPU that is not running the rollout policy.

## Single-stage rollout

If `robometer.stages` is omitted, Evo-RL uses `dataset.single_task`:

```bash
lerobot-human-inloop-record \
  ...existing robot, teleop, policy and dataset arguments... \
  --vlac.enable=false \
  --robometer.enable=true \
  --robometer.server_url=http://127.0.0.1:8000 \
  --robometer.camera_key=head \
  --robometer.sample_interval_s=1.0 \
  --robometer.window_size=8 \
  --robometer.stage_success_threshold=0.6 \
  --robometer.stage_success_confirm_samples=2 \
  --robometer.stage_success_confirm_s=1.0 \
  --robometer.startup_grace_s=10 \
  --robometer.stall_window_s=20 \
  --robometer.stall_confirm_s=5
```

## Sequential multi-stage rollout

Provide ordered stage instructions:

```bash
lerobot-human-inloop-record \
  ...existing robot, teleop, policy and dataset arguments... \
  --vlac.enable=false \
  --robometer.enable=true \
  --robometer.server_url=http://127.0.0.1:8000 \
  --robometer.camera_key=head \
  --robometer.stages='["Pick up the kettle and set it down.", "Pick up the cup and place it on the saucer."]' \
  --robometer.sample_interval_s=1.0 \
  --robometer.window_size=8 \
  --robometer.stage_success_threshold=0.6 \
  --robometer.stage_success_confirm_samples=2 \
  --robometer.stage_success_confirm_s=1.0 \
  --robometer.stage_timeout_s=60
```

Stages are strictly sequential. A later stage is not submitted to Robometer
until every earlier stage has confirmed success. If an earlier stage never
completes, the episode prediction remains a failure even if the final scene
looks complete. A low-frequency final-stage probe can still report
`stage_skipped` for human intervention.

## Intervention signals

The monitor logs:

- `stalled`: current stage progress has not increased in the configured window.
- `regressed`: current stage progress decreased materially.
- `stage_timeout_N`: stage N exceeded its configured duration.
- `stage_skipped`: final-stage success appears while an earlier stage is incomplete.
- Episode summary with completed, failed and not-reached stages.

The monitor only prints recommendations. It does not take over control or change
the dataset `episode_success` label. The existing intervention key remains
authoritative.

## Timing behavior

- One RGB frame is captured at `sample_interval_s`.
- The latest `window_size` frames form one causal Robometer input.
- Jobs use a latest-only queue; if inference is slower than sampling, stale
  windows are dropped instead of accumulating.
- Results older than `max_result_age_s` are rejected.
- Human intervention pauses inference and clears progress-trend evidence, but
  completed stage state is retained.

## Tests

```bash
conda run -n evo-rl python -m unittest \
  tests.scripts.test_robometer_intervention_detector -v
```

## Offline online-stream replay

`scripts/robometer_intervention_replay.py` reads a video through OpenCV one
sampled frame at a time. It sleeps according to `sample_interval_s` and
`realtime_speed`, so the detector sees an online stream rather than a
pre-materialized video tensor.

```bash
/home/zhiyu/miniconda3/envs/evo-rl/bin/python \
  scripts/robometer_intervention_replay.py \
  --video /path/to/video_or_directory \
  --task "Put the kettle on the green plate." \
  --realtime-speed 1.0 \
  --robometer.server_url=http://127.0.0.1:8000 \
  --robometer.camera_key=head \
  --robometer.sample_interval_s=1.0 \
  --robometer.window_size=8 \
  --robometer.stage_success_threshold=0.6 \
  --robometer.stage_success_confirm_samples=2 \
  --robometer.stage_success_confirm_s=1.0 \
  --robometer.startup_grace_s=5 \
  --robometer.stall_window_s=10 \
  --robometer.stall_confirm_s=5 \
  --robometer.stall_min_samples=5
```

For multi-stage analysis, omit `--task` and repeat `--stage` in execution order.
The script writes a timestamped run directory containing:

- `episode_summary.csv` for quick inspection;
- `episode_summary.jsonl` for machine-readable per-episode results;
- `<episode>_summary.json` for individual episodes;
- `events.jsonl` with online scores, stage transitions and intervention alerts.
