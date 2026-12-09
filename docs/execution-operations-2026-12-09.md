# Execution operations, 9 December 2026

## The controller kept production's disk busy

At 16:40, production's "full" I/O pressure was 4.3-4.9 % with nothing running there. The
launch recheck refuses work above 5 % (`host_pressure`). In the previous 3 hours it stopped
40 production attempts, against 93 completions. Sampling `pg_stat_activity` showed the
controller running a query almost all the time. Two loops caused most of it.

### Finished jobs projected again and again (release 168, commit 62f3eda)

About half of the samples were the progress projection's shared-embedding count
(`shared_embedding_summaries`).

- Seven finished jobs still had pending progress events with `force` set. The final
  assembly forces one last projection, but for large requests the shared-embedding count
  always hit its 10 s limit.
- After a timeout the event keeps `force` and is retried after its cooldown, about 100 s
  for a normal request. A6ep0Ya (9,738 rows, finished 5 December) had been scanned that
  way for four days.
- Cohort events also kept marking these jobs dirty, because their embeddings were shared
  with the bulk user's batches.
- The finished jobs still showed their last running counts in the API and on the status
  page. For example, A6ep0Ya showed 5,504 of 19,476 predictions.

**Fix.** A completed job's projection (`progress.finalize`) reads only its own prediction
stages. All its embeddings have finished, so it marks them done with their last count and
skips the shared scan.

**Result.** At 16:51 the three normal jobs published their final counts (A6ep0Ya: 19,476 of
19,476). The bulk user's four finished jobs are finalized when their events next fall due.
I/O pressure fell to about 1.8 %.

### The queue-age walk never finished (release 169, commit 5c597cd)

The controller logged "Shared dependency queue-age refresh deferred" on almost every pass,
5-6 times a minute.

- `refresh_dependency_order` walks each request's unfinished stages and their shared
  producers, keeping one row per stage and consumer age. Its cost grows faster than its
  page:

  | Background requests | Time |
  | --- | --- |
  | 1 | 0.2-0.3 s |
  | 4 | 2.4 s (32,287 rows for 13,100 stages) |
  | 32 | over 20 s |

- The controller paged 32 requests under a 3 s limit. Every page timed out, and the cursor
  did not advance, so it retried the same page every few seconds. Nothing was refreshed and
  the disk stayed busy.

**Fix.** The controller now pages one request at a time within the same 1 s budget per pass.
Because the walk only ever moves a queue age earlier, the result is the same oldest-consumer
age. A page that still times out is skipped (savepoint, warning "Shared dependency queue age
skipped requests"). A timeout no longer stops the sweep.

**Result.** No deferrals or skips after the deploy. I/O pressure was 0.2-0.7 %.

### Rollout

| Release | Deployed | Image | Files |
| --- | --- | --- | --- |
| 168 | 16:51 | `sha256:80e07d1c…`, FROM r167 | `api/execution/progress.py` |
| 169 | 17:01 | `sha256:73a3700f…`, FROM r168 | `api/execution/dependency_order.py`, `api/management/commands/execution_controller.py` |

- Each was deployed to backend, controller and control worker with
  `release16N/deploy_control16N.sh` (`deploy16N_run.sh`), after a compose dry run.
- **Preservation:** before and after each deploy, all 136 unfinished jobs were present with
  unchanged checksums, and Redis was identical (legacy queue 5,002, control queue empty).

## Other findings

- **Production idle.** Its only queued work was 271 of the bulk user's final assemblies. All of
  them were waiting for predictions on the GPU host.
- **GPU-host disk.** Free space fell from 287 GiB (7 December, after cleanup) to 125 GiB. In the
  last 30 hours, the outputs still stored on the GPU host were transient residue matrices,
  which are deleted after their predictions read them:
  - OmniESI: 102 GiB;
  - KinForm-L: 17 GiB.

  Permanent outputs were 2 GiB. The drain margin (`transient_drain_headroom`) holds new
  producers once free space nears the 50 GiB floor plus 20 GiB.
- **GPU utilization.** Mean GPU utilization was about 25 % (60 s sample at 16:45). The host ran 17
  OmniESI predictions, which use the CPU only, and 3 GPU encoders. Load average was 14-22 on
  20 cores.
  - Encoder reservations are 3.8-6.2 GiB VRAM each, so three fill the 20 GiB card after the
    2 GiB guard.
  - Each embedding attempt lasts about 40 s, much of it model loading.
- **Duplicates.** The bulk user's six duplicate OmniESI jobs had already completed.
- **Bulk user.** 195 jobs: 59 completed and 136 processing (2.36 M rows). 48 jobs (896 k rows)
  finished between 8 December 11:00 and 9 December 17:00.
