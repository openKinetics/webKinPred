# Execution operations, 8 December 2026

## The GPU sat idle behind its own claims

At 10:20 the GPU host was at 0 % utilization with a load average of 0.01, and no research job
was running. In the previous 30 minutes, 102 of its claims had ended in HTTP 503.

- **Other users:** 6 jobs (21,403 rows) were processing.
- **Bulk API user (`ak_f7eb2`, lowest priority since 7 December):** 184 unfinished jobs, about
  3.25 million rows. 50,454 of their ready stages could run:

| Runnable background stages | Count |
| --- | --- |
| KinForm-L embeddings | 34,540 |
| OmniESI embeddings | 7,885 |
| molecular-KinForm embeddings | 3,985 |
| CatPred embeddings | 3,642 |
| OmniESI predictions | 380 |
| Assemblies | 20 |

That user's GPU work had slowed to about 10 OmniESI embeddings an hour, and none of their
98,741 KinForm-L embeddings had started.

Release 166 ranks only foreground stages while foreground work can be admitted. Here no
foreground GPU work fitted, so the GPU claim ranked the whole background backlog again. That
meant proving the dependencies of 158,000 ready stages, which took 5.1-5.4 s against the 3 s
statement limit.

## Release 167: claims rank a bounded set

### Hints on each stage (migration 0048)

| Column | Meaning |
| --- | --- |
| `blocked` | A dependency is unfinished. |
| `queued_at` | `COALESCE(oldest_consumer_at, job submission, execution creation)`, the time claims rank by. |

**Upkeep.** Database triggers keep both columns current, because stages and dependency links
change in many places: planning, cohorts, recovery, completion and bulk updates.

- A trigger never waits for a stage another transaction holds; it skips it.
- The controller refreshes the dependants of stages finished in the last 15 s every 2 s.
- It also walks all unfinished stages in chunks of 2,000 every 10 s, about one pass in 30 minutes.

**Model.** `WorkStage.save()` without `update_fields` no longer writes these columns back from
a stale instance.

**Index.** The partial index `stage_ready_queue` on `(profile_id, queued_at, created_at) WHERE
state = 'ready' AND NOT blocked` keeps each profile's runnable stages in queue order.

### The claim

- **Hint filter.** `runnable` adds `blocked = false`. The exact dependency check stays in
  every ranking query, so a stale hint can delay a stage but never start one early.
- **Bounded ranking.** When no foreground work can be admitted, the claim ranks:
  - foreground stages and the background stages they need;
  - priority stages;
  - each eligible profile's first 128 runnable stages in queue order (`QUEUE_HEADS`).

  Within a profile, a background stage past the head waits for the stages queued before it.
  For foreground and priority work, the ranking is unchanged.
- **Ranking from stage IDs.** Every ranking query starts from the collected stage IDs, not
  from the requests. 8,572 finished cross-job cohort requests have no job, so they never
  count as finished. Before this change, each claim query first probed their stages, at
  0.5-0.8 s per query.

The cohort planner's own `blocked` annotation was renamed to `has_blocked_dependency`, because
it clashed with the new field.

### Two plans caught in dry runs

Dry runs in a one-off r167 container caught two query plans that would have kept claims slow
after the deploy:

1. **The first queue-head query** joined requests. The planner then started from 24,000
   background executions, and the query took 12.6 s. The released query reads only the index:
   0.2 s for all 220 profiles from a cold cache.
2. **The ranking queries** still started from the requests, at 0.5-0.8 s each.

Afterwards, a GPU claim's own queries took about 0.6 s and a production claim's about 0.9 s.
The rest of each dry run waited for the host lock, which r166's failing claims held.

### Rollout

| When | Step |
| --- | --- |
| 10:44 | `preserve113.sh before167`: 190 unfinished jobs; Redis legacy queue 5,002, control queue empty. |
| 10:45 | The migration's column step hit its 5 s lock timeout. The controller's loop holds the stage table for 7-10 s at a time, and r166's GPU claims for up to 6.5 s. |
| 10:45:50-10:46:34 | Controller stopped (`release167/migrate_window167.sh`). Applied on the second attempt. |
| 10:46-10:48 | `migrate167.sh backfill`: 155,293 stages updated in 100 s. 50,450 ready stages unblocked, 105,098 blocked. |
| 10:55:50 | Deployed `webkinpred-control-fix:r167` (FROM r166, commits 964704c, 67dfadb and d7ff672) to backend, controller and control worker with `release167/deploy_control167.sh`. |

- **Preservation:** all 190 jobs were present afterwards with unchanged checksums, and Redis was
  identical.
- **Result:** within 5 minutes the GPU host was at 87-96 % utilization. It completed 92 attempts
  and ran 13 at once: OmniESI and molecular-KinForm embeddings, OmniESI predictions and
  similarity. It had no further 503s.

## Assemblies that could never be admitted

Production admitted nothing although 20 of the bulk user's assemblies could run. On
4 December, `production34-assembly-rows100000` had been cloned with twice the disk
reservation (9.61 GB). Production's disk budget is 8 GiB, and assembly runs only on
production.

The reservation is now the 50,000-row envelope's 4.80 GB. A 40,130-row assembly wrote
25 MB. The change is recorded in the profile's `evidence.envelope_extension.disk_revision`.

## Other users' requests waiting as `profiling_required`

Four normal requests exceeded every envelope:

- **CataPro Km (`d3rRRnJ`, `HLAjrxJ`):** SMILES of 1,228 characters, beyond the
  1,024-character envelopes.
- **IECata (`4tPbyOW`, `3M0XeWE`):** one 128-row chunk each of about 360 KB, beyond the
  290,086-byte envelope.

`release167/extend_envelopes_1208.py` cloned the profiles. Each clone records its reason in
`evidence.envelope_extension`, and `bind_profiles()` then bound every waiting stage.

| Method | Clones | New limit | Reservations | Why the computation does not grow |
| --- | --- | --- | --- | --- |
| CataPro prediction | 6 `*-mol4096` | `max_molecule_length` 4,096 | Unchanged from the 1,024-character clones | MolT5 truncates SMILES at 512 tokens (`custom_predict.py`, `truncation=True`); prediction reads fixed-size embeddings. |
| CataPro molecular embedding | `gpu16-CataPro-molecular-len4096` | `max_length` 4,096 | Unchanged | Same truncation. |
| IECata prediction | 4 `*-bytes1m` | `input_bytes` 1 MiB | RAM × 1.25 | Rows and protein length, which bound the residue embeddings, stay inside the measured envelope. |

## More CPU on the GPU host

With research idle, the GPU host's attempts reserved 26 of the 28.9 CPUs its budget allowed,
but used 8.3 of its 20 cores. Each attempt reserves its 2-CPU peak and averages about 0.6.

At the operator's request, the GPU host's budget changed:

| Setting | Before | After |
| --- | --- | --- |
| CPU budget | 30 | 48 |
| `cpu_overcommit` | 1.6 | 2.5 |

- **Unchanged:** the slice weight of 10, the GPU CPU floor and the external-load share. Research
  load still shrinks the reservable CPUs, and research still wins kernel contention.
- **Control side** (live `execution.env`, backup `execution.env.before167b`): the backend was
  recreated at 11:04. Preservation: 184 of 184 present with unchanged checksums, and Redis
  identical.
- **Agent side:** the agent takes the lower of its local and the control budgets. Until its own
  config changed, it refused 19 OmniESI predictions at launch with `waiting_cpu`.
  - The local config (`live20/gpu.json`) was raised, with backup `.before167b`.
  - The agent was drained for 6 minutes, then restarted at 11:14 with `roll167b.sh`.
  - Five attempts were still running. The restart stopped them (`executor_reconciled`) and
    they were retried.
- **Result at 11:17:** the host ran 22 attempts (44 CPUs reserved), against 13 before, with no
  launch refusals. CPU was about 69 % busy (about 45 % before), and the GPU was at 100 %.

## Still open

- **Production I/O pressure.** Production's launch recheck refuses work while "full" I/O
  pressure is above 5 % (`host_pressure`). Over 07:00-10:00, 25-37 attempts an hour were
  stopped this way, against 75-92 completions.
  - One sample at 11:03 (15 s): the agent, assembling, read 144 MB and wrote 103 MB. The
    controller's progress queries read about 70 MB.
- **Duplicate jobs of the bulk user.** Six OmniESI jobs (`QsJp8wI`, `5LdhZdp`, `4NwxHvO`,
  `pHwLpk8`, `Giubwq6`, `EK3HkfA`) repeat finished jobs with identical inputs and settings.
  They wait for the user's confirmation before they are canceled.
