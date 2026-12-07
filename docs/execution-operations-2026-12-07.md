# Execution operations, 7 December 2026

## Almost nothing finished from 5 December evening until 7 December 11:15

At 11:00 on 7 December:

- **Jobs:** one job had completed since 5 December 19:00. Twenty-three jobs of other users
  were waiting, some since 5 December; several were 2-row jobs. The bulk API user's
  (`ak_f7eb2`) 184 jobs, about 3.25 million rows, were waiting as well.
- **GPU host:** it sat at 52.9 GiB free against its 50 GiB floor. Since 6 December about
  1,000 of its attempts, almost all OmniESI predictions, had stopped two seconds after they
  started, with "Capacity changed during artifact transfer" (`waiting_disk`).
- **Production:** it ran no attempt from 6 December morning until 11:07 on 7 December.
- **Claims:** from at least 09:10, 60-98 claims per host in every 10 minutes ended in
  HTTP 503, because a query reached the 3 s statement limit. Claims that did answer admitted
  nothing on production.

### The GPU host filled to its floor again

OmniESI embedding cohorts wrote 44 GiB of transient residue matrices from 4 December 12:00:

| When | Matrices written |
| --- | --- |
| 4 December afternoon | 25 GiB |
| 4 December night | 10 GiB |
| 5 December evening | 7.5 GiB |

The drain margin of releases 160-162 applies only while a prediction reading such matrices
is runnable. While the predictions still waited for other cohorts, the cohorts were
admitted down to the floor.

| Time | GPU host free disk |
| --- | --- |
| 4 December 15:00 | 70.1 GiB |
| 5 December 06:00 | 53.3 GiB |
| 5 December 15:00 | 57.7 GiB |
| 5 December 21:00 | 52.6 GiB |

It stayed flat from then on.

### Every prediction that could free it was stopped at launch

The supervisor copies each input into the attempt's folder and then rechecks admission just
before creating the container. That recheck counted the copy twice:

- once in free disk, which the copy had already reduced;
- once in the attempt's full reservation, which covers the copy (2.39 GB plus twice the
  inputs).

On 7 December the room above the floor was 2.86 GiB and a reservation 2.80 GiB, so each
prediction fitted when claimed. After copying about 0.2 GiB of inputs, the recheck refused
it. Near the floor the margin admits only these predictions, so the host ran nothing else
either.

### Claims were too slow to reach runnable work

The claim's "oldest ready stage" query took 1.6 s on its own. Most of that time went to
166,000 heap fetches in the incomplete-dependency check on `api_workstage_dependencies`:
only 73 % of that table's pages are marked all-visible, and the newest rows (the bulk
user's stages) are not.

Under both hosts' claims it often passed 3 s. On production, claims that did answer spent
about 4 s each (`executor.loop`: claim phase 4.1 s, 10 claims, 0 claimed). The 4 s bound on
a scan that has admitted nothing probably ended them before they reached the stages
production can run. This last step was not traced directly.

## Changes

- **Bulk user moved to lowest priority (about 11:05).** The operator approved
  `execution_background_priority --api-key-prefix ak_f7eb2`, which matches only key 117. It
  moved 184 unfinished jobs to background; 23 normal jobs remained. Within a minute
  production ran other users' CatPred predictions, and claim 503s on production fell from
  57-93 to 10 per 10 minutes.
- **GPU supervisor r165 (commit 1ccdf94).**
  - Change: the launch recheck reads free disk after the copy and holds the attempt only
    to the rest of its reservation. The attempt now counts in the ledger as a released
    holder of its full disk reservation, with its copied bytes observed, so the disk
    budget check is unchanged.
  - Image: `webkinpred-supervisor:r165-gpu`, FROM r152-gpu plus `tools/executor/agent.py`.
    The running r152 copy of that file matched commit 5ea7605 byte for byte, and no other
    executor code had changed since.
  - Rollout: rolled at 11:15:38 with no attempts running. The rollback container is
    `webkinpred-gpu-executor-rollback165`.
  - Result: the next OmniESI prediction launched.
- **Control r165 (commit 197c0b9).**
  - Bug: a foreground stage that did not fit asked background attempts to stop before the
    drain margin was consulted. At 11:16 another user's embedding stopped a background
    OmniESI prediction 10 s after it started, 2.5 GiB above the GPU host's floor. Had such
    work kept the last gigabytes, no prediction would have fitted again.
  - Fix: work the margin holds no longer preempts.
  - Rollout: hot-patched at 11:27:21 (gunicorn `SIGHUP`). Deployed at 11:28 as
    `webkinpred-control-fix:r165` (FROM r164) with `release165/deploy_control165.sh`.
  - Preservation: 207 of 207 unfinished jobs present afterwards, checksums unchanged. Redis
    identical (legacy queue 5,002, control queue empty).

## Still open

- **The drain margin is off under this backlog.** Its probe ("is a consumer of transient
  inputs runnable?") took 0.7-1.5 s against its own 500 ms bound, so it fell back to holding
  nothing. Very few of the ready consumers are runnable: of 17,268 ready OmniESI and
  KinForm-L predictions examined, 16 had all their dependencies complete. The rest wait for
  further cohorts. A probe that looked up 16 runnable consumers directly took 0.85 s and
  was not kept.
- **Cohorts outrun their predictions.** Each OmniESI prediction needs matrices from several
  cohorts. Cohorts admitted in age order can fill the GPU host with matrices whose
  predictions still wait for other cohorts, and only finished predictions free them. With
  less than one prediction's reservation (2.46-3.16 GiB) above the floor, none fits at all.
  At 11:39 the room was 2.5 GiB. A durable fix would admit cohorts that complete waiting
  predictions first. Freeing space on the GPU host (the cutover leftovers awaiting the
  operator) buys time, not a cure.
- **Claim query cost.** The claim's oldest-ready-stage query takes about 1.5 s, mostly random
  index reads on the rotating disk while it proves that each ready stage's dependencies are
  complete. A `VACUUM (ANALYZE)` of `api_workstage_dependencies` at 11:37 took 5 s without
  raising I/O pressure. It removed that table's heap fetches but not the query time.
  Claim 503s fell from about 160 per 10 minutes before 11:05 to 38 in 11:29-11:39, mostly
  because of the priority change.
- **Production database growth.** The execution database grew 17.7 GiB in three days
  (36.9 to 54.6 GiB), almost all from preparing the bulk user's jobs; 172 of 184 already
  have their stages. Production has 42 GiB free against its 15 GiB headroom.
