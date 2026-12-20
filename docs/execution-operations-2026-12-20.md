# Execution operations, 20 December 2026

## 15-20 December

- The GPU host ran 51,169 attempts. All KinForm-L embeddings and predictions of the bulk
  user (`apikey:117`) finished. Its 43 unfinished jobs only need their assemblies and
  similarity.
- Jobs completed per day: 98 on 16 December, 25 on the 17th, 32 on the 18th and 76 on the
  19th. None failed.
- The GPU host has 1,120 GiB free and has not restarted since 15 December.

## Both hosts idle with 111 stages ready (20 December, 11:14)

The last attempt had finished at 08:56. Nothing was running on either host, and the
research jobs were gone. Two causes held 52 unfinished jobs.

### Assemblies reserved 4.5 GiB instead of 1.8 GiB (release 170, commit 0f831f3)

- Production had 17.7 GiB free, 2.7 GiB above its 15 GiB `disk_headroom`.
- `bind_profiles()` took the first fitting profile in id order. `production34-assembly-rows100000`
  sorts before `production34-assembly-rows20000`. So every assembly of 10,001-100,000 rows
  reserved 4.5 GiB of disk, although the 20,000-row clone covers 19,432 rows with 1.8 GiB.
- Clones share their measured profile's fingerprint, so production claimed with the bound
  profile and never substituted the smaller one.
- Held: the 43 bulk-user jobs and normal job `cmQg79J` (11,121 rows), which had waited
  with `waiting_disk` since 17 December 07:04.

**Immediate fix.** `release1220/unblock_1220.py` rebound the 87 ready assemblies of 20,000
rows or fewer to the 20,000-row clone. `cmQg79J` completed at 11:27.

**Lasting fix.** `bind_profiles()` keeps the first match's fingerprint (its host and image)
and takes the smallest reservation (RAM, then disk, then CPU) among that fingerprint's
clones that cover the input. Same-sized clones still bind in id order. A new contract test
covers it.

| Release | Deployed | Image | Files |
| --- | --- | --- | --- |
| 170 | 11:25 | `sha256:2dfd4e68…`, FROM r169 | `api/execution/control.py` |

- Deployed to backend, controller and control worker with `release170/deploy_control170.sh`
  (`deploy170_run.sh`), after a compose dry run.
- **Preservation:** all 51 unfinished jobs were present with unchanged checksums, and Redis
  was identical (legacy queue 5,002, control queue empty).

### Predictions waiting as `profiling_required`

67 predictions exceeded every envelope:

| Job | User | Method | Waiting since | Exceeded |
| --- | --- | --- | --- | --- |
| `TZl2U4L` | `apikey:113` | UniKP | 16 Dec | SMILES 1,246 characters |
| `M14W9UP` | `apikey:113` | CatPred | 16 Dec | SMILES 1,246 |
| `iQP3AKr` | `apikey:113` | DLKcat | 16 Dec | SMILES 1,246 |
| `XC24puM` | `apikey:113` | OmniESI | 17 Dec | SMILES 1,246 |
| `zPsTZhA` | `apikey:113` | EITLEM | 17 Dec | SMILES 1,246 |
| `6GCAHDw` | `apikey:113` | KinForm-H | 17 Dec | SMILES 1,246 |
| `gszIm8M` | `apikey:113` | OmniESI-O2DENet | 18 Dec | SMILES 1,246 |
| `b8WImAd` (60 chunks) | `apikey:132` | DLKcat | 20 Dec | up to 354 sequence units |

`apikey:113` submits the same 5,673-row input each day with another method. One 128-row
chunk has the 1,246-character SMILES that `l819iZ7` (KinForm-L) and `g9vCDq3` (TurNup)
hit on 15 December.

`unblock_1220.py` cloned:

- **SMILES up to 4,096 characters:** the 24 `*-mol1024` profiles of UniKP, CatPred, DLKcat,
  OmniESI, EITLEM, KinForm-H and OmniESI-O2DENet (kcat and Km, GPU and production), with
  unchanged reservations.
  - UniKP and KinForm-H encode a fixed 220-token SMILES window.
  - EITLEM uses fixed-size fingerprints.
  - DLKcat, CatPred and OmniESI build one small graph per substrate.
- **Up to 512 units:** `gpu16-` and `production16-DLKcat-predict-kcat-mol1024-units512`.
  DLKcat's script predicts one pair at a time and writes each result as it goes, so memory
  does not grow with the number of units.

Each clone records its reason in `evidence.envelope_extension`. `bind_profiles()` bound all
67 stages, and the daily jobs reached similarity by 11:27.

## Production disk

From 15 to 20 December, free space fell from 24.0 to 17.7 GiB:

| Item | Growth |
| --- | --- |
| Execution database (now 62 GiB) | +2.9 GiB |
| Blob store: permanent pooled vectors (now 25.9 GiB) | +1.9 GiB |
| Blob store: cache and protected | +0.8 GiB |
| `media/jobs` | +0.2 GiB |

- The largest tables are `api_artifact` (17 GB), `api_workstage` (16 GB) and
  `api_artifactdependency` (16 GB).
- At about 1.25 GiB a day, production falls below the 1.8 GiB that one large assembly needs
  above the floor within a day, and reaches the floor within about two days.
- Nothing in the staging folder frees space. `models-release` (36 GiB) is hard links to
  `models/`.

## Production floor lowered to 10 GiB (operator request)

At the operator's request, production's `disk_headroom` went from 15 to 10 GiB.

- **Supervisor:** `live20/production.json` (backup `production.json.before1220`). The
  supervisor applies the larger of its own and the control plane's headroom, so both had to
  change. The drained supervisor was restarted at 12:20 and resumed.
- **Control plane:** `EXECUTION_HOSTS_JSON` in `live20/execution.env.r170h`. The image is
  unchanged (r170). Backend, controller and control worker were recreated at 12:21
  (`deploy170h_run.sh`). All 43 unfinished jobs were present with unchanged checksums, and
  Redis was identical.
- **Interruption.** The control-plane restart interrupted 23 KinForm-L similarity attempts on
  the GPU host. They had run since 11:37-11:48 and were retried. Avoid control restarts while
  long attempts run.
- `retention.py` aims to keep the headroom plus 10 GiB free, so cache eviction now targets
  20 GiB free on production.

## Database compaction (operator request)

The operator asked to delete finished jobs' execution records and rebuild the three largest
tables.

### What was deleted

Stage and attempt rows were kept. The status API computes completed jobs' stage counts and
active execution time from them. Only bookkeeping that finished jobs no longer read was
removed:

- **Prediction payloads** (new `--strip-payloads` phase of `execution_prune_history`, commit
  71c4c10, run from the one-off image `webkinpred-control-fix:r171`; services stay on r170).
  - Every prediction chunk stored the request's whole experimental-results list (about
    2.3 MB uncompressed), plus its sequence map, molecular inputs and unit context.
  - Only the stage runner reads these keys. Recovery re-runs only embedding stages and the
    KinForm pool and binding steps.
  - Removed from 90,893 finished predictions of completed jobs. Shape, rows, offset, chunk
    and outputs stay.
- **Input links** of finished prediction, similarity and assembly stages (existing phase):
  36.5 million of 41.6 million rows. Embedding stages and the KinForm pool and binding steps
  keep theirs for recovery.
- **Residue catalogue rows** already deleted from disk (existing phase): 393,188 artifacts
  and 416,473 locations.

`release1220/prune1220_run.sh` and `prune1220b_run.sh` ran from 12:44 to 18:49. The second
round took in the bulk user's jobs, which finished by 15:09. The I/O-pressure gate (3 %)
protected launches throughout.

### Rebuild

`release1220/vf1220.sh run` ran from 18:57 to 19:13:

- snapshotted the queue;
- blocked submissions with the maintenance file;
- drained both hosts (no attempts were live);
- stopped the controller and control worker;
- ran `VACUUM (FULL, ANALYZE)` on each table, smallest rebuilt copy first, checking free
  space before each;
- restored everything.

| Table | Before | After |
| --- | --- | --- |
| `api_artifactdependency` | 15.8 GiB | 1.8 GiB |
| `api_workstage` | 16.1 GiB | 8.7 GiB |
| `api_artifact` | 17.3 GiB | 14.4 GiB |

- The database went from 64 GB to 36 GB. Production's free space went from 14.5 to
  39.7 GiB.
- `api_artifact` shrank least: 11 million of its rows are permanent pooled vectors and
  protected files.
- Seven jobs submitted during the day finished normally. Redis was identical before and
  after.
- Status for completed jobs still reports full stage counts and active time, for example
  `RDBUrDo`: 1,663 of 1,663 stages.

### Keeping it small

- The database grows mainly with catalogue rows (permanent vectors) and stage payloads.
- Running `execution_prune_history --apply --strip-payloads` periodically, with I/O gating,
  keeps the freed space reused. The files shrink only with another rebuild.
