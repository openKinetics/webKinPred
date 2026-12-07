# Execution operations, 4 December 2026

## The GPU host filled with OmniESI matrices that their predictions could not drain

A batch submitted on 3 December from 12:32 (four 76,900-row requests, five 19,432-row
requests and several smaller ones) used CatPred, OmniESI, KinForm-H and other methods. By
11:57 on 4 December the GPU host had 59.7 GiB free against its 50 GiB floor. On
27 November it had 148.4 GiB free. Its blob store had grown by 67 GB in a week, and by
63 GB (878,000 files) in the last 24 hours alone.

Most of that growth was not permanent data. OmniESI embedding cohorts write one per-residue
matrix per protein (`sequence_info/omniesi_esm2/*.pt`, about 2.9 MB each). The retention
policy marks these `transient`: they are deleted once every prediction reading them has
finished. 35,652 such matrices (58 GB) were on the GPU host, waiting for 513 ready OmniESI
prediction stages (about 126 matrices each). Cleanup itself kept up, deleting about 5,700
blobs an hour as predictions finished.

The predictions could not start. Each one reserves 2.39 GB of disk plus twice its inputs
(about 2.6 GB). Only about 10 GiB was left above the floor, and the claim examines GPU work
first. CatPred embeddings (1.08 GB reservations, small permanent outputs) and further
OmniESI cohorts took each freed gigabyte. The host ran 4 attempts on 6.6 of 20 CPUs at 18 %
GPU while 375 OmniESI predictions waited, and at 11:00 the floor guard stopped 55 attempts.

### Releases 160-162

- **r160 (commit 106719c, 12:11).** Embedding stages producing transient outputs need 20 GiB
  more free disk than the floor while a runnable same-method stage reads transient inputs.
  This was not enough. At 53 GiB free, CatPred embeddings (not transient producers) still
  took every freed gigabyte, and no prediction started.
- **r161 (commit 39b666a, 12:20).** Within 20 GiB of the floor, while a runnable stage reads
  transient inputs (a "drain"), only drains, priority requests and final assembly are
  admitted. The changes:
  - Methods that write transient outputs are learned from producers that completed in the
    last day or are ready now. Older stages of the same profile predate the retention
    policy: `gpu16-OmniESI-omniesi_esm2` looked permanent by its first completed stages.
  - A stage counts as a drain if one of its first 16 inputs is transient.
  - Nothing is held when even the smallest drain could not fit on an idle host.
  - Each probe runs under its own 500 ms statement limit and falls back to the old behaviour.
    A per-method consumer probe over CatPred's 1,440 ready predictions took more than 3 s,
    and the claim's limit is 3 s.
- **r162 (commit f153a02, 12:27).** r161 decided a hold only after a stage's input-size and
  location queries, and rewrote its waiting reason each time. Near the floor it walked
  hundreds of held CatPred embeddings per claim under the host lock, and set
  `waiting_consumers` on 658 of them. The consequences:
  - Claims outlasted the agent's request timeout, so the two OmniESI predictions it admitted
    (12:24:47, 12:25:05) were reconciled away.
  - Production's control calls timed out (24 between 12:10 and 12:20).
  - One-minute full I/O pressure reached 4.9 %.

  r162 decides the hold right after the capacity check, skips the rest of a profile once
  profile-level facts held it, and only writes a changed waiting reason. Afterwards
  production's full I/O pressure was 0.24 % and its claims took 0.97 s. OmniESI predictions
  ran on the GPU host, one at a time at first.

The margin is `TRANSIENT_DRAIN_HEADROOM` (20 GiB) and can be set per host with the
`transient_drain_headroom` budget. Held stages show `waiting_consumers`.

Some of the 12:00-12:10 control timeouts on production came before any deploy, while I ran
diagnostic joins over the artifact catalogue on its rotating disk. Keep such queries
index-driven: `EXPLAIN` first, and avoid sequential scans of `api_artifact` (13 GB).

### Preservation

Every control restart (r160, r161, r162) was bracketed by `preserve113.sh` snapshots:

- **r160:** 28 of 28 unfinished jobs present afterwards, checksums unchanged.
- **r161 and r162:** 29 of 29.

The legacy Redis queue kept 5,002 messages, and the control queue was empty throughout.

### Draining after release 162

From 12:31 the GPU host ran OmniESI predictions back to back, one at a time: about 25 s
each, with reservations of 2.7-2.9 GiB against 3.9 GiB of room above the floor. Free disk
rose from 52.98 GiB (12:25) to 53.88 GiB (12:35). Each prediction frees about 113 MB of
matrices on average, and concurrency grows by one for each 2.85 GiB freed. By that estimate
the host reaches 70 GiB (floor plus margin) in about an hour, after which held embeddings
resume. The 7,251 attempt journals on the GPU host (5.6 GB, mostly `request.json`) are kept
24 hours by design and were left alone.

## 76,900-row requests had no assembly or similarity envelope

The four 76,900-row requests' final assembly (two stages each) and CatPred similarity stages
were `profiling_required`: the largest row envelopes were 50,000 rows. As on 11 November,
assembly appends one 128-row chunk at a time and similarity streams 128-row chunks, so memory
does not grow with rows; disk does. A 40,130-row assembly wrote 25 MB against a 4.8 GB
reservation.

`extend_envelopes_1204.py` (in the production staging folder) cloned three profiles with
100,000-row limits, RAM x1.25 and disk x2, recording the reason in each profile's
`evidence.envelope_extension`. The image, settings and model identity are unchanged. The
clones are `production34-assembly-rows100000`, `gpu16-CatPred-similarity-rows100000` and
`production16-CatPred-similarity-rows100000`. `bind_profiles()` then bound all 12 stages, and
no ready stage is unbound.

## API submissions timed out behind Cloudflare (HTTP 524)

A bulk API user (key `ak_f7eb2`, the source of the 3 December batch) reported HTTP 524
errors when submitting large files and when polling status with several scripts in
parallel. Cloudflare returns 524 when the origin has not answered within 100 s. The server
kept working and created the job anyway, so the client resubmitted: one 19,433-row input was
submitted three times (`J6OVvGx`, `qP7JhcV`, `QsJp8wI`).

Server-side durations of `POST /api/v1/submit/`:

| Request | Server time |
| --- | --- |
| 4 × 76,900-row CatPred files, in parallel (3 December 12:29) | 234-252 s |
| 19,433-row OmniESI files with experimental values, in parallel | 58-257 s |
| 19,433-row OmniESI files with experimental values, sequentially (4 December) | 57-71 s |

Status requests themselves took 0.1-0.5 s. Their 524s came from waiting for one of the 12
gunicorn workers while parallel submissions occupied them for minutes.

Two causes:

- **Experimental lookup.** `lookup_experimental` filtered the whole experimental table
  (57,000 Km or 24,000 kcat rows) once per protein/substrate pair: 96 s for 19,433 rows.
  It now indexes the table once by (InChI, sequence), keeping the first row of each pair as
  the filter did, and converts each distinct substrate once. It returned identical results
  for all 20 distinct inputs submitted on 3-4 December and for 3,040 pairs drawn from the
  tables, in about 2 s per 19,433 rows.
- **Quota lock.** Under execution v2 the quota reservation locks the key's `QuotaDay` row
  until the submission transaction commits, and the lookup ran after it. Parallel
  submissions from one key therefore ran one at a time while each held a worker. The
  4 parallel CatPred submissions created their jobs 9, 6 and 10 s apart, each just after the
  previous commit. The lookup now runs before the reservation.

A 19,433-row submission with experimental values now takes 2.2-3.7 s. The upload time of
the 76,900-row (56 MB) files was not established. Parsing and validating them takes about
1 s, so most of their 225 s before job creation was probably upload or queueing.

## Neither executor ran anything from 13:40 to 15:34

From 13:40 the GPU host admitted nothing, and every attempt production admitted was
reconciled away (22-24 times each for single-row jobs of other users). The causes
interlocked:

- **GPU page held entirely.** At 70.2 GiB free the GPU host was at its floor plus the drain
  margin. Its 512-row candidate page, ordered by submission time, held only CatPred
  embeddings from the 76,900-row requests, and r161/r162 held both of their profiles. The
  OmniESI predictions that drain the floor were behind them, so the claim admitted nothing.
- **Production page full of unrunnable work.** Production advertises OmniESI prediction
  profiles for Km only. Its page took the GPU host's ready OmniESI kcat predictions too,
  because other hosts' profiles joined the page by method and model identity without
  regard to target. Each was fetched, given its own alternatives query (loading full
  profile rows), and rejected for its target, at about 100 ms each.
- **Claims past the agent's patience.** Production claims took 9.5-10 s against the agent's
  8 s request timeout. The one attempt each claim admitted at the end was reconciled.
- **Row locks.** While scanning, production held `FOR UPDATE SKIP LOCKED` row locks on those
  OmniESI predictions, so the GPU host's claims skipped them as well.

Code changes (commit a56f9ae):

- Profiles all of whose non-priority stages are held are decided once per claim and leave
  the page before it is cut, so drains and other work reach it.
- Another host's profile joins the page only when its targets can overlap a fitting local
  profile.
- Alternatives are queried once per method per claim.
- A scan that has admitted nothing stops after 4 s (`CLAIM_SCAN_SECONDS`).

The fix went live at 15:34:11. Both fixes were copied into the running backend container
and gunicorn was sent `SIGHUP` right after a submission finished. New workers loaded the
code while old ones finished their requests, so no request was cut off. The backend is the
only container that runs claims and submissions.

In the first 6 minutes:

- 49 OmniESI predictions completed on the GPU host.
- Production completed 19 attempts and had one reconciled.
- Production claims took a median of 1.4 s.

Image `webkinpred-control-fix:r164` (FROM r163, FROM r162) holds the same code. It was
deployed at 15:47 with `release164/deploy_control164.sh`, bracketed by `preserve113.sh`: all
205 unfinished jobs were present afterwards with unchanged checksums, and Redis was identical
(legacy queue 5,002, control queue empty).

After the fix, 160 OmniESI predictions of `QsJp8wI` went to `recovering`. That request
duplicates `J6OVvGx`, and its predictions reuse matrices that retention correctly deleted
once `J6OVvGx` finished (cleanups at 04:49, 10:38 and 10:39). The claim schedules their
regeneration, as designed.

## Still open

Production free space was 66.0 GiB, down from 76.1 GiB on 27 November. In that week the
execution database grew by 5 GB, job media by 0.55 GB and blobs by 2.8 GB.

Once submissions became fast, the bulk user submitted about 100 requests within the hour:

| Method | Distinct inputs | Rows |
| --- | --- | --- |
| OmniESI | 61 | 1,302,068 |
| KinForm-L | 31 (still arriving at 15:39) | 602,399 |
| CatPred | 7 | 318,133 |

Twenty requests of other users (55,038 rows) wait behind them in submission order. The
existing lowest-priority rule (`execution_background_priority --api-key-prefix ak_f7eb2`,
as already used for `ak_cedf2c7`) would run them on spare capacity only. It was not applied
without the operator's decision.
