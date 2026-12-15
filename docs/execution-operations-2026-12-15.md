# Execution operations, 15 December 2026

## The GPU host stalled on a full disk

The GPU host's last attempt finished on 12 December at 16:59. Nothing ran on either host
until it was powered off on 15 December. On 15 December at 08:57 it had 6.8 GiB free, below
its 50 GiB `disk_headroom`.

- **What filled it.** On 12 December, KinForm-L embeddings for the bulk user's jobs ran at
  up to 862 an hour. Each one leaves a residue matrix in the blob store until its
  predictions read it. At 16:00, 204 KinForm-L embeddings and 13 KinForm-binding
  predictions were stopped with `waiting_disk`.
- **Why it could not recover.** Predictions also reserve disk, so the predictions that
  would have consumed the matrices could not start either.
- **Blob store** (`/var/lib/webkinpred/blobs`, 306 GiB):
  - transient KinForm-L residue matrices: 100,151 matrices, 246 GiB. Every one is still an
    input of an unfinished stage, so none could be collected;
  - permanent pooled vectors: about 57 GiB.
- **Outside webKinPred.** Free space fell about 118 GiB from 9 December, against 68 GiB
  of blob growth. A research output directory created on 12 December holds 58 GiB.
- **Remaining bulk-user work.** All 46 of the bulk user's unfinished jobs use KinForm-L.
  - The binding predictions wait for 38,809 per-request KinForm-L embedding stages.
  - Those wait for 6,307 shared cohort embeddings, which are runnable.
  - Each cohort adds residue matrices until the predictions that read them complete.

### First cleanup

The host was back at 19:06, with 13.9 GiB free. At the operator's request, I deleted only
regenerable items:

- mamba package archives and index cache;
- the uv cache;
- 18 disabled snap revisions;
- exited `wk-*` containers;
- the Docker build cache.

Free space rose to 25.9 GiB, still below the 50 GiB floor.

At 19:30 the operator chose three old research directories for deletion. They were not in
use, and no webKinPred path linked to them:

| Directory | Size |
| --- | --- |
| `saleh/kinetics/results/embeddings/prot_t5_res` | 623 GiB |
| `saleh/kinetics/results/pca_reps` | 123 GiB |
| `Documents/llama` | 153 GiB |

Free space went from 25.1 to 922.9 GiB. The webKinPred cutover leftovers stay for now:

- the `webkinpred_release_registry` volume (53 GiB);
- the staging folders `production-backup` (17 GiB) and `production-profile-archive29`
  (16 GiB).

## Production

All 70 other users' unfinished jobs (69 Pending, 1 Processing) had only ready stages. None
were held, failed or running. Each waited for GPU-host stages. Production's 206 ready
assemblies were all blocked on GPU predictions.

### Predictions waiting as `profiling_required`

Three predictions of the API user `apikey:113` exceeded every envelope:

| Job | Method | Longest substrate SMILES |
| --- | --- | --- |
| `l819iZ7` | KinForm-L | 1,246 characters |
| `g9vCDq3` (2 chunks) | TurNup | 1,354 characters |

The envelopes allow 1,024 characters.

`release1215/extend_envelopes_1215.py` cloned four `*-mol1024` profiles as `*-mol4096`, with
unchanged reservations:

- `gpu54-KinForm-L-predict-kcat`
- `production70-KinForm-L-kcat`
- `gpu16-TurNup-predict-kcat`
- `production70-TurNup-kcat`

The computation does not grow with SMILES length:

- **KinForm-L:** the SMILES transformer always encodes a fixed 220-token window.
- **TurNup:** each reaction becomes a fixed-size difference fingerprint.

Each clone records its reason in `evidence.envelope_extension`. `bind_profiles()` bound all
three stages.

### Other checks

- **Backend errors.** In 72 hours, the backend's only HTTP 503s were 96 on
  `/internal/v2/metrics`, the monitoring scrape. No user request failed.
- **I/O pressure.** "Full" I/O pressure reached 4.7 % (five-minute average) during
  diagnostic scans of the artifact tables. It then fell to 0.1-0.5 % (ten-second average).
