"""Amortize model startup over measured, bounded protein work.

Scientific artifact identities and consumer paths stay unchanged. Only untouched
producer stages are replaced; molecular batches and active/retried stages retain
all of their original boundaries.
"""

import logging
from collections import defaultdict
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import PurePosixPath

from django.conf import settings
from django.db import connection, transaction
from django.db.models import (
    Exists,
    F,
    Func,
    JSONField,
    OuterRef,
    Prefetch,
    Q,
    TextField,
    Value,
)
from django.db.models.functions import Cast, Coalesce
from django.utils import timezone

from api.execution.control import digest
from api.execution.models import (
    Artifact,
    ArtifactDependency,
    ExecutionAttempt,
    ExecutionOutbox,
    ExecutionSpec,
    ExecutorHost,
    ResourceProfile,
    WorkStage,
)

STEPS = frozenset(
    {
        "prot_t5_mean",
        "eitlem_esm1v",
        "omniesi_esm2",
        "catrange_esmc",
        "turnup_esm1b",
        "catpred_embed",
        "iecata_prot_t5_residues",
        "kinform_t5_residues",
        "kinform_esm2_residues",
        "kinform_esmc_residues",
        "kinform_pseq2sites",
    }
)
INPUT_STEPS = frozenset({"kinform_pseq2sites", "kinform_pool"})
_profile_cursor = 0
# On a GPU shared with other users, an OOM usually means their work took memory after
# admission: five cohort profiles were each suspended by one such OOM, after 200-2,209
# clean runs, and stayed suspended for 2-14 days. Such suspensions lift once no other
# user's GPU compute has been seen for this long.
SHARED_GPU_QUIET = timedelta(minutes=15)
# Mean SM % of processes outside webKinPred's slice (agent telemetry "gpu_external").
SHARED_GPU_EXTERNAL = 1


def merged_payload(stages, profile):
    """Reject differing non-sequence options and every unmeasured shape."""
    payload = deepcopy(stages[0].payload)
    # Recovery bookkeeping differs per lost producer, not per computation. A
    # merged unit is its own origin, so later recovery narrows its own mapping.
    for key in ("recovery_origin", "recovery_group"):
        payload.pop(key, None)
    varying = {
        "seq_id_to_seq",
        "outputs",
        "output_artifacts",
        "shape",
        "admission_wait_started_at",
        "recovery_origin",
        "recovery_group",
        "cohort_source_stages",
    }
    fixed = {k: v for k, v in payload.items() if k not in varying}
    sequences, outputs, paths, shape, inputs = {}, {}, {}, {}, {}
    for stage in stages:
        for dependency in getattr(stage, "cohort_inputs", []):
            if dependency.path in inputs and inputs[dependency.path] != dependency.artifact_id:
                return None
            inputs[dependency.path] = dependency.artifact_id
        if {k: v for k, v in stage.payload.items() if k not in varying} != fixed:
            return None
        for sid, sequence in stage.payload["seq_id_to_seq"].items():
            if sid in sequences and sequences[sid] != sequence:
                return None
            sequences[sid] = sequence
        for output in stage.payload["outputs"]:
            if (output["id"] in outputs and outputs[output["id"]] != output) or (
                output["path"] in paths and paths[output["path"]] != output["id"]
            ):
                return None
            outputs[output["id"]] = output
            paths[output["path"]] = output["id"]
        for key, value in stage.payload["shape"].items():
            shape[key] = max(shape.get(key, 0), value)
    shape["sequences"] = len(sequences)
    if not shape["sequences"] or any(
        shape.get(k, float("inf")) > v for k, v in profile.limits.items()
    ):
        return None
    payload.update(
        seq_id_to_seq=sequences,
        outputs=list(outputs.values()),
        output_artifacts=list(outputs),
        shape=shape,
    )
    return payload


@transaction.atomic
def coalesce(limit=64, *, cross_jobs=None, profile_id=None, batch_limit=4, pending_limit=8):
    """Bounded reconciliation. Empty until measured cohort profiles are enabled."""
    if connection.vendor != "postgresql":
        return []
    with connection.cursor() as cursor:
        cursor.execute(
            "SET LOCAL jit = off; SET LOCAL max_parallel_workers_per_gather = 0; "
            "SET LOCAL work_mem = '16MB'; SET LOCAL statement_timeout = '3000ms'"
        )
        cursor.execute("SELECT pg_try_advisory_xact_lock(%s)", [481726392])
        if not cursor.fetchone()[0]:
            return []
    restore_shared_gpu_suspensions()
    for ident in WorkStage.objects.filter(
        state="ready",
        profile__suspended=True,
        profile__settings__cohort_sources__isnull=False,
    ).values_list("pk", flat=True)[:8]:
        split_cohort(ident)
    fingerprints = set()
    for capabilities in ExecutorHost.objects.filter(
        paused=False,
        reconciled=True,
        heartbeat_at__gte=timezone.now() - timedelta(seconds=10),
    ).values_list("capabilities", flat=True):
        fingerprints.update(capabilities.get("profiles", []))
    profiles = ResourceProfile.objects.filter(
        validated=True,
        suspended=False,
        fingerprint__in=fingerprints,
        settings__cohort_sources__isnull=False,
    )
    if profile_id is not None:
        profiles = profiles.filter(pk=profile_id)
    # Graph rewrites compete with claims and user status on the same database.
    # Keep each pass small and rotate families so one backlog cannot monopolize it.
    global _profile_cursor
    profiles = list(profiles.order_by("pk"))
    if profiles:
        offset = _profile_cursor % len(profiles)
        profiles = profiles[offset:] + profiles[:offset]
        _profile_cursor = (offset + 1) % len(profiles)
    batch_limit = max(1, min(16, batch_limit))
    if cross_jobs is None:
        cross_jobs = getattr(settings, "EXECUTION_CROSS_JOB_PROTEIN_BATCHES", False)
    from api.execution.background import foreground_dependencies

    needed = foreground_dependencies() if cross_jobs else set()
    foreground = set(
        ExecutionSpec.objects.filter(background=False, paused=False)
        .exclude(job__status__in=["Completed", "Failed"])
        .values_list("pk", flat=True)
    )
    pending_limit = max(1, min(32, pending_limit))
    created = []
    for profile in profiles:
        gpu = (
            profile.stage_kind == "embedding"
            and profile.resources.get("vram")
            and profile.settings.get("step") in STEPS
        )
        pooling = (
            profile.stage_kind == "predict"
            and profile.method == "KinForm-pool"
            and not profile.resources.get("vram")
            and profile.settings.get("step") == "kinform_pool"
        )
        if not (gpu or pooling):
            continue
        # A small per-profile buffer amortizes model startup without continuously
        # rewriting the distant backlog. Read IDs only and stop at the ceiling.
        pending = len(
            list(
                WorkStage.objects.filter(
                    profile=profile, state__in=["ready", "running"], execution__paused=False
                )
                .exclude(execution__job__status__in=["Completed", "Failed"])
                .values_list("pk", flat=True)[:pending_limit]
            )
        )
        background_slots = pending_limit - pending
        if not background_slots and not foreground and not needed:
            continue
        sources = ResourceProfile.objects.filter(
            fingerprint__in=profile.settings["cohort_sources"],
            validated=True,
            suspended=False,
            stage_kind=profile.stage_kind,
            method=profile.method,
            image__in=[profile.image, profile.settings.get("cohort_parent_image", profile.image)],
            settings__model_identity=profile.settings.get("model_identity"),
            settings__step=profile.settings.get("step"),
        )
        blocked = WorkStage.dependencies.through.objects.filter(
            from_workstage_id=OuterRef("pk")
        ).exclude(to_workstage__state="completed")
        attempts = ExecutionAttempt.objects.filter(stage_id=OuterRef("pk"))
        query = (
            WorkStage.objects.select_for_update(skip_locked=True, of=("self",))
            .filter(
                # Recovery copies its lost producer's profile, which may be this
                # enlarged one; each copy holds only the few sequences it lost.
                Q(profile__in=sources) | Q(profile=profile, key__startswith="restore-batch:"),
                state="ready",
                execution__paused=False,
                execution__job__status__in=["Pending", "Processing"],
                available_at__lte=timezone.now(),
                failures=0,
                target__in=profile.settings.get("targets", []),
            )
            .annotate(
                tried=Exists(attempts),
                has_blocked_dependency=Exists(blocked),
                has_inputs=Exists(ArtifactDependency.objects.filter(stage_id=OuterRef("pk"))),
            )
            .filter(tried=False, has_blocked_dependency=False)
            .order_by(
                "execution__background",
                "-execution__priority",
                Coalesce(
                    "oldest_consumer_at", "execution__job__submission_time", "execution__created_at"
                ),
                "created_at",
            )
        )
        if profile.settings.get("step") not in INPUT_STEPS:
            query = query.filter(has_inputs=False)
        if not background_slots:
            # Urgent/normal requests may still amortize their own work, including
            # prerequisites owned by the bulk class. Original stages stay eligible.
            query = query.filter(Q(execution_id__in=foreground) | Q(pk__in=needed))
        # Lock/rank IDs before fetching manifests. Sorting all queued payloads
        # can spill gigabytes of immutable JSON for a sixteen-row planning pass.
        ids = list(query.values_list("pk", flat=True)[: max(2, min(limit, 512))])
        selected_rows = {
            stage.pk: stage
            for stage in WorkStage.objects.filter(pk__in=ids).prefetch_related(
                Prefetch(
                    "artifacts",
                    queryset=ArtifactDependency.objects.only("artifact_id", "path", "stage_id"),
                    to_attr="cohort_inputs",
                )
            )
        }
        candidates = [
            selected_rows[ident]
            for ident in ids
            if not selected_rows[ident].payload.get("do_not_coalesce")
        ]

        executions = {}
        if cross_jobs and gpu and profile.settings.get("step") not in INPUT_STEPS:
            executions = {
                e.pk: e
                for e in ExecutionSpec.objects.filter(pk__in={s.execution_id for s in candidates})
                .select_related("job")
                .only(
                    "id",
                    "job",
                    "background",
                    "priority",
                    "created_at",
                    "policy_version",
                    "checksum",
                    "input_checksum",
                    "job__submission_time",
                )
            }

        groups = defaultdict(list)
        for stage in candidates:
            if stage.payload.get("seq_id_to_seq") and stage.payload.get("outputs"):
                # Longer work must keep its original measured profile. It is
                # not a separator between otherwise compatible short stages;
                # skipping it lets those stages fill the validated larger unit.
                shape = stage.payload.get("shape", {})
                if any(shape.get(k, float("inf")) > v for k, v in profile.limits.items()):
                    continue
                execution = executions.get(stage.execution_id)
                if execution and execution.background and stage.pk not in needed:
                    stage.cohort_execution = execution
                    key = (
                        "shared",
                        stage.target,
                        stage.profile_id,
                        execution.policy_version,
                        max(stage.priority, execution.priority),
                    )
                else:
                    key = (stage.execution_id, stage.target, stage.profile_id)
                groups[key].append(stage)
        for group in groups.values():
            background = all(s.execution_id not in foreground and s.pk not in needed for s in group)
            if background and not background_slots:
                continue
            before = len(created)
            ceiling = min(batch_limit, before + background_slots) if background else batch_limit
            selected = []
            for stage in group:
                trial = selected + [stage]
                if merged_payload(trial, profile) is None:
                    if len(selected) > 1:
                        ident = replace(selected, profile)
                        if ident:
                            created.append(ident)
                        if len(created) >= batch_limit:
                            return created
                        if len(created) >= ceiling:
                            break
                    selected = [stage] if merged_payload([stage], profile) else []
                else:
                    selected = trial
            if len(created) < ceiling and len(selected) > 1:
                ident = replace(selected, profile)
                if ident:
                    created.append(ident)
                if len(created) >= batch_limit:
                    return created
            if background:
                background_slots -= len(created) - before
    return [ident for ident in created if ident]


def replace(stages, profile):
    """Called with all source row locks; canceled rows cannot subsequently claim."""
    ids = [stage.pk for stage in stages]
    payload = merged_payload(stages, profile)
    artifacts = list(
        Artifact.objects.select_for_update()
        .filter(pk__in=payload["output_artifacts"])
        .order_by("pk")
    )
    if len(artifacts) != len(payload["output_artifacts"]) or any(
        a.producer_id not in ids for a in artifacts
    ):
        logging.getLogger(__name__).warning(
            "Protein cohort producer changed; retaining original stages",
            extra={"profile": profile.pk},
        )
        return None
    payload["cohort_source_stages"] = list(map(str, ids))
    execution_id = stages[0].execution_id
    priority = max(s.priority for s in stages)
    oldest = min((s.oldest_consumer_at for s in stages if s.oldest_consumer_at), default=None)
    if len({s.execution_id for s in stages}) > 1:
        owners = {
            s.execution_id: getattr(s, "cohort_execution", None) or s.execution for s in stages
        }
        if not all(e.background for e in owners.values()):
            raise ValueError("Cross-job batches may contain only background protein work")
        priority = max(max(s.priority, owners[s.execution_id].priority) for s in stages)
        recipe = {
            "model_versions": {stages[0].method: deepcopy(profile.settings["model_identity"])},
            "targets": [stages[0].target],
            "methods": {stages[0].target: stages[0].method},
            "shared_protein_batch": {
                "source_requests": [
                    {"id": e.pk, "checksum": e.checksum, "input_checksum": e.input_checksum}
                    for e in sorted(owners.values(), key=lambda e: e.pk)
                ],
            },
        }
        execution = ExecutionSpec.objects.create(
            specification=recipe,
            checksum=digest(recipe),
            input_checksum=digest(payload["seq_id_to_seq"]),
            background=True,
            paused=False,
            policy_version=next(iter(owners.values())).policy_version,
        )
        execution_id = execution.pk
        oldest = min(
            s.oldest_consumer_at or owners[s.execution_id].job.submission_time for s in stages
        )
    # A split cohort's units can merge again once its profile is restored, and the
    # canceled cohort keeps its key: on 26 November 2026 reusing it raised
    # execution_stage_key violations that restarted the controller seven times.
    base = key = "cohort:" + digest(sorted(map(str, ids)))
    generation = 1
    while WorkStage.objects.filter(execution_id=execution_id, key=key).exists():
        generation += 1
        key = f"{base}:{generation}"
    stage = WorkStage.objects.create(
        execution_id=execution_id,
        key=key,
        kind=stages[0].kind,
        method=stages[0].method,
        target=stages[0].target,
        profile=profile,
        payload=payload,
        priority=priority,
        oldest_consumer_at=oldest,
        created_at=min(s.created_at for s in stages),
    )
    inputs = {
        dependency.path: dependency.artifact_id
        for source in stages
        for dependency in getattr(source, "cohort_inputs", [])
    }
    ArtifactDependency.objects.bulk_create(
        [
            ArtifactDependency(stage=stage, artifact_id=ident, path=path)
            for path, ident in inputs.items()
        ]
    )
    edge = WorkStage.dependencies.through
    # Completed prerequisite links are retained for provenance and diagnostics.
    dependencies = set(
        edge.objects.filter(from_workstage_id__in=ids).values_list("to_workstage_id", flat=True)
    )
    stage.dependencies.add(*dependencies)
    consumers = set(
        edge.objects.filter(to_workstage_id__in=ids).values_list("from_workstage_id", flat=True)
    )
    edge.objects.bulk_create(
        [edge(from_workstage_id=consumer, to_workstage_id=stage.pk) for consumer in consumers],
        ignore_conflicts=True,
    )
    edge.objects.filter(to_workstage_id__in=ids).delete()
    Artifact.objects.filter(pk__in=payload["output_artifacts"], producer_id__in=ids).update(
        producer=stage
    )
    WorkStage.objects.filter(pk__in=ids, state="ready").update(
        state="canceled", waiting_reason="coalesced"
    )
    return str(stage.pk)


def shared_gpu_quiet(now=None):
    """True when every live GPU host reports no other user's GPU compute."""
    now = now or timezone.now()
    telemetry = [
        t
        for t in ExecutorHost.objects.filter(
            paused=False, heartbeat_at__gte=now - timedelta(seconds=60)
        ).values_list("telemetry", flat=True)
        if t.get("gpu_uuid")
    ]
    # gpu_external is present only while the host's pmon sampler is current.
    return bool(telemetry) and all(
        t.get("gpu_external", SHARED_GPU_EXTERNAL) < SHARED_GPU_EXTERNAL for t in telemetry
    )


@transaction.atomic
def restore_shared_gpu_suspensions(now=None):
    """Lift cohort suspensions caused by other users' GPU work once that work is gone.

    The quiet period is kept on the profile, so a brief pause in their work (between
    training epochs, say) does not lift it; any external compute restarts the period.
    """
    now = now or timezone.now()
    profiles = list(
        ResourceProfile.objects.select_for_update(skip_locked=True).filter(
            suspended=True, evidence__has_key="shared_gpu_suspension"
        )
    )
    if not profiles:
        return []
    quiet = shared_gpu_quiet(now)
    restored = []
    for profile in profiles:
        record = profile.evidence["shared_gpu_suspension"]
        since = record.get("quiet_since")
        if not quiet:
            if since:
                record["quiet_since"] = None
                profile.save(update_fields=["evidence"])
            continue
        if not since:
            record["quiet_since"] = now.isoformat()
            profile.save(update_fields=["evidence"])
            continue
        if now - datetime.fromisoformat(since) < SHARED_GPU_QUIET:
            continue
        profile.suspended = False
        del profile.evidence["shared_gpu_suspension"]
        profile.evidence.setdefault("restorations", []).append(
            {
                "at": now.isoformat(),
                "reason": "automatic: no other GPU compute for "
                f"{int(SHARED_GPU_QUIET.total_seconds() // 60)} minutes",
                "suspension": record,
            }
        )
        profile.save(update_fields=["suspended", "evidence"])
        ExecutionOutbox.objects.get_or_create(
            key=f"reopen-cohort:{profile.pk}:{now.isoformat()}",
            defaults={"event": {"reopen_cohort_pieces": profile.pk}},
        )
        restored.append(profile.pk)
        logging.getLogger(__name__).warning(
            "Cohort profile restored after shared-GPU OOM",
            extra={"event": "execution.cohort_restored", "profile_id": profile.pk},
        )
    return restored


def reopen_cohort_pieces(profile_id, batch=500):
    """Let a restored cohort profile merge the untried units its OOM split apart.

    Splitting marks every unit do_not_coalesce so a suspended profile is not refilled;
    units that were tried or failed keep the mark. Runs outside the cohort pass, in
    small transactions, because a split can reopen thousands of units.
    """
    profile = ResourceProfile.objects.filter(pk=profile_id, suspended=False).first()
    if profile is None:
        return 0
    sources = list(
        ResourceProfile.objects.filter(
            fingerprint__in=profile.settings.get("cohort_sources", [])
        ).values_list("pk", flat=True)
    )
    reopened = 0
    while True:
        with transaction.atomic():
            ids = list(
                WorkStage.objects.select_for_update(skip_locked=True)
                .filter(
                    profile_id__in=sources,
                    state="ready",
                    failures=0,
                    payload__do_not_coalesce=True,
                )
                .annotate(tried=Exists(ExecutionAttempt.objects.filter(stage_id=OuterRef("pk"))))
                .filter(tried=False)
                .values_list("pk", flat=True)[:batch]
            )
            if not ids:
                return reopened
            WorkStage.objects.filter(pk__in=ids).update(
                payload=Func(
                    F("payload"),
                    Cast(Value("do_not_coalesce"), TextField()),
                    arg_joiner=" - ",
                    template="(%(expressions)s)",
                    output_field=JSONField(),
                )
            )
            reopened += len(ids)


def split_cohort(ident):
    """Undo an enlarged unit after a confirmed OOM; retain committed checkpoints."""
    from api.execution.planning import graph_transaction
    from api.execution.resources import LIVE_STATES

    @graph_transaction
    def split():
        stage = (
            WorkStage.objects.select_for_update(of=("self",))
            .select_related("profile")
            .get(pk=ident)
        )
        if stage.state == "canceled":
            return False
        allowed = stage.state == "recovering" or (
            stage.state == "ready" and stage.profile.suspended
        )
        if not allowed or stage.attempts.filter(state__in=LIVE_STATES).exists():
            raise ValueError("Cohort must be stopped before splitting")
        ids = stage.payload["cohort_source_stages"]
        sources = list(WorkStage.objects.select_for_update().filter(pk__in=ids).order_by("pk"))
        if len(sources) != len(ids) or any(
            s.execution_id != stage.execution_id or s.state != "canceled" or s.attempts.exists()
            for s in sources
        ):
            # Recovery may be owned by a newer job after the original job
            # completed. Create small units in that job; never reopen historical
            # jobs or move their stopped attempts.
            parent = ResourceProfile.objects.filter(
                fingerprint__in=stage.profile.settings.get(
                    "cohort_sources", [s.profile.fingerprint for s in sources if s.profile_id]
                ),
                validated=True,
                stage_kind=stage.kind,
                method=stage.method,
                image=stage.profile.image,
                settings__model_identity=stage.profile.settings.get("model_identity"),
            ).first()
            if parent is None:
                stage.state = "held"
                stage.waiting_reason = "profiling_required"
                stage.save(update_fields=["state", "waiting_reason"])
                return False
            alternatives = ResourceProfile.objects.filter(
                fingerprint__in=stage.profile.settings.get("cohort_sources", []),
                validated=True,
                stage_kind=stage.kind,
                method=stage.method,
                settings__model_identity=stage.profile.settings.get("model_identity"),
            )
            parent = next(
                (
                    p
                    for p in alternatives
                    if all(
                        stage.payload["shape"].get(k, float("inf")) <= v
                        for k, v in p.limits.items()
                        if k != "sequences"
                    )
                ),
                parent,
            )
            mapping = list(stage.payload["seq_id_to_seq"].items())
            width = max(
                1, min(16, parent.limits["sequences"], stage.payload.get("split_width", 16))
            )
            sources = []
            if stage.payload.get("step") == "kinform_pseq2sites":
                partitions = []
                for output in stage.payload["outputs"]:
                    members = output["identity"]["context"]["sequences"]
                    if (
                        not members
                        or len(members) > width
                        or len(set(members)) != len(members)
                        or not set(members) <= dict(mapping).keys()
                    ):
                        raise ValueError(
                            "Binding partition cannot fit its original measured profile"
                        )
                    partitions.append(({sid: dict(mapping)[sid] for sid in members}, [output]))
            else:
                partitions = []
                for offset in range(0, len(mapping), width):
                    subset = dict(mapping[offset : offset + width])
                    outputs = [
                        o
                        for o in stage.payload["outputs"]
                        if PurePosixPath(o["path"]).stem in subset
                    ]
                    partitions.append((subset, outputs))
            for ordinal, (subset, outputs) in enumerate(partitions):
                payload = deepcopy(stage.payload)
                for key in (
                    "cohort_source_stages",
                    "recovery_origin",
                    "recovery_group",
                    "admission_wait_started_at",
                ):
                    payload.pop(key, None)
                payload.update(
                    seq_id_to_seq=subset,
                    outputs=outputs,
                    output_artifacts=[o["id"] for o in outputs],
                    shape={
                        **payload["shape"],
                        "sequences": len(subset),
                        "max_length": max(map(len, subset.values())),
                    },
                )
                source = WorkStage.objects.create(
                    execution_id=stage.execution_id,
                    key=f"split:{stage.pk}:{ordinal}",
                    kind=stage.kind,
                    method=stage.method,
                    target=stage.target,
                    profile=parent,
                    payload=payload,
                    created_at=stage.created_at,
                    oldest_consumer_at=stage.oldest_consumer_at,
                )
                source.dependencies.add(*stage.dependencies.all())
                from api.execution.planning import attach

                for dependency in stage.artifacts.select_related("artifact"):
                    sid = PurePosixPath(dependency.path).stem
                    if sid not in stage.payload["seq_id_to_seq"] or sid in subset:
                        attach(source, dependency.artifact, dependency.path)
                sources.append(source)
            if {a for source in sources for a in source.payload["output_artifacts"]} != set(
                stage.payload["output_artifacts"]
            ):
                raise ValueError("Protein split cannot preserve output identities")
        for source in sources:
            Artifact.objects.filter(
                pk__in=source.payload["output_artifacts"], producer=stage
            ).update(producer=source)
            source.state = "ready"
            source.waiting_reason = "retrying"
            source.available_at = stage.available_at
            source.priority = max(source.priority, stage.priority)
            source.payload["do_not_coalesce"] = True
            source.save(
                update_fields=["state", "waiting_reason", "available_at", "priority", "payload"]
            )
        edge = WorkStage.dependencies.through
        consumers = list(stage.dependants.all())
        source_ids = {s.pk for s in sources}
        for consumer in consumers:
            required = set(
                consumer.artifacts.filter(artifact__producer_id__in=source_ids).values_list(
                    "artifact__producer_id", flat=True
                )
            )
            consumer.dependencies.add(*(required or source_ids))
        edge.objects.filter(to_workstage_id=stage.pk).delete()
        stage.state = "canceled"
        stage.waiting_reason = "cohort_split"
        stage.save(update_fields=["state", "waiting_reason"])
        from api.execution.progress import request_refresh

        # Large requests project progress from the outbox, outside this graph
        # transaction: recomputing a 40,130-row request here took 2-3 s, so every
        # cohort pass hit its statement limit and rolled back all splits and merges.
        request_refresh(stage.execution)
        return True

    return split()
