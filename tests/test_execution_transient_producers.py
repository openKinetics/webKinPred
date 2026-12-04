from datetime import timedelta

import pytest
from api.execution import control
from api.execution.models import (
    Artifact,
    ArtifactDependency,
    ArtifactLocation,
    ExecutionAttempt,
    ResourceProfile,
    WorkStage,
)
from api.execution.resources import GIB
from django.test import override_settings
from django.utils import timezone
from tests.test_execution import ready_work as ready_work


@pytest.fixture(autouse=True)
def fresh_method_knowledge():
    control._transient_methods_cache.clear()
    yield
    control._transient_methods_cache.clear()


def producer_and_consumer(ready_work, *, disk_free):
    """A residue-matrix producer (GPU) and a ready prediction reading such matrices."""
    host, (producer, consumer) = ready_work
    encoder = ResourceProfile.objects.create(
        id="encoder",
        fingerprint="e" * 64,
        image=producer.profile.image,
        stage_kind="embedding",
        method="OmniESI",
        resources={"cpu": 1, "ram": GIB, "disk": GIB, "vram": 3 * GIB},
        validated=True,
    )
    producer.kind, producer.method, producer.profile = "embedding", "OmniESI", encoder
    producer.save()
    consumer.method = "OmniESI"
    consumer.save()
    consumer.profile.method = "OmniESI"
    consumer.profile.save()
    Artifact.objects.create(
        id="p" * 64, identity={}, checksum="", size=0, producer=producer, retention="transient"
    )
    # The consumer's matrix came from an earlier, finished cohort of the same profile.
    earlier = WorkStage.objects.create(
        execution=consumer.execution,
        key="earlier-cohort",
        kind="embedding",
        method="OmniESI",
        profile=encoder,
        state="completed",
        completed_at=timezone.now(),
    )
    request = Artifact.objects.create(
        id="r" * 64, identity={}, checksum="d" * 64, size=1024, retention="permanent"
    )
    matrix = Artifact.objects.create(
        id="m" * 64,
        identity={},
        checksum="c" * 64,
        size=64 * 1024**2,
        retention="transient",
        producer=earlier,
    )
    for artifact, path in ((request, "input.csv"), (matrix, "matrix.pt")):
        ArtifactLocation.objects.create(artifact=artifact, host=host, ready=True)
        ArtifactDependency.objects.create(stage=consumer, artifact=artifact, path=path)
    host.budgets["disk_headroom"] = 10 * GIB
    host.budgets["gpu_slots"] = 2
    host.telemetry.update(
        disk_free=disk_free, gpu_uuid="gpu", vram_total=20 * GIB, vram_free=18 * GIB
    )
    host.capabilities["profiles"].append(encoder.fingerprint)
    host.save()
    return host, producer, consumer


def claimed(host):
    with override_settings(EXECUTION_V2_ENABLED=True):
        return {attempt["stage_id"] for attempt in control.claim_batch(host.pk, 8)}


def held(stage):
    stage.refresh_from_db()
    return stage.state == "ready" and stage.waiting_reason == "waiting_consumers"


@pytest.mark.django_db(transaction=True)
def test_near_the_disk_floor_producers_of_transient_matrices_yield_to_their_consumers(
    ready_work,
):
    # 10 GiB above the floor: room for the prediction, not for more matrices.
    host, producer, consumer = producer_and_consumer(ready_work, disk_free=20 * GIB)
    assert claimed(host) == {str(consumer.pk)}
    assert held(producer)


@pytest.mark.django_db(transaction=True)
def test_near_the_floor_other_work_leaves_the_room_to_drains_too(ready_work):
    # Producers of small permanent vectors took each freed gigabyte first.
    host, producer, consumer = producer_and_consumer(ready_work, disk_free=20 * GIB)
    Artifact.objects.filter(producer=producer).update(retention="permanent")
    assert claimed(host) == {str(consumer.pk)}
    assert held(producer)


@pytest.mark.django_db(transaction=True)
def test_work_runs_near_the_floor_when_no_consumer_can_drain_it(ready_work):
    host, producer, consumer = producer_and_consumer(ready_work, disk_free=20 * GIB)
    # The prediction still needs this producer's output: holding the producer
    # back would free nothing and leave both waiting.
    consumer.dependencies.add(producer)
    assert claimed(host) == {str(producer.pk)}
    assert not ExecutionAttempt.objects.filter(stage=consumer).exists()


@pytest.mark.django_db(transaction=True)
def test_no_hold_for_a_drain_that_would_not_fit_even_on_an_idle_host(ready_work):
    host, producer, consumer = producer_and_consumer(ready_work, disk_free=20 * GIB)
    consumer.profile.resources = {**consumer.profile.resources, "disk": 12 * GIB}
    consumer.profile.save()
    assert claimed(host) == {str(producer.pk)}
    assert not ExecutionAttempt.objects.filter(stage=consumer).exists()


@pytest.mark.django_db(transaction=True)
def test_methods_are_judged_by_recent_producers_not_by_old_stages(ready_work):
    # Older stages can predate the retention policy; only producers that ran
    # in the last day or are ready now show what a method writes today.
    host, producer, consumer = producer_and_consumer(ready_work, disk_free=20 * GIB)
    Artifact.objects.filter(producer=producer).update(retention="permanent")
    WorkStage.objects.filter(key="earlier-cohort").update(
        completed_at=timezone.now() - timedelta(days=2)
    )
    assert claimed(host) == {str(producer.pk), str(consumer.pk)}


@pytest.mark.django_db(transaction=True)
def test_priority_requests_are_never_held_for_the_drains(ready_work):
    host, producer, consumer = producer_and_consumer(ready_work, disk_free=20 * GIB)
    producer.execution.priority = 1
    producer.execution.save(update_fields=["priority"])
    assert claimed(host) == {str(producer.pk), str(consumer.pk)}


@pytest.mark.django_db(transaction=True)
def test_producers_and_consumers_share_ample_disk(ready_work):
    host, producer, consumer = producer_and_consumer(ready_work, disk_free=40 * GIB)
    assert claimed(host) == {str(producer.pk), str(consumer.pk)}


@pytest.mark.django_db(transaction=True)
def test_a_slow_drain_probe_admits_work_as_before_and_keeps_the_claim_usable(
    ready_work, monkeypatch
):
    from django.db import connection
    from django.db.models import QuerySet

    host, producer, consumer = producer_and_consumer(ready_work, disk_free=20 * GIB)
    exists = QuerySet.exists

    def slow(queryset):
        if queryset.model is WorkStage and "transient" in str(queryset.query):
            with connection.cursor() as cursor:
                cursor.execute("SELECT pg_sleep(0.2)")
        return exists(queryset)

    monkeypatch.setattr(QuerySet, "exists", slow)
    monkeypatch.setattr(control, "DRAIN_PROBE_TIMEOUT", "50ms")
    assert claimed(host) == {str(producer.pk), str(consumer.pk)}


@pytest.mark.django_db(transaction=True)
def test_the_drain_probe_restores_the_claim_statement_limit(ready_work, monkeypatch):
    from django.db import connection

    host, producer, consumer = producer_and_consumer(ready_work, disk_free=20 * GIB)
    serialize, limits = control.serialize_attempt, []

    def recording(attempt):
        with connection.cursor() as cursor:
            cursor.execute("SELECT current_setting('statement_timeout')")
            limits.append(cursor.fetchone()[0])
        return serialize(attempt)

    monkeypatch.setattr(control, "serialize_attempt", recording)
    assert claimed(host) == {str(consumer.pk)}
    assert limits == ["3s"]
