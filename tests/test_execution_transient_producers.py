import pytest
from api.execution import control
from api.execution.models import (
    Artifact,
    ArtifactDependency,
    ArtifactLocation,
    ExecutionAttempt,
    ResourceProfile,
)
from api.execution.resources import GIB
from django.test import override_settings
from tests.test_execution import ready_work as ready_work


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
    matrix = Artifact.objects.create(
        id="m" * 64, identity={}, checksum="c" * 64, size=64 * 1024**2, retention="transient"
    )
    ArtifactLocation.objects.create(artifact=matrix, host=host, ready=True)
    ArtifactDependency.objects.create(stage=consumer, artifact=matrix, path="matrix.npy")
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


@pytest.mark.django_db(transaction=True)
def test_near_the_disk_floor_producers_of_transient_matrices_yield_to_their_consumers(
    ready_work,
):
    # 10 GiB above the floor: room for the prediction, not for more matrices.
    host, producer, consumer = producer_and_consumer(ready_work, disk_free=20 * GIB)
    assert claimed(host) == {str(consumer.pk)}
    producer.refresh_from_db()
    assert producer.state == "ready" and producer.waiting_reason == "waiting_consumers"


@pytest.mark.django_db(transaction=True)
def test_producers_run_near_the_floor_when_no_consumer_can_drain_it(ready_work):
    host, producer, consumer = producer_and_consumer(ready_work, disk_free=20 * GIB)
    # The prediction still needs this producer's output: holding the producer
    # back would free nothing and leave both waiting.
    consumer.dependencies.add(producer)
    assert claimed(host) == {str(producer.pk)}
    assert not ExecutionAttempt.objects.filter(stage=consumer).exists()


@pytest.mark.django_db(transaction=True)
def test_producers_and_consumers_share_ample_disk(ready_work):
    host, producer, consumer = producer_and_consumer(ready_work, disk_free=40 * GIB)
    assert claimed(host) == {str(producer.pk), str(consumer.pk)}


@pytest.mark.django_db(transaction=True)
def test_producers_of_permanent_vectors_keep_the_ordinary_floor(ready_work):
    host, producer, consumer = producer_and_consumer(ready_work, disk_free=20 * GIB)
    Artifact.objects.filter(producer=producer).update(retention="permanent")
    assert claimed(host) == {str(producer.pk), str(consumer.pk)}


@pytest.mark.django_db(transaction=True)
def test_a_slow_consumer_probe_admits_the_producer_and_keeps_the_claim_usable(
    ready_work, monkeypatch
):
    from django.db import connection
    from django.db.models import QuerySet

    host, producer, consumer = producer_and_consumer(ready_work, disk_free=20 * GIB)
    exists = QuerySet.exists

    def slow(queryset):
        if queryset.model.__name__ == "WorkStage" and "transient" in str(queryset.query):
            with connection.cursor() as cursor:
                cursor.execute("SELECT pg_sleep(0.2)")
        return exists(queryset)

    monkeypatch.setattr(QuerySet, "exists", slow)
    monkeypatch.setattr(control, "CONSUMER_PROBE_TIMEOUT", "50ms")
    assert claimed(host) == {str(producer.pk), str(consumer.pk)}


@pytest.mark.django_db(transaction=True)
def test_the_consumer_probe_restores_the_claim_statement_limit(ready_work, monkeypatch):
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
