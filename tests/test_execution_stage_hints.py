import threading
from datetime import timedelta

import pytest
from api.execution import control, stage_hints
from api.execution.models import WorkStage
from django.db import close_old_connections, connection, transaction
from django.test.utils import CaptureQueriesContext
from django.utils import timezone
from tests.test_execution import ready_work as ready_work
from tests.test_execution_claim_page import claimed


def blocked(stage):
    return WorkStage.objects.values_list("blocked", flat=True).get(pk=stage.pk)


@pytest.mark.django_db(transaction=True)
def test_hints_follow_dependencies_as_they_finish_reopen_and_change(ready_work):
    host, (consumer, producer) = ready_work
    other = WorkStage.objects.create(
        execution=producer.execution, key="other", kind="predict", profile=producer.profile
    )
    assert not blocked(consumer)
    consumer.dependencies.add(producer, other)
    assert blocked(consumer)
    WorkStage.objects.filter(pk=producer.pk).update(state="completed")
    assert blocked(consumer)  # ``other`` is still unfinished.
    other.state = "completed"
    other.save(update_fields=["state"])
    assert not blocked(consumer)
    # A producer reopened to regenerate a lost output blocks its consumers again.
    producer.state = "recovering"
    producer.save(update_fields=["state"])
    assert blocked(consumer)
    consumer.dependencies.remove(producer)
    assert not blocked(consumer)


@pytest.mark.django_db(transaction=True)
def test_a_stage_reopened_from_cancellation_gets_fresh_hints(ready_work):
    host, (consumer, producer) = ready_work
    WorkStage.objects.filter(pk=consumer.pk).update(state="canceled")
    consumer.dependencies.add(producer)
    assert not blocked(consumer)  # Hints are not kept for finished stages.
    WorkStage.objects.filter(pk=consumer.pk).update(state="ready")
    assert blocked(consumer)


@pytest.mark.django_db(transaction=True)
def test_queue_time_follows_the_oldest_consumer(ready_work):
    host, (older, newer) = ready_work
    older.refresh_from_db()
    assert older.queued_at == older.execution.job.submission_time
    earlier = older.execution.job.submission_time - timedelta(hours=1)
    WorkStage.objects.filter(pk=newer.pk).update(oldest_consumer_at=earlier)
    assert WorkStage.objects.get(pk=newer.pk).queued_at == earlier


@pytest.mark.django_db(transaction=True)
def test_a_stale_instance_does_not_write_back_its_hints(ready_work):
    host, (consumer, producer) = ready_work
    consumer.dependencies.add(producer)
    stale = WorkStage.objects.get(pk=consumer.pk)
    assert stale.blocked
    WorkStage.objects.filter(pk=producer.pk).update(state="completed")
    stale.waiting_reason = "noted"
    stale.save()
    assert not blocked(consumer)
    assert WorkStage.objects.get(pk=consumer.pk).waiting_reason == "noted"


@pytest.mark.django_db(transaction=True)
def test_the_sweep_corrects_a_stage_the_trigger_skipped(ready_work):
    # A trigger never waits for a stage another transaction holds, such as a claim.
    host, (consumer, producer) = ready_work
    consumer.dependencies.add(producer)
    locked, release = threading.Event(), threading.Event()

    def hold():
        close_old_connections()
        try:
            with transaction.atomic():
                WorkStage.objects.select_for_update().get(pk=consumer.pk)
                locked.set()
                release.wait(10)
        finally:
            close_old_connections()

    holder = threading.Thread(target=hold)
    holder.start()
    try:
        assert locked.wait(10)
        WorkStage.objects.filter(pk=producer.pk).update(
            state="completed", completed_at=timezone.now()
        )
        assert blocked(consumer)
    finally:
        release.set()
        holder.join()
    assert stage_hints.refresh_recent() == 1
    assert not blocked(consumer)


@pytest.mark.django_db(transaction=True)
def test_the_full_sweep_walks_every_unfinished_stage(ready_work):
    host, (consumer, producer) = ready_work
    WorkStage.objects.filter(pk=consumer.pk).update(blocked=True, queued_at=None)
    cursor, changed = stage_hints.sweep(None, limit=1)
    total = changed
    while cursor is not None:
        cursor, changed = stage_hints.sweep(cursor, limit=1)
        total += changed
    assert total == 1
    consumer.refresh_from_db()
    assert not consumer.blocked
    assert consumer.queued_at == consumer.execution.job.submission_time


@pytest.mark.django_db(transaction=True)
def test_background_claims_rank_only_each_profiles_head(ready_work, monkeypatch):
    # 8 December: ranking 50,000 runnable background stages took every GPU
    # claim past its 3 s statement limit, and the GPU sat idle.
    host, (first, second) = ready_work
    for stage in (first, second):
        stage.execution.background = True
        stage.execution.save(update_fields=["background"])
    monkeypatch.setattr(control, "QUEUE_HEADS", 1)
    with CaptureQueriesContext(connection) as queries:
        assert claimed(host) == {str(first.pk)}
    ranking = [
        q["sql"]
        for q in queries.captured_queries
        if q["sql"].startswith('SELECT "api_workstage"."id"')
        and "ORDER BY" in q["sql"]
        and "CASE WHEN" in q["sql"]
    ]
    assert ranking
    with connection.cursor() as cursor:
        for sql in ranking:
            # Ranked from stage IDs: starting from the requests probed the
            # stages of every finished cross-job cohort request.
            assert '"api_workstage"."id" IN (' in sql
            cursor.execute(sql.split(" FOR ")[0])
            assert str(second.pk) not in {str(row[0]) for row in cursor.fetchall()}


@pytest.mark.django_db(transaction=True)
def test_a_blocked_head_does_not_hide_runnable_background_work(ready_work, monkeypatch):
    host, (first, second) = ready_work
    for stage in (first, second):
        stage.execution.background = True
        stage.execution.save(update_fields=["background"])
    monkeypatch.setattr(control, "QUEUE_HEADS", 1)
    first.dependencies.add(second)
    assert claimed(host) == {str(second.pk)}


@pytest.mark.django_db(transaction=True)
def test_a_stale_unblocked_hint_still_cannot_start_a_stage_early(ready_work, monkeypatch):
    host, (first, second) = ready_work
    for stage in (first, second):
        stage.execution.background = True
        stage.execution.save(update_fields=["background"])
    first.dependencies.add(second)
    WorkStage.objects.filter(pk=first.pk).update(blocked=False)
    second.execution.paused = True
    second.execution.save(update_fields=["paused"])
    assert claimed(host) == set()
