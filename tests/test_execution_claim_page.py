import pytest
from api.execution import control
from api.execution.models import ResourceProfile, WorkStage
from api.execution.resources import GIB
from django.db import connection
from django.test import override_settings
from django.test.utils import CaptureQueriesContext
from tests.test_execution import ready_work as ready_work


def claimed(host):
    with override_settings(EXECUTION_V2_ENABLED=True):
        return {attempt["stage_id"] for attempt in control.claim_batch(host.pk, 8)}


@pytest.mark.django_db(transaction=True)
def test_another_hosts_profile_for_a_different_target_stays_off_the_page(ready_work):
    # 4 December: production advertised OmniESI Km predictions only, yet the GPU
    # host's kcat predictions of the same model filled its page. Each was
    # fetched and rejected for its target, and the claims outlasted the agent.
    host, (older, km) = ready_work
    identity = {"model": "same"}
    local = km.profile
    local.method, local.settings = "M", {"targets": ["Km"], "model_identity": identity}
    local.save()
    peer = ResourceProfile.objects.create(
        id="peer-kcat",
        fingerprint="k" * 64,
        image=local.image,
        stage_kind="predict",
        method="M",
        resources=local.resources,
        settings={"targets": ["kcat"], "model_identity": identity},
        validated=True,
    )
    older.method, older.target, older.profile = "M", "kcat", peer
    older.save()
    for i in range(5):
        WorkStage.objects.create(
            execution=older.execution, key=f"kcat-{i}", kind="predict", method="M", profile=peer
        )
    km.method, km.target = "M", "Km"
    km.save()

    with CaptureQueriesContext(connection) as queries:
        assert claimed(host) == {str(km.pk)}
    fetched = [
        q["sql"]
        for q in queries.captured_queries
        if q["sql"].startswith("SELECT") and 'WHERE "api_workstage"."id" =' in q["sql"]
    ]
    # The Km stage, and the oldest stage the page always keeps for its class.
    assert len(fetched) == 2


@pytest.mark.django_db(transaction=True)
def test_a_profile_for_the_same_target_still_backfills_another_hosts_stages(ready_work):
    host, (older, newer) = ready_work
    identity = {"model": "same"}
    local = newer.profile
    local.method, local.settings = "M", {"targets": ["kcat"], "model_identity": identity}
    local.save()
    peer = ResourceProfile.objects.create(
        id="peer-kcat",
        fingerprint="k" * 64,
        image=local.image,
        stage_kind="predict",
        method="M",
        resources=local.resources,
        settings={"targets": ["kcat"], "model_identity": identity},
        validated=True,
    )
    older.method, older.target, older.profile = "M", "kcat", peer
    older.save()
    newer.execution.paused = True
    newer.execution.save(update_fields=["paused"])
    assert claimed(host) == {str(older.pk)}


@pytest.mark.django_db(transaction=True)
def test_a_claim_that_admitted_nothing_stops_before_the_agent_gives_up(ready_work, monkeypatch):
    host, (blocked, fitting) = ready_work
    big = ResourceProfile.objects.create(
        id="big",
        fingerprint="b" * 64,
        image=fitting.profile.image,
        stage_kind="predict",
        resources={"ram": 100 * GIB, "cpu": 2, "disk": GIB},
        validated=True,
    )
    host.capabilities["profiles"].append(big.fingerprint)
    host.save()
    blocked.profile = big
    blocked.save()
    # The oldest stage is examined first and cannot be admitted.
    assert claimed(host) == {str(fitting.pk)}
    from api.execution.models import ExecutionAttempt

    ExecutionAttempt.objects.all().delete()
    fitting.state = "ready"
    fitting.save(update_fields=["state"])
    monkeypatch.setattr(control, "CLAIM_SCAN_SECONDS", 0)
    assert claimed(host) == set()


@pytest.mark.django_db(transaction=True)
def test_foreground_demand_keeps_background_stages_out_of_the_ranking(ready_work):
    # 7 December: with 158,000 ready background stages, ranking them (and
    # proving each one's dependencies complete) took the GPU host's candidate
    # query 6.6 s against the claim's 3 s statement limit. Every GPU claim
    # failed while other users' GPU work waited, although the scan skips
    # background stages whenever foreground demand exists.
    host, (bulk, normal) = ready_work
    bulk.execution.background = True
    bulk.execution.save(update_fields=["background"])

    with CaptureQueriesContext(connection) as queries:
        assert claimed(host) == {str(normal.pk)}
    ranking = [
        q["sql"]
        for q in queries.captured_queries
        if q["sql"].startswith('SELECT "api_workstage"."id"')
        and "ORDER BY" in q["sql"]
        and "CASE WHEN" in q["sql"]
    ]
    # The oldest stage of each allocation class and the candidate page.
    assert len(ranking) == 3
    bulk.refresh_from_db()
    assert bulk.state == "ready"
    with connection.cursor() as cursor:
        for sql in ranking:
            cursor.execute(sql.split(" FOR ")[0])
            assert str(bulk.pk) not in {str(row[0]) for row in cursor.fetchall()}


@pytest.mark.django_db(transaction=True)
def test_background_work_is_ranked_when_no_foreground_work_waits(ready_work):
    host, (bulk, normal) = ready_work
    bulk.execution.background = True
    bulk.execution.save(update_fields=["background"])
    normal.state = "completed"
    normal.save(update_fields=["state"])
    assert claimed(host) == {str(bulk.pk)}
