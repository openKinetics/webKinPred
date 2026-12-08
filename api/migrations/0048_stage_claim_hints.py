from django.db import migrations, models

# Claims ranked every ready stage and proved each one's dependencies. On 7-8
# December 2026, with 158,000 ready background stages of one API user, the GPU
# host's claim query took 4.7-6.6 s against its 3 s statement limit, and the GPU
# sat idle while 50,000 of those stages could run. These hints let a claim read
# only each profile's head of runnable background work, in queue order.
#
# ``blocked`` and ``queued_at`` are maintained here, in the database, because
# stages and dependency links change in many places (planning, cohorts,
# recovery, completion, bulk updates). A trigger that cannot lock a stage skips
# it; the controller's sweep (api.execution.stage_hints) corrects those.

FUNCTIONS = r"""
CREATE OR REPLACE FUNCTION api_workstage_refresh_hints(ids uuid[]) RETURNS integer
LANGUAGE plpgsql AS $$
DECLARE
    changed uuid[];
    updated integer;
BEGIN
    -- Find what differs without locking: most refreshes change nothing.
    SELECT array_agg(w.id) INTO changed
    FROM api_workstage w
    JOIN api_executionspec e ON e.id = w.execution_id
    LEFT JOIN api_job j ON j.job_id = e.job_id
    WHERE w.id = ANY(ids)
      AND w.state NOT IN ('completed', 'canceled')
      AND (
        w.blocked IS DISTINCT FROM EXISTS (
            SELECT 1 FROM api_workstage_dependencies d
            JOIN api_workstage t ON t.id = d.to_workstage_id
            WHERE d.from_workstage_id = w.id AND t.state <> 'completed'
        )
        OR w.queued_at
           IS DISTINCT FROM COALESCE(w.oldest_consumer_at, j.submission_time, e.created_at)
      );
    IF changed IS NULL THEN
        RETURN 0;
    END IF;
    -- Never wait for a claim or another completion holding a stage: the sweep
    -- corrects what is skipped here.
    UPDATE api_workstage s
    SET blocked = f.blocked, queued_at = f.queued_at
    FROM (
        SELECT w.id,
               EXISTS (
                   SELECT 1 FROM api_workstage_dependencies d
                   JOIN api_workstage t ON t.id = d.to_workstage_id
                   WHERE d.from_workstage_id = w.id AND t.state <> 'completed'
               ) AS blocked,
               COALESCE(w.oldest_consumer_at, j.submission_time, e.created_at) AS queued_at
        FROM api_workstage w
        JOIN api_executionspec e ON e.id = w.execution_id
        LEFT JOIN api_job j ON j.job_id = e.job_id
        WHERE w.id = ANY(changed) AND w.state NOT IN ('completed', 'canceled')
        FOR UPDATE OF w SKIP LOCKED
    ) f
    WHERE s.id = f.id
      AND (s.blocked IS DISTINCT FROM f.blocked OR s.queued_at IS DISTINCT FROM f.queued_at);
    GET DIAGNOSTICS updated = ROW_COUNT;
    RETURN updated;
END
$$;

CREATE OR REPLACE FUNCTION api_workstage_queue_time() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    NEW.queued_at := COALESCE(
        NEW.oldest_consumer_at,
        (SELECT COALESCE(j.submission_time, e.created_at)
         FROM api_executionspec e LEFT JOIN api_job j ON j.job_id = e.job_id
         WHERE e.id = NEW.execution_id)
    );
    RETURN NEW;
END
$$;

CREATE OR REPLACE FUNCTION api_workstage_state_hints() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    IF (OLD.state = 'completed') IS DISTINCT FROM (NEW.state = 'completed') THEN
        PERFORM api_workstage_refresh_hints(ARRAY(
            SELECT d.from_workstage_id FROM api_workstage_dependencies d
            WHERE d.to_workstage_id = NEW.id
        ));
    END IF;
    -- Hints are not kept while a stage is finished; refresh one that reopens.
    IF OLD.state IN ('completed', 'canceled') AND NEW.state NOT IN ('completed', 'canceled') THEN
        PERFORM api_workstage_refresh_hints(ARRAY[NEW.id]);
    END IF;
    RETURN NULL;
END
$$;

CREATE OR REPLACE FUNCTION api_workstage_edges_added() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    PERFORM api_workstage_refresh_hints(ARRAY(SELECT DISTINCT from_workstage_id FROM added));
    RETURN NULL;
END
$$;

CREATE OR REPLACE FUNCTION api_workstage_edges_removed() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    PERFORM api_workstage_refresh_hints(ARRAY(SELECT DISTINCT from_workstage_id FROM removed));
    RETURN NULL;
END
$$;

CREATE OR REPLACE TRIGGER api_workstage_queue_time
BEFORE INSERT OR UPDATE OF oldest_consumer_at, execution_id ON api_workstage
FOR EACH ROW EXECUTE FUNCTION api_workstage_queue_time();

CREATE OR REPLACE TRIGGER api_workstage_state_hints
AFTER UPDATE OF state ON api_workstage
FOR EACH ROW WHEN (OLD.state IS DISTINCT FROM NEW.state)
EXECUTE FUNCTION api_workstage_state_hints();

CREATE OR REPLACE TRIGGER api_workstage_edges_added
AFTER INSERT ON api_workstage_dependencies
REFERENCING NEW TABLE AS added
FOR EACH STATEMENT EXECUTE FUNCTION api_workstage_edges_added();

CREATE OR REPLACE TRIGGER api_workstage_edges_removed
AFTER DELETE ON api_workstage_dependencies
REFERENCING OLD TABLE AS removed
FOR EACH STATEMENT EXECUTE FUNCTION api_workstage_edges_removed();
"""

REVERSE = r"""
DROP TRIGGER IF EXISTS api_workstage_edges_removed ON api_workstage_dependencies;
DROP TRIGGER IF EXISTS api_workstage_edges_added ON api_workstage_dependencies;
DROP TRIGGER IF EXISTS api_workstage_state_hints ON api_workstage;
DROP TRIGGER IF EXISTS api_workstage_queue_time ON api_workstage;
DROP FUNCTION IF EXISTS api_workstage_edges_removed();
DROP FUNCTION IF EXISTS api_workstage_edges_added();
DROP FUNCTION IF EXISTS api_workstage_state_hints();
DROP FUNCTION IF EXISTS api_workstage_queue_time();
DROP FUNCTION IF EXISTS api_workstage_refresh_hints(uuid[]);
"""

INDEX = models.Index(
    fields=["profile", "queued_at", "created_at"],
    condition=models.Q(state="ready", blocked=False),
    name="stage_ready_queue",
)


def postgres_only(sql):
    def run(apps, schema_editor):
        if schema_editor.connection.vendor == "postgresql":
            schema_editor.execute(sql)

    return run


COLUMNS = r"""
ALTER TABLE api_workstage ADD COLUMN IF NOT EXISTS blocked boolean NOT NULL DEFAULT false;
ALTER TABLE api_workstage ADD COLUMN IF NOT EXISTS queued_at timestamp with time zone NULL;
"""

DROP_COLUMNS = r"""
ALTER TABLE api_workstage DROP COLUMN IF EXISTS queued_at;
ALTER TABLE api_workstage DROP COLUMN IF EXISTS blocked;
"""


def add_index(apps, schema_editor):
    if schema_editor.connection.vendor != "postgresql":
        schema_editor.add_index(apps.get_model("api", "WorkStage"), INDEX)
        return
    with schema_editor.connection.cursor() as cursor:
        cursor.execute(
            "SELECT i.indisvalid FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
            "WHERE c.relname = 'stage_ready_queue'"
        )
        row = cursor.fetchone()
    if row and row[0]:
        return
    if row:  # Left invalid by an interrupted concurrent build.
        schema_editor.execute("DROP INDEX CONCURRENTLY IF EXISTS stage_ready_queue")
    schema_editor.add_index(apps.get_model("api", "WorkStage"), INDEX, concurrently=True)


def remove_index(apps, schema_editor):
    if schema_editor.connection.vendor != "postgresql":
        schema_editor.remove_index(apps.get_model("api", "WorkStage"), INDEX)
        return
    schema_editor.execute("DROP INDEX CONCURRENTLY IF EXISTS stage_ready_queue")


class Migration(migrations.Migration):
    # The index is built concurrently, so each step runs on its own. Adding the
    # columns and triggers takes only brief table locks, and a lock wait past
    # 5 s fails the step instead of queueing every claim behind it. Every step
    # can be rerun after such a failure.
    atomic = False
    dependencies = [("api", "0047_attempt_unreleased_scratch_index")]
    operations = [
        migrations.RunPython(
            postgres_only("SET lock_timeout = '5s'"), postgres_only("SET lock_timeout = '5s'")
        ),
        migrations.SeparateDatabaseAndState(
            database_operations=[
                migrations.RunPython(postgres_only(COLUMNS), postgres_only(DROP_COLUMNS))
            ],
            state_operations=[
                migrations.AddField(
                    model_name="workstage",
                    name="blocked",
                    field=models.BooleanField(db_default=False, default=False),
                ),
                migrations.AddField(
                    model_name="workstage",
                    name="queued_at",
                    field=models.DateTimeField(null=True),
                ),
            ],
        ),
        migrations.RunPython(postgres_only(FUNCTIONS), postgres_only(REVERSE)),
        # A concurrent build waits for older transactions, not for table locks.
        migrations.RunPython(
            postgres_only("SET lock_timeout = 0"), postgres_only("SET lock_timeout = 0")
        ),
        migrations.SeparateDatabaseAndState(
            database_operations=[
                migrations.RunPython(add_index, remove_index, hints={"model_name": "workstage"})
            ],
            state_operations=[migrations.AddIndex(model_name="workstage", index=INDEX)],
        ),
    ]
