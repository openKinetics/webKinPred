"""Correct the claim hints that the database triggers of migration 0048 skipped.

A trigger never waits for a stage another transaction holds: it skips it. Two
dependencies of one stage finishing at the same moment can also each see the
other unfinished. Both leave a stage marked blocked although it could run, so
the controller refreshes the dependants of recently finished stages every few
seconds, and walks all unfinished stages in slow rounds for anything else.
"""

from datetime import timedelta

from django.db import connection, transaction
from django.utils import timezone

# Dependants of stages finished in this window are refreshed on every pass. It
# outlasts the transactions a trigger could have skipped or raced.
RECENT_WINDOW = timedelta(seconds=15)
SWEEP_CHUNK = 2000


def refresh(ids):
    """Recompute the hints of ``ids``; return how many changed."""
    ids = [str(ident) for ident in ids]
    if not ids:
        return 0
    with connection.cursor() as cursor:
        cursor.execute("SELECT api_workstage_refresh_hints(%s::uuid[])", [ids])
        return cursor.fetchone()[0] or 0


@transaction.atomic
def refresh_recent(now=None):
    """Refresh the dependants of stages finished in the last ``RECENT_WINDOW``."""
    now = now or timezone.now()
    with connection.cursor() as cursor:
        cursor.execute("SET LOCAL statement_timeout = '3000ms'; SET LOCAL lock_timeout = '500ms'")
        cursor.execute(
            "SELECT DISTINCT d.from_workstage_id FROM api_workstage t "
            "JOIN api_workstage_dependencies d ON d.to_workstage_id = t.id "
            "WHERE t.completed_at >= %s",
            [now - RECENT_WINDOW],
        )
        ids = [row[0] for row in cursor.fetchall()]
    return refresh(ids)


@transaction.atomic
def sweep(after=None, limit=SWEEP_CHUNK):
    """Refresh one chunk of unfinished stages; return ``(next cursor, changed)``.

    The cursor is ``None`` once the walk has wrapped around.
    """
    with connection.cursor() as cursor:
        cursor.execute("SET LOCAL statement_timeout = '3000ms'; SET LOCAL lock_timeout = '500ms'")
        cursor.execute(
            "SELECT id FROM api_workstage WHERE state <> 'completed' AND id > %s "
            "ORDER BY id LIMIT %s",
            [after or "00000000-0000-0000-0000-000000000000", limit],
        )
        ids = [row[0] for row in cursor.fetchall()]
    if not ids:
        return None, 0
    return (ids[-1] if len(ids) == limit else None), refresh(ids)
