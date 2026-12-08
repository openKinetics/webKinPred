import time

from api.execution import stage_hints
from django.core.management.base import BaseCommand


class Command(BaseCommand):
    help = "Recompute every unfinished stage's claim hints once (after migration 0048)."

    def add_arguments(self, parser):
        parser.add_argument("--chunk", type=int, default=stage_hints.SWEEP_CHUNK)
        parser.add_argument("--pause", type=float, default=0.2, help="Seconds between chunks")

    def handle(self, *args, **options):
        cursor, chunks, changed, began = None, 0, 0, time.monotonic()
        while True:
            cursor, count = stage_hints.sweep(cursor, options["chunk"])
            chunks += 1
            changed += count
            if chunks % 25 == 0 or cursor is None:
                self.stdout.write(
                    f"{chunks} chunks, {changed} stages changed, {time.monotonic() - began:.0f} s"
                )
            if cursor is None:
                return
            time.sleep(options["pause"])
