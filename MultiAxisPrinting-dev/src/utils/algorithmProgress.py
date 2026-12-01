"""Honest operation/stage progress without estimating unknown work or duration."""
from contextlib import contextmanager
import math
import threading
import time

_local = threading.local()
_EVENT_LABELS = {
    'train': 'Training', 'training': 'Training', 'validation': 'Validating',
    'exact_validation': 'Final validation', 'stress_resampling': 'Resampling stress',
    'orientation_reference': 'Updating orientation reference', 'mining': 'Checking collisions',
    'complete': 'Loading and validating result',
}


def _count(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


@contextmanager
def progress_reporting(callback):
    """One reporter per owned worker, with at most ten updates/second per stage."""
    previous = getattr(_local, 'reporter', None)
    _local.reporter = [callback, None, 0.]
    try:
        yield
    finally:
        _local.reporter = previous


def publish_cli_progress(label, row=None):
    reporter = getattr(_local, 'reporter', None)
    if reporter is None:
        return
    row = row if isinstance(row, dict) else {}
    event = row.get('stage', row.get('event'))
    if not isinstance(event, str):
        event = None
    stage = _EVENT_LABELS.get(event, str(event).replace('_', ' ').strip().capitalize()
                              if isinstance(event, str) else str(label))
    detail = dict(stage=stage[:120])
    for completed_key, total_key in (('epoch', 'total_epochs'), ('processed', 'total'), ('completed', 'total')):
        completed, total = _count(row.get(completed_key)), _count(row.get(total_key))
        if completed is not None and total is not None and 0 < total and completed <= total:
            detail.update(completed=completed, total=total,
                          unit='epochs' if completed_key == 'epoch' else 'items')
            break
    else:
        epoch = _count(row.get('epoch'))
        if epoch is not None:
            detail['detail'] = f'Epoch {epoch}'
    now = time.monotonic()
    if stage != reporter[1] or now-reporter[2] >= .1 or event == 'complete':
        reporter[0](detail)
        reporter[1:3] = [stage, now]


class ProgressState:
    """UI state: worker 100 means loading; only successful presentation completes."""
    def __init__(self):
        self.phase = 'ready'
        self.started = None
        self.ended = None
        self.stage = 'Ready'
        self.percent = None
        self.completed = self.total = None
        self.detail = ''
        self.unit = 'items'

    def start(self, stage):
        self.__init__()
        self.phase = 'running'
        self.started = time.monotonic()
        self.stage = stage

    def report_percent(self, value):
        if self.phase not in ('running', 'loading'):
            return
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            return
        self.completed = self.total = None
        self.detail = ''
        if value >= 100:
            self.loading()
        elif self.phase != 'loading':
            self.percent = max(0, int(value))

    def report_detail(self, value):
        if self.phase != 'running' or not isinstance(value, dict):
            return
        self.stage = str(value.get('stage') or self.stage)[:120]
        self.detail = str(value.get('detail') or '')[:120]
        self.percent = None
        completed, total = _count(value.get('completed')), _count(value.get('total'))
        self.completed = completed if completed is not None and total is not None and 0 < total and completed <= total else None
        self.total = total if self.completed is not None else None
        self.unit = str(value.get('unit') or 'items')[:20]

    def loading(self):
        if self.phase in ('running', 'loading'):
            self.phase = 'loading'
            self.stage = 'Loading and validating result'
            self.percent = self.completed = self.total = None
            self.detail = ''

    def finish(self, phase):
        if phase not in ('completed', 'failed', 'cancelled'):
            raise ValueError('Unknown terminal progress state')
        self.phase = phase
        self.stage = phase.capitalize()
        self.ended = time.monotonic()
        self.detail = ''
        self.completed = self.total = None
        self.percent = 100 if phase == 'completed' else None

    def display(self):
        elapsed = max(0, int((self.ended or time.monotonic())-self.started)) if self.started else 0
        suffix = f' · {elapsed//60}:{elapsed%60:02d} elapsed' if self.started else ''
        label = self.stage + (f' · {self.detail}' if self.detail else '') + suffix
        if self.completed is not None:
            # The stage label makes a new count/total distinct from overall progress.
            label = f'{self.stage} · {self.completed}/{self.total} {self.unit}' + suffix
            if self.total > 2147483647:
                return label, (0, 10000), int(self.completed/self.total*10000), 'Current stage: %p%'
            return label, (0, self.total), self.completed, 'Current stage: %v/%m'
        if self.percent is not None:
            return label, (0, 100), self.percent, '%p%' if self.phase == 'completed' else 'Worker-reported stage: %p%'
        if self.phase in ('running', 'loading'):
            return label, (0, 0), 0, ''
        return label, (0, 100), 0, self.stage
