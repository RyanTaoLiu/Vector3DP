"""Final collision diagnostics for one GUI invocation, without changing solver decisions."""
from contextlib import contextmanager
from contextvars import ContextVar
import html
import json
import logging
from pathlib import Path

_RESULT = ContextVar('collision_check_result', default=None)
LIMITATION = 'Sampled nominal-tool check only; continuous motion and later supports are not certified.'


def capture_collision_output(line):
    current = _RESULT.get()
    if current is None:
        return
    try:
        event = json.loads(line)
        if isinstance(event, dict) and event.get('event') == 'nominal_collision_result':
            current['report'] = event['report']
    except (ValueError, KeyError, TypeError):
        pass


def checked_summary(report):
    def count(key):
        value = report.get(key)
        if type(value) is not int or value < 0:
            raise ValueError('Invalid collision count: '+key)
        return value
    total = count('roots_checked');bad = count('colliding_roots')
    invalid = report.get('invalid_gradient_roots', 0)
    if type(invalid) is not int or not 0 <= invalid <= total or bad > total-invalid:
        raise ValueError('Inconsistent collision counts')
    valid = total-invalid
    if valid == 0:
        raise ValueError('No valid tool poses were checked')
    tool = report.get('tool', 'Selected nominal tool')
    if isinstance(tool, dict):
        tool = tool.get('name', 'Selected nominal tool (see report for dimensions)')
    return dict(state='warning' if bad or invalid else 'none_detected', roots_checked=total,
                valid_roots=valid, colliding_roots=bad, invalid_gradient_roots=invalid,
                collision_percent=100*bad/valid, tool=str(tool), limitation=LIMITATION)


def summary_lines(summary):
    lines = ['COLLISION CHECK SUMMARY', {
        'warning':'Collision check: WARNING — findings need review',
        'none_detected':'Collision check: None detected in the sampled check',
        'not_checked':'Collision check: NOT CHECKED',
        'check_failed':'Collision check: CHECK FAILED / result unknown'}[summary['state']]]
    if 'colliding_roots' in summary:
        lines.append(f"Affected tool poses: {summary['colliding_roots']} / {summary['valid_roots']} valid poses ({summary['collision_percent']:.2f}%)")
        if summary['invalid_gradient_roots']:
            lines.append(f"WARNING: {summary['invalid_gradient_roots']} poses could not be checked (invalid gradients).")
        lines.append('Tool: '+summary['tool'])
    if summary.get('reason'):lines.append(summary['reason'])
    if not summary.get('operation_completed', True):lines.append('Operation did not complete; see the error log.')
    lines.append(LIMITATION)
    return lines


def summary_html(summary):
    return '<section><h2>Final collision check</h2><pre>'+html.escape('\n'.join(summary_lines(summary)))+'</pre></section>'


@contextmanager
def collision_summary_context(folder, axes, train=True):
    """Accept only this invocation's receipt, never discover a stale report."""
    folder = Path(folder).resolve();receipt = {};token = _RESULT.set(receipt);completed = False
    try:
        yield
        completed = True
    finally:
        _RESULT.reset(token)
        try:
            settings_path = folder/('bridge_settings.json' if axes == 5 else 'bridge.json')
            settings = json.loads(settings_path.read_text(encoding='utf-8-sig'))
            if not train or settings.get('check_after_training') is False:
                summary = dict(state='not_checked', reason='Loaded saved field without rechecking.' if not train else 'Post-training collision checking was disabled.')
            elif 'report' in receipt:
                path = Path(receipt['report']).resolve()
                if not path.is_relative_to(folder):raise ValueError('Checker report is outside this job')
                summary = checked_summary(json.loads(path.read_text(encoding='utf-8-sig')))
                summary['collision_report'] = str(path)
            else:
                summary = dict(state='check_failed', reason='No completed collision-check result was received for this operation.')
        except Exception as error:
            summary = dict(state='check_failed', reason='Could not read a completed collision-check result: '+str(error))
        summary.update(axes=axes, operation_completed=completed, limitation=LIMITATION)
        logger = logging.getLogger('MultiAxisPrintingApp')
        level = logging.WARNING if summary['state'] in ('warning','check_failed') else logging.INFO
        try:
            output = folder/'optimization';output.mkdir(exist_ok=True)
            (output/'collision_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf8')
            page = output/'collision_summary.html';links = []
            for label, path in [('View collision report', summary.get('collision_report')), ('View optimization losses', output/'report.html')]:
                if path and Path(path).is_file():
                    links.append(f'<p><a href="{html.escape(Path(path).as_uri(), quote=True)}">{label}</a></p>')
            page.write_text('<!doctype html><meta charset="utf-8"><title>Collision check summary</title>'+summary_html(summary)+''.join(links), encoding='utf8')
            logger.log(level, '\n'.join(summary_lines(summary)))
            if summary.get('collision_report'):logger.info('View collision report: %s', summary['collision_report'])
            if (output/'report.html').is_file():logger.info('View optimization losses: %s', output/'report.html')
            logger.info('View collision summary: %s', page)
        except Exception as error:
            logger.log(level, '\n'.join(summary_lines(summary)))
            logger.warning('Could not save collision summary: %s', error)
