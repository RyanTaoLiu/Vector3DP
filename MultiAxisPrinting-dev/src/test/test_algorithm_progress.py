"""Progress must not certify success before loading or invent unknown totals."""
import threading
import unittest
from unittest.mock import patch
from utils.algorithmProgress import ProgressState,progress_reporting,publish_cli_progress


class AlgorithmProgressTests(unittest.TestCase):
    def test_worker_completion_is_loading_until_presentation_succeeds(self):
        state=ProgressState();state.start('Field generation')
        state.report_percent(100)
        self.assertEqual(state.phase,'loading')
        self.assertEqual(state.display()[1],(0,0))
        state.finish('failed')
        state.report_percent(50)
        self.assertEqual(state.phase,'failed')
        self.assertIn('Failed',state.display()[0])
        state.start('Retry');state.report_percent(100);state.finish('completed')
        self.assertEqual(state.display()[2],100)

    def test_counts_are_stage_local_and_unknown_epoch_has_no_percentage(self):
        updates=[]
        with progress_reporting(updates.append):
            publish_cli_progress('Field generation',dict(event='train',epoch=3))
            publish_cli_progress('Layer output',dict(stage='layers',processed=1,total=7))
        state=ProgressState();state.start('Field generation');state.report_detail(updates[0])
        self.assertEqual(state.display()[1],(0,0));self.assertIn('Epoch 3',state.display()[0])
        state.report_detail(updates[1]);self.assertIn('1/7',state.display()[0])
        self.assertEqual(state.display()[1],(0,7))

    def test_reporters_are_thread_local_and_throttled_but_preserve_stage_changes(self):
        updates=[];other=[]
        with patch('utils.algorithmProgress.time.monotonic',return_value=10.):
            with progress_reporting(updates.append):
                for epoch in range(100):publish_cli_progress('Field',dict(event='train',epoch=epoch))
                thread=threading.Thread(target=lambda:publish_cli_progress('Other worker',dict(event='validation')))
                thread.start();thread.join()
                with progress_reporting(other.append):publish_cli_progress('Nested stage')
                publish_cli_progress('Field',dict(event='validation'))
        self.assertEqual(len(updates),2);self.assertEqual(len(other),1)

    def test_invalid_and_large_counts_cannot_overflow_qt_or_complete_operation(self):
        state=ProgressState();state.start('Toolpaths')
        state.report_detail(dict(stage='layers',completed=4,total=2))
        self.assertEqual(state.display()[1],(0,0))
        state.report_detail(dict(stage='points',completed=10**12,total=10**13))
        self.assertLessEqual(state.display()[1][1],2147483647)
        self.assertIn('1000000000000/10000000000000',state.display()[0])
        state.report_percent(float('nan'));self.assertEqual(state.phase,'running')
        with progress_reporting(lambda value:None):publish_cli_progress('Malformed',dict(event={'unexpected':1}))


if __name__=='__main__':unittest.main()
