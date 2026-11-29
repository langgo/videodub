from pathlib import Path
from subprocess import run
from sys import executable
from tempfile import TemporaryDirectory
from unittest import TestCase
from subprocess import Popen, PIPE, DEVNULL, TimeoutExpired
import os
import signal
import time
from unittest.mock import patch


class ProgressTests(TestCase):
    def test_reused_items_do_not_seed_eta_for_remaining_cold_work(self):
        from contextlib import redirect_stdout, redirect_stderr
        from io import StringIO
        from videodub import progress as module

        clock = [0.0]
        with TemporaryDirectory() as temp, redirect_stdout(StringIO()), redirect_stderr(StringIO()), \
                patch.object(module, 'monotonic', side_effect=lambda: clock[0]):
            with module.ProgressSession(Path(temp) / 'runtime.log') as reporter:
                reporter.phase('中文翻译', 2, 5)
                reporter.update(0, 10, work_total=7)
                for i in range(1, 4):
                    clock[0] += .025
                    reporter.update(i, 10, reused=True)
                self.assertIn('估算中', reporter._eta())
                for i in range(4, 7):
                    clock[0] += 10
                    reporter.update(i, 10)
                self.assertEqual(reporter._eta(), '预计剩余约 00:40')

    def test_non_ansi_terminal_reports_task_during_operation(self):
        from contextlib import redirect_stdout, redirect_stderr
        from io import StringIO
        from videodub.progress import ProgressSession, activity

        class Terminal(StringIO):
            def isatty(self): return True

        output = Terminal()
        with TemporaryDirectory() as temp, redirect_stdout(output), redirect_stderr(StringIO()), \
                patch.dict(os.environ, {'TERM':'dumb'}):
            with ProgressSession(Path(temp) / 'runtime.log') as reporter:
                reporter.phase('中文翻译', 2, 5)
                reporter.update(0, 10, task='u00021')
                with activity('翻译英文脚本'):
                    reporter._draw(force=True)
        self.assertIn('u00021', output.getvalue())
        self.assertNotIn('\x1b', output.getvalue())

    def test_nested_activity_restores_clock_without_crossing_phases(self):
        from contextlib import redirect_stdout, redirect_stderr
        from io import StringIO
        from videodub import progress as module

        clock = [0.0]
        with TemporaryDirectory() as temp, redirect_stdout(StringIO()), redirect_stderr(StringIO()), \
                patch.object(module, 'monotonic', side_effect=lambda: clock[0]):
            with module.ProgressSession(Path(temp) / 'runtime.log') as reporter:
                reporter.phase('中文配音', 3, 5)
                reporter.update(0, 10, detail='等待', task='u00021')
                clock[0] = 10
                with module.activity('合成候选'):
                    clock[0] = 20
                    with module.activity('加载模型'):
                        clock[0] = 30
                    self.assertEqual(reporter.state['detail'], '合成候选')
                    self.assertEqual(reporter.state['detail_started'], 10)
                    self.assertEqual(reporter.state['task_started'], 0)
                self.assertEqual(reporter.state['detail'], '等待')
                self.assertEqual(reporter.state['detail_started'], 0)
                with module.activity('旧阶段操作'):
                    reporter.phase('导出', 4, 5)
                    reporter.detail('封装视频')
                self.assertEqual(reporter.state['detail'], '封装视频')

    def test_plain_progress_shows_separate_task_and_operation_clocks(self):
        from contextlib import redirect_stdout, redirect_stderr
        from io import StringIO
        from videodub import progress as module

        class Terminal(StringIO):
            def isatty(self):return True

        clock=[0.0]
        output=Terminal()
        with TemporaryDirectory() as temp, redirect_stdout(output), redirect_stderr(StringIO()), \
                patch.dict(os.environ,{'TERM':'xterm'}), patch.object(module,'monotonic',side_effect=lambda:clock[0]):
            with module.ProgressSession(Path(temp)/'runtime.log') as progress:
                progress.phase('中文配音',3,5)
                progress.update(10,118,ready=64,project_total=182,failed=30,task='u00021')
                clock[0]=75
                with module.activity('候选3：检查时长、对齐和音色'):
                    clock[0]=105
                    progress._draw(force=True)
        text=output.getvalue()
        for wanted in ('本轮 10/118','就绪 64/182','需返工 30','u00021 01:45','操作 00:30'):
            self.assertIn(wanted,text)

    def test_eta_uses_recent_completed_units_not_initial_loading(self):
        from contextlib import redirect_stdout, redirect_stderr
        from io import StringIO
        from videodub import progress as module

        class Terminal(StringIO):
            def isatty(self):return True

        clock=[0.0]
        output=Terminal()
        with TemporaryDirectory() as temp, redirect_stdout(output), redirect_stderr(StringIO()), \
                patch.dict(os.environ,{'TERM':'xterm'}), patch.object(module,'monotonic',side_effect=lambda:clock[0]):
            with module.ProgressSession(Path(temp)/'runtime.log') as progress:
                progress.phase('中文配音',3,5)
                progress.update(0,10)
                clock[0]=1000
                progress.update(1,10)
                self.assertIn('估算中',output.getvalue())
                clock[0]=1010
                progress.update(2,10)
                clock[0]=1030
                progress.update(3,10)
        self.assertIn('预计剩余约 01:45',output.getvalue())

    def test_tty_interrupt_starts_error_on_a_new_line(self):
        from contextlib import redirect_stdout, redirect_stderr
        from io import StringIO
        from videodub.progress import ProgressSession

        class Terminal(StringIO):
            def isatty(self):return True

        output=Terminal()
        with TemporaryDirectory() as temp, redirect_stdout(output), redirect_stderr(output), \
                patch.dict(os.environ,{'TERM':'xterm'}):
            try:
                with ProgressSession(Path(temp)/'runtime.log') as progress:
                    progress.phase('中文配音',3,5)
                    progress.update(10,118,ready=64,project_total=182,failed=30)
                    raise KeyboardInterrupt
            except KeyboardInterrupt:pass
        self.assertIn('\n处理失败：已中断',output.getvalue())

    def execute(self, script, path):
        return run([executable, '-c', script, str(path)], capture_output=True, encoding='utf-8')

    def test_plain_progress_captures_python_native_and_child_diagnostics(self):
        script = '''
import os, sys, subprocess, logging
from pathlib import Path
from videodub.progress import ProgressSession
logger=logging.getLogger('fixture')
logger.addHandler(logging.StreamHandler(sys.stderr))
with ProgressSession(Path(sys.argv[1])) as progress:
    progress.phase('中文配音', 3, 5)
    progress.update(0, 3, ready=0, project_total=3, failed=0)
    print('python-model-noise')
    logger.warning('cached-handler-warning')
    os.write(1,b'native-out-noise\\n')
    os.write(2,b'native-err-noise\\n')
    subprocess.run([sys.executable,'-c',"import os;os.write(2,b'child-noise\\\\n')"],check=True)
    progress.update(1, 3, detail='u00001 需返工', ready=0, project_total=3, failed=1)
    progress.update(3, 3, ready=2, project_total=3, failed=1)
print('restored-stdout')
os.write(2,b'restored-stderr\\n')
'''
        with TemporaryDirectory() as temp:
            log = Path(temp) / 'runtime.log'
            result = self.execute(script, log)
            self.assertEqual(result.returncode, 0, result.stderr)
            for text in ('[3/5]', '中文配音', '3/3', '就绪 2/3', '需返工 1', '用时', 'restored-stdout'):
                self.assertIn(text, result.stdout)
            self.assertNotIn('\r', result.stdout)
            self.assertNotIn('\x1b', result.stdout)
            for text in ('python-model-noise', 'cached-handler-warning', 'native-out-noise', 'native-err-noise', 'child-noise'):
                self.assertNotIn(text, result.stdout + result.stderr)
                self.assertIn(text, log.read_text())
            self.assertIn('restored-stderr', result.stderr)

    def test_failure_restores_descriptors_and_logs_the_traceback(self):
        script = '''
import os,sys
from pathlib import Path
from videodub.progress import ProgressSession
os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='0'
try:
    with ProgressSession(Path(sys.argv[1])) as progress:
        progress.phase('准备音轨',1,5)
        raise ValueError('fixture failure')
except ValueError:
    pass
print('stdout-after-failure')
os.write(2,b'stderr-after-failure\\n')
print('restored-env='+os.environ['HF_HUB_DISABLE_PROGRESS_BARS'])
'''
        with TemporaryDirectory() as temp:
            log = Path(temp) / 'runtime.log'
            result = self.execute(script, log)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('stdout-after-failure', result.stdout)
            self.assertIn('stderr-after-failure', result.stderr)
            self.assertIn('restored-env=0', result.stdout)
            self.assertIn('fixture failure', result.stderr)
            self.assertNotIn('Traceback', result.stderr)
            self.assertIn('Traceback', log.read_text())

    def test_verbose_displays_diagnostics_without_terminal_control_codes(self):
        script = '''
import sys,os
from pathlib import Path
from videodub.progress import ProgressSession
with ProgressSession(Path(sys.argv[1]),verbose=True) as progress:
    progress.phase('测试',1,1)
    print('verbose-model-detail')
    os.write(2,b'verbose-native-detail\\n')
'''
        with TemporaryDirectory() as temp:
            result = self.execute(script, Path(temp) / 'runtime.log')
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('verbose-model-detail', result.stdout)
            self.assertIn('verbose-native-detail', result.stdout)
            self.assertNotIn('\r', result.stdout)

    def test_tty_appends_progress_without_screen_controls_or_truncation(self):
        from contextlib import redirect_stdout, redirect_stderr
        from io import StringIO
        from videodub.progress import ProgressSession, message

        class Terminal(StringIO):
            def isatty(self):
                return True

        output = Terminal()
        with TemporaryDirectory() as temp, redirect_stdout(output), redirect_stderr(StringIO()), \
                patch.dict(os.environ, {'TERM':'xterm'}):
            with ProgressSession(Path(temp) / 'runtime.log') as progress:
                progress.phase('翻译中文', 2, 5)
                progress.update(0, 2)
                progress.update(2, 2, detail='正在核对语音识别和翻译进度' * 15)
            message('outside-session')
        self.assertFalse(output.closed)
        text = output.getvalue()
        self.assertNotIn('\r', text)
        self.assertNotIn('\x1b', text)
        lines = text.splitlines()
        self.assertTrue(any('0/2' in line for line in lines))
        self.assertTrue(any('2/2' in line and '正在核对语音识别和翻译进度' * 15 in line for line in lines))
        self.assertEqual(lines[-1], 'outside-session')

    def test_failed_check_does_not_finish_as_success(self):
        script = '''
import sys
from pathlib import Path
from videodub.progress import ProgressSession
with ProgressSession(Path(sys.argv[1])) as progress:
    progress.phase('技术检查',5,5)
    progress.complete(failed=True)
'''
        with TemporaryDirectory() as temp:
            result = self.execute(script, Path(temp) / 'runtime.log')
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('失败', result.stdout)
            self.assertNotIn('完成', result.stdout)

    def test_loggers_created_during_a_session_restore_their_streams(self):
        script = '''
import sys,logging
from pathlib import Path
from videodub.progress import ProgressSession
logger=logging.getLogger('created-inside-session')
with ProgressSession(Path(sys.argv[1])):
    handler=logging.StreamHandler(sys.stderr)
    logger.addHandler(handler)
    logger.warning('inside-handler-note')
logger.warning('outside-handler-note')
'''
        with TemporaryDirectory() as temp:
            log = Path(temp) / 'runtime.log'
            result = self.execute(script, log)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('outside-handler-note', result.stderr)
            self.assertNotIn('Logging error', result.stderr)
            self.assertIn('inside-handler-note', log.read_text())
            self.assertNotIn('outside-handler-note', log.read_text())

    def test_logger_with_bound_flush_can_be_used_in_consecutive_sessions(self):
        script = '''
import logging,sys
from pathlib import Path
from videodub.progress import ProgressSession
first=Path(sys.argv[1])
logger=logging.getLogger('bound-flush')
with ProgressSession(first):
    handler=logging.StreamHandler(sys.stderr)
    handler.flush=sys.stderr.flush
    logger.addHandler(handler)
    logger.warning('first scoped message')
logger.warning('console message between sessions')
with ProgressSession(first.with_name('next.log')):
    logger.warning('second scoped message')
logger.warning('console message after both sessions')
'''
        with TemporaryDirectory() as temp:
            log = Path(temp) / 'runtime.log'
            result = self.execute(script, log)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn('Logging error', result.stderr)
            self.assertIn('console message between sessions', result.stderr)
            self.assertIn('console message after both sessions', result.stderr)
            self.assertIn('first scoped message', log.read_text())
            self.assertIn('second scoped message', log.with_name('next.log').read_text())
            self.assertNotIn('second scoped message', log.read_text())

    def test_interruption_keeps_diagnostics_and_restores_console(self):
        script = '''
import sys
from pathlib import Path
from videodub.progress import ProgressSession
try:
    with ProgressSession(Path(sys.argv[1])) as progress:
        progress.phase('中文配音',3,5)
        raise KeyboardInterrupt()
except KeyboardInterrupt:
    print('after-interruption')
'''
        with TemporaryDirectory() as temp:
            log = Path(temp) / 'runtime.log'
            result = self.execute(script, log)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('已中断', result.stderr)
            self.assertNotIn('Traceback', result.stderr)
            self.assertIn('after-interruption', result.stdout)
            self.assertIn('KeyboardInterrupt', log.read_text())

    def test_verbose_interruption_does_not_wait_for_a_blocked_stdout_pipe(self):
        self._check_blocked_verbose_stdout('plain')

    def test_interrupt_inside_activity_cancels_blocked_verbose_output(self):
        self._check_blocked_verbose_stdout('activity')

    def _check_blocked_verbose_stdout(self, mode):
        if os.name == 'nt':
            self.skipTest('POSIX signal/pipe integration')
        script = '''
import sys,time
from contextlib import nullcontext
from pathlib import Path
from videodub.progress import ProgressSession, activity
try:
    with ProgressSession(Path(sys.argv[1]),verbose=True) as progress:
        progress.phase('诊断',1,1)
        with activity('核验候选') if sys.argv[3] == 'activity' else nullcontext():
            print('x'*(2*1024*1024))
            Path(sys.argv[2]).write_text('ready')
            while True: time.sleep(.1)
except KeyboardInterrupt:
    raise SystemExit(130)
'''
        with TemporaryDirectory() as temp:
            log, ready = Path(temp) / 'runtime.log', Path(temp) / 'ready'
            process = Popen([executable, '-c', script, str(log), str(ready), mode], stdout=PIPE, stderr=DEVNULL)
            try:
                deadline = time.monotonic() + 5
                while not ready.exists() and time.monotonic() < deadline:
                    time.sleep(.02)
                self.assertTrue(ready.exists())
                time.sleep(1.2)
                process.send_signal(signal.SIGINT)
                try:
                    code = process.wait(timeout=3)
                except TimeoutExpired:
                    self.fail('Ctrl+C remained blocked on verbose stdout')
                self.assertEqual(code, 130)
                self.assertIn('KeyboardInterrupt', log.read_text())
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=3)
                process.stdout.close()

    def test_captured_child_stderr_is_retained_in_log_and_verbose_output(self):
        script = '''
import sys,subprocess
from pathlib import Path
from videodub.progress import ProgressSession
log=Path(sys.argv[1])
child=log.with_name('failed-child.py')
child.write_text("import sys;sys.stdout.buffer.write(b'BINARY_PCM_SAMPLE');sys.stderr.write('decoder-specific-detail');raise SystemExit(2)")
try:
    with ProgressSession(log,verbose=True) as progress:
        progress.phase('音视频处理',1,1)
        subprocess.run([sys.executable,str(child)],capture_output=True,check=True)
except subprocess.CalledProcessError:
    pass
'''
        with TemporaryDirectory() as temp:
            log = Path(temp) / 'runtime.log'
            result = self.execute(script, log)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('decoder-specific-detail', log.read_text())
            self.assertIn('decoder-specific-detail', result.stdout)
            self.assertNotIn('BINARY_PCM_SAMPLE', log.read_text())

    def test_interrupt_during_shutdown_still_restores_descriptors(self):
        script = '''
import os,sys
from pathlib import Path
from videodub.progress import ProgressSession
def interrupt(*args,**kwargs): raise KeyboardInterrupt()
try:
    with ProgressSession(Path(sys.argv[1])) as progress:
        progress.phase('测试退出',1,1)
        progress.thread.join=interrupt
except KeyboardInterrupt:
    pass
print('stdout-after-shutdown-interrupt')
os.write(2,b'stderr-after-shutdown-interrupt\\n')
'''
        with TemporaryDirectory() as temp:
            result = self.execute(script, Path(temp) / 'runtime.log')
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('stdout-after-shutdown-interrupt', result.stdout)
            self.assertIn('stderr-after-shutdown-interrupt', result.stderr)
