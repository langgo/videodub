"""Exercise append-only progress and Ctrl+C in a real terminal emulator."""
from pathlib import Path
from shutil import which
from subprocess import run
from sys import executable
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
import os
import shlex
import time


@skipUnless(os.name != 'nt' and which('tmux'), 'requires a POSIX tmux terminal')
class TerminalProgressTests(TestCase):
    def test_ctrl_c_leaves_progress_and_previous_output_in_the_same_terminal(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            script = root / 'child.py'
            script.write_text('''
from pathlib import Path
import sys, time
from videodub.progress import ProgressSession
root = Path(sys.argv[1])
try:
    print('previous-stage-result', flush=True)
    with ProgressSession(root / 'runtime.log') as p:
        p.phase('中文配音', 3, 5)
        p.update(0, 118, ready=64, project_total=182, failed=30,
                 task='u00021', detail='核验候选 12：时长、对齐与音色')
        (root / 'ready').touch()
        while True: time.sleep(.1)
except KeyboardInterrupt:
    pass
print('terminal-restored', flush=True)
(root / 'complete').touch()
while not (root / 'exit').exists(): time.sleep(.01)
''', encoding='utf-8')
            socket = str(root / 'tmux.sock')

            def tmux(*args):
                result = run(['tmux', '-S', socket, '-f', '/dev/null', *args],
                             capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                return result.stdout

            def wait_for(path):
                deadline = time.monotonic() + 5
                while not path.exists() and time.monotonic() < deadline:
                    time.sleep(.02)
                self.assertTrue(path.exists(), str(path))

            try:
                tmux('new-session', '-d', '-x', '86', '-y', '30', '-s', 'preview',
                     shlex.join([executable, str(script), str(root)]))
                wait_for(root / 'ready')
                before = tmux('capture-pane', '-pJ', '-t', 'preview', '-S', '-')
                self.assertIn('previous-stage-result', before)
                self.assertIn('u00021', before)
                tmux('send-keys', '-t', 'preview', 'C-c')
                wait_for(root / 'complete')
                after = tmux('capture-pane', '-pJ', '-t', 'preview', '-S', '-')
                self.assertIn('previous-stage-result', after)
                self.assertIn('u00021', after)
                self.assertIn('已中断', after)
                self.assertIn('terminal-restored', after)
            finally:
                run(['tmux', '-S', socket, 'kill-server'], capture_output=True)
