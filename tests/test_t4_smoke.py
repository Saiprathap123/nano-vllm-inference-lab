import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import t4_smoke


class SmokeEvidenceTests(unittest.TestCase):
    def test_failure_is_saved_as_failure_without_performance_claims(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory, 'evidence.json')
            with patch('sys.argv', ['t4_smoke', '--output', str(output)]), \
                    patch.object(t4_smoke, 'run_checks', side_effect=RuntimeError('test failure')), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                exit_code = t4_smoke.main()
            report = json.loads(output.read_text(encoding='utf-8'))
            self.assertEqual(exit_code, 1)
            self.assertEqual(report['status'], 'failed')
            self.assertFalse(report['performance_benchmark'])
            self.assertIn('test failure', report['error'])
            self.assertEqual(len(report['model_revision']), 40)

    def test_runtime_guard_rejects_wrong_torch_and_missing_cuda(self):
        with patch.object(t4_smoke.sys, 'version_info', (3, 12, 13)):
            with self.assertRaisesRegex(RuntimeError, 'Colab runtime'):
                t4_smoke.validate_runtime(SimpleNamespace(__version__='2.8.0+cpu'))
            fake = SimpleNamespace(__version__='2.11.0+cu128',
                                   cuda=SimpleNamespace(is_available=lambda: False))
            with self.assertRaisesRegex(RuntimeError, 'CUDA and NCCL'):
                t4_smoke.validate_runtime(fake)


if __name__ == '__main__':
    unittest.main()
