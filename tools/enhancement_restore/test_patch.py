import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import apply_patch as m

BASE = b'# base\n'
NEW = {m.SCRIPT: b'# restored script\n', m.BACKEND: b'# restored enhancer\n'}

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'Forge Neo' / 'extensions' / 'forge-ai-prompt'
        (self.root / 'scripts').mkdir(parents=True)
        (self.root / 'backend').mkdir()
        (self.root / m.SCRIPT).write_bytes(BASE.replace(b'\n', b'\r\n'))
        (self.root / 'backend/fap_worker_client.py').write_bytes(b'worker')
        (self.root / 'user_presets').mkdir()
        (self.root / 'user_presets/test.txt').write_bytes(b'keep')
        (self.root / '.forge_ai_prompt_settings.json').write_bytes(b'{}')
        p = patch.multiple(m, BASE_BLOB=m.blob_id(BASE), TARGETS={k:m.blob_id(v) for k,v in NEW.items()})
        p.start(); self.addCleanup(p.stop)
        c = contextlib.redirect_stdout(io.StringIO()); c.__enter__(); self.addCleanup(c.__exit__, None,None,None)

    def run_install(self):
        return m.install(self.root, NEW.__getitem__)

    def test_restore_and_preserve(self):
        self.assertTrue(self.run_install())
        self.assertFalse(list(self.root.glob("_fap_enhancement_restore_backup_*")))
        for k,v in NEW.items(): self.assertEqual((self.root/k).read_bytes(),v)
        self.assertEqual((self.root/'user_presets/test.txt').read_bytes(),b'keep')
        self.assertEqual((self.root/'.forge_ai_prompt_settings.json').read_bytes(),b'{}')

    def test_existing_backend_replaced_without_backup(self):
        (self.root/m.BACKEND).write_bytes(b'previous')
        self.assertTrue(self.run_install())
        self.assertEqual((self.root/m.BACKEND).read_bytes(), NEW[m.BACKEND])
        self.assertFalse(list(self.root.glob("_fap_enhancement_restore_backup_*")))

    def test_unknown_local_version_rejected(self):
        (self.root/m.SCRIPT).write_bytes(b'# different')
        with self.assertRaises(ValueError): self.run_install()
        self.assertFalse((self.root/m.BACKEND).exists())

    def test_bad_download_rejected(self):
        with self.assertRaises(ValueError): m.install(self.root,lambda rel:b'bad')
        self.assertEqual((self.root/m.SCRIPT).read_bytes(),BASE.replace(b'\n',b'\r\n'))

    def test_rollback(self):
        orig = m.atomic_write
        def fail_once(path,data):
            if path.name == Path(m.SCRIPT).name and data == NEW[m.SCRIPT]: raise OSError('simulated')
            orig(path,data)
        with patch.object(m,'atomic_write',fail_once), self.assertRaises(OSError): self.run_install()
        self.assertFalse((self.root/m.BACKEND).exists())
        self.assertEqual((self.root/m.SCRIPT).read_bytes(),BASE.replace(b'\n',b'\r\n'))

    def test_repeat(self):
        self.run_install()
        self.assertIsNone(self.run_install())

    def test_download_failure_no_writes(self):
        def fail(rel):
            if rel==m.BACKEND: raise OSError('network')
            return NEW[rel]
        with self.assertRaises(OSError): m.install(self.root,fail)
        self.assertFalse((self.root/m.BACKEND).exists())
        self.assertEqual((self.root/m.SCRIPT).read_bytes(),BASE.replace(b'\n',b'\r\n'))

if __name__ == '__main__': unittest.main(verbosity=2)
