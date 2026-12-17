import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import install
from src import experiments, model_panel


class InstallerTests(unittest.TestCase):
    def test_full_install(self):
        home = Path(self.enterContext(tempfile.TemporaryDirectory())) / "new user"
        skills = [home / name for name in (".agents/skills", ".claude/skills", "custom skills")]
        files = [("half-time", b"import sys; print(sys.argv[1])"),
                 (f"{install.SKILL}/SKILL.md", b"Use the installed command."),
                 (f"{install.SKILL}/lineups.md", b"Lineup review")]
        with patch.object(install, "payload", return_value=files), \
                patch.object(install, "prepare", side_effect=[ValueError("Missing model"), Path(sys.executable)]):
            with self.assertRaisesRegex(ValueError, "Missing model"):
                install.install(None, home, skills)
            self.assertFalse(skills[0].exists())
            command = install.install(None, home, skills)
            for folder in skills:
                skill = folder / "half-time-check"
                self.assertIn(str(command), (skill / "SKILL.md").read_text())
                self.assertTrue((skill / "lineups.md").is_file())
            result = subprocess.check_output([str(command), "--demo"], cwd=home, text=True)
            self.assertEqual(result.strip(), "--demo")
            with self.assertRaises(FileExistsError):
                install.install(None, home, skills)
            self.assertTrue(command.is_file())

    def test_model_bundle(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        manifest = json.loads(Path(install.MANIFEST).read_text())
        self.assertEqual(set(model_panel.DIGESTS), set(experiments.NAMES))
        for name, digest in model_panel.DIGESTS.items():
            self.assertEqual(manifest[f"src/frozen/{name}/model.pkl"], digest)
            model = experiments.load_model(name, digest, model_panel.FROZEN)
            self.assertEqual(model.name, name)
            with self.assertRaises(FileNotFoundError):
                experiments.load_model(name, digest, root)
            damaged = root / name / "model.pkl"
            damaged.parent.mkdir()
            damaged.write_bytes(b"wrong checksum")
            with self.assertRaisesRegex(ValueError, "changed since selection"):
                experiments.load_model(name, digest, root)
        with patch.object(install, "FILES", []):
            (root / install.MANIFEST).parent.mkdir(parents=True)
            (root / install.MANIFEST).write_text(json.dumps({"A/model.pkl": model_panel.DIGESTS["A"]}))
            with self.assertRaisesRegex(ValueError, "checksum"):
                list(install.payload(root))
