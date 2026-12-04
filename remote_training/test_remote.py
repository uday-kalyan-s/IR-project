"""CPU-only checks for ranking, packaging, and credential isolation."""
import ast
import base64
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from remote_training.train import blend_reranking, fuse, negative_indices
from tools import kaggle_remote


class RemoteTrainingTests(unittest.TestCase):
    def test_fusion_rewards_agreement(self):
        rows = fuse([0, 1, 2], [3, 1, 2])
        self.assertEqual(rows[:2], [1, 2])
        self.assertEqual(set(rows), {0, 1, 2, 3})

    def test_negative_never_uses_gold(self):
        self.assertEqual(negative_indices([[2, 0, 1], [0, 1, 2]], [2, 1]), [0, 0])

    def test_reranking_preserves_tail_and_weight_endpoints(self):
        row = list(range(8))
        logits = [1, 5, 4, 3, 2]
        self.assertEqual(blend_reranking(row, logits, 5, 0), row)
        self.assertEqual(blend_reranking(row, logits, 5, 1), [1, 2, 3, 4, 0, 5, 6, 7])

    def test_nonfinite_reranker_scores_rejected(self):
        with self.assertRaises(ValueError):
            blend_reranking(list(range(5)), [0, 1, float('nan'), 2, 3], 5, 1)

    def test_custom_config_bundled_at_canonical_path(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(kaggle_remote, 'STATE', Path(folder)):
                kaggle_remote.bundle(config=kaggle_remote.ROOT / 'remote_training/hybrid_bge.json')
            tree = ast.parse((Path(folder) / 'run.py').read_text())
            payload = next(call.args[0].value for call in ast.walk(tree)
                           if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                           and call.func.attr == 'b64decode')
            with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload))) as archive:
                cfg = json.loads(archive.read('remote_training/experiment.json'))
                self.assertEqual(cfg['reranker'], 'BAAI/bge-reranker-v2-m3')
                self.assertLessEqual(cfg['train_minutes'], 90)

    def test_bundle_excludes_credentials_and_compiles(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(kaggle_remote, 'STATE', Path(folder)):
                metadata = kaggle_remote.bundle()
            source = (Path(folder) / 'run.py').read_text()
            tree = ast.parse(source)
            compile(tree, '<bootstrap>', 'exec')
            payload = next(call.args[0].value for call in ast.walk(tree)
                           if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                           and call.func.attr == 'b64decode')
            with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload))) as archive:
                self.assertEqual(set(archive.namelist()), set(kaggle_remote.FILES) | {'source_manifest.json'})
                self.assertTrue(all('kaggle.json' not in name for name in archive.namelist()))
                for name in archive.namelist():
                    if name.endswith('.py'):
                        compile(archive.read(name), name, 'exec')
            self.assertIs(metadata['is_private'], True)
            self.assertTrue(metadata['enable_gpu'])
            self.assertEqual(metadata['id'], 'ibtesam7/ir-e5-budget-training')

    def test_invalid_kernel_ref_rejected(self):
        with self.assertRaises(ValueError):
            kaggle_remote.bundle('someone/kernel; echo wrong')

    def test_dev_only_download_stages(self):
        # Guards the train/dev/test protocol: the training entry point cannot fetch gold.
        tree = ast.parse((kaggle_remote.ROOT / 'remote_training/train.py').read_text())
        stages = [call.args[0].value for call in ast.walk(tree)
                  if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                  and call.func.id == 'fetch_stage']
        self.assertEqual(set(stages), {'dev', 'test'})


if __name__ == '__main__':
    unittest.main()
