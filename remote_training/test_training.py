"""Exercise real autograd and checkpoint writing on a tiny CPU model; no downloads."""
from importlib.util import find_spec
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from remote_training.train import contrastive_loss, train_model


@unittest.skipUnless(find_spec('torch') and find_spec('numpy'), 'CPU torch and numpy required')
class TrainingSmokeTest(unittest.TestCase):
    def test_half_precision_masking_stays_float32_under_autocast(self):
        import torch

        q = torch.randn(3, 8, dtype=torch.float16, requires_grad=True)
        d = torch.randn(6, 8, dtype=torch.float16, requires_grad=True)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            loss = contrastive_loss(q, d, [0, 0, 1], [1, 2, 2])
        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(q.grad).all())
        self.assertTrue(torch.isfinite(d.grad).all())

    def test_optimizer_updates_with_repeated_gold_documents(self):
        import torch

        class TinyEncoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(32, 8)

            @property
            def device(self):
                return self.embedding.weight.device

            def __getitem__(self, index):
                return SimpleNamespace(auto_model=SimpleNamespace(gradient_checkpointing_enable=lambda: None))

            def tokenize(self, texts):
                return {'input_ids': torch.tensor([[ord(c) % 32 for c in (t + ' ' * 16)[:16]] for t in texts])}

            def forward(self, features):
                return {'sentence_embedding': self.embedding(features['input_ids']).mean(dim=1)}

            def save(self, folder):
                Path(folder).mkdir(parents=True, exist_ok=True)
                torch.save(self.state_dict(), Path(folder) / 'weights.pt')

        torch.manual_seed(42)
        model = TinyEncoder()
        before = model.embedding.weight.detach().clone()
        cfg = dict(seed=42, learning_rate=1e-3, batch_size=2, epochs=1, train_minutes=1)
        queries = [SimpleNamespace(text=text) for text in ('alpha', 'beta', 'gamma', 'delta')]
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            report = train_model(model, ['paper one', 'paper two', 'paper three'], queries,
                                 [0, 0, 1, 2], [1, 2, 2, 0], cfg, output)
            self.assertEqual(report['steps'], 2)
            self.assertFalse(report['time_limit_reached'])
            self.assertTrue((output / 'model-latest/weights.pt').is_file())
            self.assertEqual(json.loads((output / 'training.json').read_text())['steps'], 2)
        self.assertFalse(torch.equal(before, model.embedding.weight.detach()))
        self.assertTrue(torch.isfinite(model.embedding.weight).all())


if __name__ == '__main__':
    unittest.main()
