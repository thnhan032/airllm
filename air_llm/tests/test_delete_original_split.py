"""``delete_original=True`` must free every checkpoint file that was split, and no other.

The rolling delete in ``split_and_save_layers`` removes a file only when the next one is opened,
so the last file read used to stay on disk for good.
"""

import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import torch
from safetensors.torch import save_file, load_file

_AIRLLM_DIR = Path(__file__).resolve().parents[1] / 'airllm'

# Bind the package without running airllm/__init__.py, as test_kimi_k3_split.py does.
if 'airllm' not in sys.modules:
    _pkg = types.ModuleType('airllm')
    _pkg.__path__ = [str(_AIRLLM_DIR)]
    sys.modules['airllm'] = _pkg

from airllm.persist import model_persister as _persister_mod
from airllm.persist.safetensor_model_persister import SafetensorModelPersister

_persister_mod.model_persister = SafetensorModelPersister()

from airllm.utils import split_and_save_layers, open_ngram_mmap_table

LAYER_NAMES = {
    'embed': 'model.embed_tokens',
    'layer_prefix': 'model.layers',
    'norm': 'model.norm',
    'lm_head': 'lm_head',
}

EMBED = 'model.embed_tokens.weight'
LAYER0 = 'model.layers.0.mlp.weight'
LAYER1 = 'model.layers.1.mlp.weight'
NORM = 'model.norm.weight'
HEAD = 'lm_head.weight'


def _can_symlink():
    with tempfile.TemporaryDirectory() as tmp:
        try:
            os.symlink(os.path.join(tmp, 'target'), os.path.join(tmp, 'link'))
        except OSError:
            return False
    return True


needs_symlinks = unittest.skipUnless(_can_symlink(), "symlinks are not available")


def build_checkpoint(root, shards):
    """Write ``shards`` (a list of tensor names per file) and return (files, tensors)."""
    files, tensors, weight_map = [], {}, {}
    for i, names in enumerate(shards):
        fname = f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        sd = {name: torch.randn(4, 4) for name in names}
        save_file(sd, str(root / fname))
        files.append(root / fname)
        tensors.update(sd)
        weight_map.update({name: fname for name in names})
    (root / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': weight_map}))
    return files, tensors


def _remove_file_or_link(path):
    target = os.path.realpath(path) if os.path.islink(path) else None
    os.remove(path)
    if target:
        os.remove(target)


def split(root, delete_original=True, layer_names=LAYER_NAMES):
    return Path(split_and_save_layers(root, layer_names=dict(layer_names),
                                      delete_original=delete_original))


def saved_tensors(out):
    recovered = {}
    for f in out.glob('*.safetensors'):
        recovered.update(load_file(str(f)))
    return recovered


class DeleteOriginalTestCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def assertSaved(self, out, tensors):
        recovered = saved_tensors(out)
        self.assertEqual(set(tensors), set(recovered))
        for name, value in tensors.items():
            self.assertTrue(torch.equal(value, recovered[name]), f"{name} changed value")

    def assertDeleted(self, files):
        self.assertEqual([], [f.name for f in files if f.exists() or f.is_symlink()])


class RollingDeleteTestCase(DeleteOriginalTestCase):
    """For checkpoints where a file is also deleted inside the loop.

    That delete goes through ``remove_real_and_linked_file``, which fails on regular files (#297),
    so a working one stands in for it here.
    """

    def setUp(self):
        super().setUp()
        patcher = mock.patch('airllm.utils.remove_real_and_linked_file', _remove_file_or_link)
        patcher.start()
        self.addCleanup(patcher.stop)


class TestEveryOriginalIsDeleted(RollingDeleteTestCase):
    def test_multi_shard_including_the_last_one(self):
        files, tensors = build_checkpoint(self.root, [[EMBED, LAYER0], [LAYER1], [NORM, HEAD]])

        out = split(self.root)

        self.assertDeleted(files)
        self.assertSaved(out, tensors)

    def test_cpu_resident_ngram_shards(self):
        ngram = 'model.layers.1.ple.ple_embedding.ngram_embedding'
        rows = [f'{ngram}.shard_0.weight', f'{ngram}.shard_1.weight']
        files, tensors = build_checkpoint(
            self.root, [[EMBED, LAYER0, rows[0]], [rows[1], LAYER1], [NORM, HEAD]])

        out = split(self.root, layer_names=dict(
            LAYER_NAMES, cpu_resident_marker='ple.ple_embedding.ngram_embedding'))

        self.assertDeleted(files)
        self.assertTrue(torch.equal(open_ngram_mmap_table(out, ngram),
                                    torch.cat([tensors[r] for r in rows])))


class TestCleanupDoesNotNeedTheHelper(DeleteOriginalTestCase):
    """Nothing is deleted inside the loop here, so only the cleanup after it runs."""

    def test_one_module_per_file(self):
        files, tensors = build_checkpoint(self.root, [[EMBED], [LAYER0], [NORM], [HEAD]])

        out = split(self.root)

        self.assertDeleted(files)
        self.assertSaved(out, tensors)

    def test_single_file(self):
        sd = {name: torch.randn(4, 4) for name in (EMBED, LAYER0, NORM, HEAD)}
        save_file(sd, str(self.root / 'model.safetensors'))

        out = split(self.root)

        self.assertDeleted([self.root / 'model.safetensors'])
        self.assertSaved(out, sd)

    @needs_symlinks
    def test_hugging_face_cache_links_and_blobs(self):
        blobs, snapshot = self.root / 'blobs', self.root / 'snapshot'
        blobs.mkdir()
        snapshot.mkdir()
        files, tensors = build_checkpoint(snapshot, [[EMBED, LAYER0], [LAYER1, NORM, HEAD]])
        for f in files:
            f.rename(blobs / f.stem)
            os.symlink(os.path.relpath(blobs / f.stem, snapshot), f)

        out = split(snapshot)

        self.assertDeleted(files)
        self.assertEqual([], list(blobs.iterdir()))
        self.assertSaved(out, tensors)


class TestFilesStillNeededAreKept(RollingDeleteTestCase):
    def test_file_with_a_tensor_that_was_not_split(self):
        extra = 'vision_tower.weight'  # not a module in LAYER_NAMES
        files, _ = build_checkpoint(self.root, [[EMBED, LAYER0], [NORM, HEAD, extra]])

        split(self.root)

        self.assertDeleted(files[:1])
        self.assertTrue(files[1].exists())

    def test_no_tensor_is_lost_when_a_file_was_skipped(self):
        # layers.0 is alone in the second file, so it is linked and the shard cursor jumps past
        # the first file, which holds part of layers.1.
        files, tensors = build_checkpoint(
            self.root, [[LAYER1], [LAYER0], ['model.layers.1.attn.weight', EMBED, NORM, HEAD]])
        file_of = {LAYER1: files[0], LAYER0: files[1]}

        out = split(self.root)

        recovered = saved_tensors(out)
        lost = [name for name in tensors
                if name not in recovered and not file_of.get(name, files[2]).exists()]
        self.assertEqual([], lost)

    @needs_symlinks
    def test_original_that_a_split_layer_symlinks_to(self):
        files, tensors = build_checkpoint(self.root, [[EMBED, LAYER0], [LAYER1, NORM], [HEAD]])

        with mock.patch('airllm.utils.os.link', side_effect=OSError):
            out = split(self.root)

        self.assertDeleted(files[:2])
        self.assertTrue(files[2].exists())
        self.assertSaved(out, tensors)

    def test_everything_when_delete_original_is_off(self):
        files, tensors = build_checkpoint(self.root, [[EMBED, LAYER0], [NORM, HEAD]])

        out = split(self.root, delete_original=False)

        self.assertTrue(all(f.exists() for f in files))
        self.assertSaved(out, tensors)


if __name__ == '__main__':
    unittest.main(verbosity=2)
