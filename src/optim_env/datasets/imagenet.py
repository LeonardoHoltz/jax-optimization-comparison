import io
import logging
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import DataLoader, IterableDataset, get_worker_info


class ImageNetDataModule:
    """ImageNet-1k from the Hugging Face parquet layout (ILSVRC/imagenet-1k):
    <root>/data/{train,validation}-*.parquet, with columns image.bytes (JPEG) and label.

    Too big for memory, so images are decoded on the fly by `num_workers` processes and
    trainers get uint8 (B, 224, 224, 3) batches (`streaming = True` tells them so). The
    official validation set (50K) is the val split; the test split has no labels."""

    streaming = True

    def __init__(self, name, root, num_classes, batch_size, seed, num_workers=8, image_size=224, **_):
        self.name, self.num_classes, self.batch_size, self.seed = name, num_classes, batch_size, seed
        self.num_workers, self.image_size = num_workers, image_size
        self.root = Path(root)
        if not (self.root / "data").is_dir():
            raise FileNotFoundError(f"ImageNet not found: expected {self.root}/data/train-*.parquet")
        logging.getLogger().info(f"ImageNet at {self.root}, {num_workers} loader workers")

    def _files(self, split):
        files = sorted((self.root / "data").glob(f"{split}-*.parquet"))
        if not files:
            raise FileNotFoundError(f"No {split}-*.parquet files in {self.root / 'data'}")
        return files

    def get_train_ds(self):
        return ParquetImages(self._files("train"), True, self.image_size, self.batch_size)

    def get_val_ds(self):
        return ParquetImages(self._files("validation"), False, self.image_size, self.batch_size)

    def get_train_loader(self, dataset):
        return self._loader(dataset)

    def get_val_loader(self, dataset):
        return self._loader(dataset)

    def _loader(self, dataset):
        # spawn, not fork: forking a process that already runs JAX can deadlock.
        loader = DataLoader(
            dataset, batch_size=None, num_workers=self.num_workers, persistent_workers=self.num_workers > 0,
            multiprocessing_context="spawn" if self.num_workers else None, prefetch_factor=4 if self.num_workers else None,
            generator=torch.Generator().manual_seed(self.seed),
        )
        return NumpyLoader(loader)


class NumpyLoader:
    """Workers send torch tensors (they travel through shared memory); trainers want numpy."""

    def __init__(self, loader):
        self.loader = loader

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        return ((x.numpy(), y.numpy()) for x, y in self.loader)


class ParquetImages(IterableDataset):
    """Yields whole batches. Each worker reads its own share of the parquet files.
    Training shuffles the file order and the rows of each row group, reshuffled every
    epoch, and applies the GoogLeNet-style random-resized-crop + flip. Validation resizes
    the short side to 256 and takes the central 224 crop."""

    def __init__(self, files, train, image_size, batch_size):
        self.files, self.train, self.size, self.batch_size = files, train, image_size, batch_size
        self.rows = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
        self.input_shape = (image_size, image_size, 3)
        self.epoch = 0

    def __len__(self):
        # shortcut: counts batches as if one worker read everything; each worker drops its own
        # last partial train batch, so the true count is up to num_workers lower. Only used
        # for tensorboard step numbers.
        return self.rows // self.batch_size if self.train else math.ceil(self.rows / self.batch_size)

    def __iter__(self):
        info = get_worker_info()
        wid, workers, base_seed = (info.id, info.num_workers, info.seed - info.id) if info else (0, 1, 0)
        # Same file permutation in every worker (shared base seed), so their shares don't overlap.
        rng = np.random.default_rng([base_seed, self.epoch])
        self.epoch += 1
        files = [self.files[i] for i in rng.permutation(len(self.files))] if self.train else self.files
        rng = np.random.default_rng([base_seed, self.epoch, wid])
        images, labels = [], []
        for f in files[wid::workers]:
            pf = pq.ParquetFile(f)
            groups = rng.permutation(pf.num_row_groups) if self.train else range(pf.num_row_groups)
            for g in groups:
                table = pf.read_row_group(g, columns=["image", "label"])
                jpegs, ys = table.column("image").combine_chunks().field("bytes"), table.column("label")
                order = rng.permutation(len(ys)) if self.train else range(len(ys))
                for i in order:
                    images.append(self._transform(Image.open(io.BytesIO(jpegs[i].as_py())).convert("RGB"), rng))
                    labels.append(ys[i].as_py())
                    if len(images) == self.batch_size:
                        yield torch.from_numpy(np.stack(images)), torch.tensor(labels, dtype=torch.int32)
                        images, labels = [], []
        if images and not self.train:
            yield torch.from_numpy(np.stack(images)), torch.tensor(labels, dtype=torch.int32)

    def _transform(self, img, rng):
        W, H, s = *img.size, self.size
        if not self.train:
            side = min(W, H) * s / 256  # short side to 256, then the central 224
            box = ((W - side) / 2, (H - side) / 2, (W + side) / 2, (H + side) / 2)
            return np.asarray(img.resize((s, s), Image.BILINEAR, box=box))
        box = random_crop_box(W, H, rng)
        out = np.asarray(img.resize((s, s), Image.BILINEAR, box=box))
        return out[:, ::-1] if rng.random() < 0.5 else out


def random_crop_box(W, H, rng, scale=(0.08, 1.0), ratio=(3 / 4, 4 / 3)):
    """Crop covering 8%-100% of the image with aspect ratio 3/4-4/3 (Szegedy et al. 2014,
    Sec. 6); after 10 misses, the central square."""
    for _ in range(10):
        area = W * H * rng.uniform(*scale)
        r = math.exp(rng.uniform(math.log(ratio[0]), math.log(ratio[1])))
        w, h = round(math.sqrt(area * r)), round(math.sqrt(area / r))
        if 0 < w <= W and 0 < h <= H:
            x, y = rng.integers(0, W - w + 1), rng.integers(0, H - h + 1)
            return (x, y, x + w, y + h)
    side = min(W, H)
    return ((W - side) // 2, (H - side) // 2, (W + side) // 2, (H + side) // 2)
