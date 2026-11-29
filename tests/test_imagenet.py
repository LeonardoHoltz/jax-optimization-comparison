"""ImageNet loader and GoogLeNet on a fake dataset with the Hugging Face parquet schema.
Also a helper to build that fake set for smoke runs:
    pixi run python tests/test_imagenet.py /some/dir"""
import io
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image


def make_fake_imagenet(root, n_train=48, n_val=21, files=3):
    rng = np.random.default_rng(0)
    (root / "data").mkdir(parents=True, exist_ok=True)
    for split, n in (("train", n_train), ("validation", n_val)):
        for f, rows in enumerate(np.array_split(np.arange(n), files)):
            images = []
            for _ in rows:
                w, h = rng.integers(150, 400, 2)
                buf = io.BytesIO()
                Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(buf, "JPEG")
                images.append({"bytes": buf.getvalue(), "path": None})
            table = pa.table({"image": images, "label": (rows % 1000).astype(np.int64)})
            pq.write_table(table, root / "data" / f"{split}-{f:05d}-of-{files:05d}.parquet", row_group_size=5)


def test_loader_and_model(tmp_path):
    import jax
    import jax.numpy as jnp
    from optim_env.datasets.imagenet import ImageNetDataModule
    from optim_env.jax_env.models.googlenet import GoogLeNet

    make_fake_imagenet(tmp_path)
    dm = ImageNetDataModule("imagenet", tmp_path, 1000, batch_size=4, seed=0, num_workers=2)

    labels = np.concatenate([y for _, y in dm.get_val_loader(dm.get_val_ds())])
    assert sorted(labels) == list(range(21))  # every val image exactly once across workers

    train = dm.get_train_loader(dm.get_train_ds())
    epochs = [[tuple(y) for _, y in train] for _ in range(2)]
    x, y = next(iter(train))
    assert x.shape == (4, 224, 224, 3) and x.dtype == np.uint8 and y.dtype == np.int32
    assert epochs[0] != epochs[1]  # reshuffled each epoch

    model = GoogLeNet()
    params = model.init(jax.random.PRNGKey(0), jnp.zeros((1, 224, 224, 3)))
    assert model.apply(params, x).shape == (4, 1000)
    main, aux1, aux2 = model.apply(params, x, deterministic=False, rngs={"dropout": jax.random.PRNGKey(1)})
    assert main.shape == aux1.shape == aux2.shape == (4, 1000)
    # Without aux heads, every remaining layer is one DUST can estimate.
    no_aux = GoogLeNet(aux_logits=False).init(jax.random.PRNGKey(0), jnp.zeros((1, 224, 224, 3)))
    assert not any("AuxHead" in k for k in no_aux["params"])


if __name__ == "__main__":
    from pathlib import Path
    make_fake_imagenet(Path(sys.argv[1]))
