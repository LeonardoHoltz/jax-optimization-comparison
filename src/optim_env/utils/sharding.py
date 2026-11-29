import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec


class DataParallel:
    """Data parallelism over every visible GPU (pick them with the `gpus` config key).
    Batches are split along their first axis and the weights are copied to every GPU;
    jit then runs each GPU on its slice and sums gradients and losses across them."""

    def __init__(self):
        mesh = Mesh(jax.devices(), ("data",))
        self.n = mesh.size
        self.split = NamedSharding(mesh, PartitionSpec("data"))
        self.copy = NamedSharding(mesh, PartitionSpec())

    def put_batch(self, batch):
        # A batch that doesn't divide evenly (an epoch's last one) is copied whole to each GPU.
        return jax.device_put(batch, self.split if len(batch[0]) % self.n == 0 else self.copy)

    def replicate(self, tree):
        return jax.device_put(tree, self.copy)
