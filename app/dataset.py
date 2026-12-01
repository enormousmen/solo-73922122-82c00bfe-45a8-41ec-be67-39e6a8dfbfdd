"""Deterministic built-in labelled dataset and fixed-order batch planning."""

import numpy as np

# 30 samples, 4 features, 2 classes, alternating class labels in a fixed order.
# Row i is (x1, x2, x3, x4, label). Values are hard-coded (not regenerated at
# runtime) so the global sample order is identical on every run / platform.
DATASET = np.array(
    [
        [-1.8214, -1.4335, 0.2070, -0.6970, 0],
        [1.4865, 1.1194, -0.9414, -0.1972, 1],
        [-2.2103, -0.8304, 1.2060, -0.4276, 0],
        [0.8680, 0.7980, -1.3909, 1.5177, 1],
        [-1.9936, -0.2252, 0.6259, -0.2300, 0],
        [0.8629, 1.0533, -1.1211, 1.0823, 1],
        [-1.2030, -0.2474, 0.2509, -0.7502, 0],
        [1.5681, 0.9531, 0.0635, 0.9400, 1],
        [-0.4111, -0.5694, 1.0638, -0.8616, 0],
        [1.4082, 1.5061, -1.3160, 1.4567, 1],
        [-1.0977, 0.4404, 1.0188, -0.4317, 0],
        [1.6903, 0.0912, -0.6015, 0.9549, 1],
        [-0.3144, -1.6838, 1.0067, 0.1203, 0],
        [1.4506, 0.6204, -0.4867, 0.0293, 1],
        [-1.0447, -1.4686, 0.4602, -0.4603, 0],
        [0.8734, 1.2526, -1.2054, 1.2477, 1],
        [-1.7415, 0.4426, 0.3684, -2.0097, 0],
        [1.7675, -0.5818, 0.0052, 2.4825, 1],
        [-1.7720, -1.0730, 0.4514, -1.3378, 0],
        [0.7741, 1.8878, -0.5774, 0.5985, 1],
        [-1.4309, -0.2217, -0.4431, -1.3743, 0],
        [0.5656, 1.1447, 0.3625, 1.4654, 1],
        [-0.5211, 0.2970, 1.0025, -0.5813, 0],
        [2.0137, 0.4727, -0.8808, 0.9859, 1],
        [-1.2498, -1.2093, 0.1529, -1.1023, 0],
        [1.5079, 0.4822, 0.0549, 1.0525, 1],
        [-1.0496, -0.7906, -0.1549, -0.6375, 0],
        [0.4989, 1.1851, -1.7597, 1.6072, 1],
        [-0.3466, 1.2576, -0.4943, -1.3427, 0],
        [1.5408, 1.0024, -0.9855, 0.7472, 1],
    ],
    dtype=np.float64,
)

FEATURES = DATASET[:, :4].copy()
LABELS = DATASET[:, 4].copy()
N_SAMPLES = DATASET.shape[0]
# Fixed batch boundaries over the global sample order: 4 / 5 / 4 samples.
BATCH_BOUNDARIES = ((0, 4), (4, 9), (9, 13), (13, 18), (18, 23), (23, 30))
# Fixed contiguous shards ("record slices") per batch; a shard may be withheld.
# Order within a batch is preserved: shard k covers batch_start + [a, b).
BATCH_SHARDS = (
    ((0, 1), (1, 3), (3, 4)),
    ((0, 2), (2, 4), (4, 5)),
    ((0, 1), (1, 3), (3, 4)),
    ((0, 2), (2, 4), (4, 5)),
    ((0, 2), (2, 4), (4, 5)),
    ((0, 2), (2, 4), (4, 7)),
)


def batch_ids():
    for i in range(len(BATCH_BOUNDARIES)):
        yield i


def batch_range(batch_id: int):
    return BATCH_BOUNDARIES[batch_id]


def batch_shards(batch_id: int):
    return BATCH_SHARDS[batch_id]
