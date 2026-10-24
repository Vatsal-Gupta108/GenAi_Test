import numpy as np
from rle import decode_rle, encode_rle

def test_round_trip():
    rng = np.random.default_rng(42)
    masks = [
        np.zeros((16, 40), dtype=np.uint8),
        (rng.random((16, 40)) > .95).astype(np.uint8),
    ]
    masks[0][3, 8] = 1
    for mask in masks:
        assert np.array_equal(decode_rle(encode_rle(mask), *mask.shape), mask)

if __name__ == "__main__":
    test_round_trip()
    print("RLE tests passed.")
