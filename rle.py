import numpy as np

def decode_rle(rle, height, width):
    mask = np.zeros(int(height) * int(width), dtype=np.uint8)
    if rle is None or (isinstance(rle, float) and np.isnan(rle)):
        return mask.reshape((int(height), int(width)), order="F")
    text = str(rle).strip()
    if not text:
        return mask.reshape((int(height), int(width)), order="F")
    values = np.asarray(text.split(), dtype=np.int64)
    if len(values) % 2:
        raise ValueError("RLE must contain start-length pairs.")
    starts, lengths = values[0::2] - 1, values[1::2]
    ends = starts + lengths
    if np.any(starts < 0) or np.any(lengths <= 0) or np.any(ends > int(height)*int(width)):
        raise ValueError("Invalid or out-of-bounds RLE.")
    for start, end in zip(starts, ends):
        mask[start:end] = 1
    return mask.reshape((int(height), int(width)), order="F")

def encode_rle(mask):
    mask = np.asarray(mask, dtype=np.uint8)
    if mask.ndim != 2:
        raise ValueError("Expected a 2D mask.")
    pixels = mask.reshape(-1, order="F")
    padded = np.concatenate(([0], pixels, [0]))
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    starts, lengths = changes[0::2] + 1, changes[1::2] - changes[0::2]
    return " ".join(map(str, np.column_stack((starts, lengths)).ravel()))
