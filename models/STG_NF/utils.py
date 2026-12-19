def split_feature(tensor, type="split"):
    """Split channels into two halves ("split": first/second half, "cross": even/odd channels).
    A half with a single channel is squeezed to 3D, as in the original code."""
    C = tensor.size(1)
    if type == "split":
        return tensor[:, : C // 2, ...].squeeze(dim=1), tensor[:, C // 2:, ...].squeeze(dim=1)
    return tensor[:, 0::2, ...].squeeze(dim=1), tensor[:, 1::2, ...].squeeze(dim=1)
