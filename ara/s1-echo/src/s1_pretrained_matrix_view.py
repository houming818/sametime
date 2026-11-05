"""Fixed eight-position full-embedding matrix views; no token-dimension slicing."""
import torch


def matrix_source_indices(device=None):
    positions = torch.arange(8, device=device)
    return torch.stack([positions] * 4 + [positions ^ 1, positions ^ 2,
                       positions ^ 4, 7 - positions], dim=1)


def matrix_coefficients(device=None):
    position = torch.arange(1, 9, device=device, dtype=torch.float32)[:, None]
    frequencies = torch.tensor([1.0, 0.5, 0.25, 0.125], device=device)[None, :]
    angle = position * frequencies
    raw = torch.cat((torch.ones(8, 4, device=device), torch.sin(angle[:, :2]),
                     torch.cos(angle[:, 2:])), dim=1)
    return raw * (8.0 ** 0.5 / raw.norm(dim=1, keepdim=True).clamp_min(1e-12))


def matrix_leaf_view(token_hidden, mode):
    if token_hidden.ndim != 3 or token_hidden.shape[1] != 8:
        raise ValueError("expected [batch, 8 positions, embedding dimensions]")
    if mode == "original":
        return token_hidden
    if mode not in ("constant", "sincos"):
        raise ValueError("unknown matrix view")
    indices = matrix_source_indices(token_hidden.device)
    coefficients = (matrix_coefficients(token_hidden.device) if mode == "sincos"
                    else torch.ones(8, 8, device=token_hidden.device))
    matrix = token_hidden[:, indices, :]
    return (matrix * coefficients[None, :, :, None]).sum(dim=2) / 8
