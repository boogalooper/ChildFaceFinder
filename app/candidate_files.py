"""Selection policy, separate from the decoder's cache signature."""
from image_loader import iter_candidate_files as _iter_images

_SERVICE_SUFFIXES = {'.cull', '.rpd', '.lock'}


def iter_candidate_files(folder, recursive=True):
    result = []
    for path in _iter_images(folder, recursive):
        parts = tuple(p.casefold() for p in path.relative_to(folder).parts[:-1])
        if path.suffix.casefold() in _SERVICE_SUFFIXES:
            continue
        if any(a == 'sidecars' and b == 'cache' for a, b in zip(parts, parts[1:])):
            continue
        result.append(path)
    return result
