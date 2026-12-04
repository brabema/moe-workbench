"""Write split GGUF sets for tests, in the llama-gguf-split layout (on top of gguf_build).

Every part is a complete GGUF in the standard layout. Part 1 carries every KV pair plus
split.no (u16), split.count (u16) and split.tensors.count (i32), appended at the end like
llama-gguf-split does (split_at puts them elsewhere, as in the Unsloth GLM-5.3 files);
later parts carry only those three keys plus their own tensor infos and data, offsets
relative to their own data section. first_empty=True leaves part 1 without tensors
(--no-tensor-first-split). File names: "<prefix>-%05d-of-%05d.gguf".
"""
import os

import gguf_build as gb

SPLIT_ORDER = ("split.no", "split.count", "split.tensors.count")


def part_name(prefix, number, count):
    """File name of part number (1-based)."""
    return f"{prefix}-{number:05d}-of-{count:05d}.gguf"


def split_kvs(index, count, total, order=SPLIT_ORDER):
    """The three split keys of part index (0-based)."""
    vals = {"split.no": (gb.U16, index), "split.count": (gb.U16, count),
            "split.tensors.count": (gb.I32, total)}
    return [(k,) + vals[k] for k in order]


def partition(tensors, n_parts, first_empty=False):
    """Consecutive groups of tensors, one per part (part 1 empty with first_empty)."""
    groups = [[]] if first_empty else []
    rest = n_parts - len(groups)
    assert 0 < rest <= len(tensors), (n_parts, len(tensors))
    size, extra = divmod(len(tensors), rest)
    i = 0
    for k in range(rest):
        n = size + (1 if k < extra else 0)
        groups.append(list(tensors[i:i + n]))
        i += n
    return groups


def build_split(kvs, tensors, n_parts=3, first_empty=False, groups=None, alignment=32,
                part_alignment=32, pad_tail=True, split_at=None, total=None, part_kvs=None):
    """List of part bytes.

    kvs / alignment: part 1's metadata and padding (pass general.alignment in kvs when it is
    not 32, as for gguf_build.build). part_alignment: padding of the later parts (they get a
    general.alignment key when it is not 32). groups: explicit tensors per part. pad_tail
    applies to the last part only. total overrides split.tensors.count; part_kvs[i] replaces
    the split keys of part i (to build broken sets).
    """
    groups = partition(tensors, n_parts, first_empty) if groups is None else groups
    count = len(groups)
    total = sum(len(g) for g in groups) if total is None else total
    out = []
    for i, group in enumerate(groups):
        split = split_kvs(i, count, total)
        if part_kvs is not None and i in part_kvs:
            split = list(part_kvs[i])
        last = i + 1 == count
        if i == 0:
            meta = list(kvs)
            at = len(meta) if split_at is None else split_at
            meta[at:at] = split
            out.append(gb.build(meta, group, alignment=alignment, pad_tail=pad_tail or not last))
        else:
            meta = list(split)
            if part_alignment != 32:
                meta.append(("general.alignment", gb.U32, part_alignment))
            out.append(gb.build(meta, group, alignment=part_alignment, pad_tail=pad_tail or not last))
    return out


def write_split(directory, prefix, kvs, tensors, n_parts=3, **kw):
    """Write the parts into directory; returns (paths, part bytes)."""
    datas = build_split(kvs, tensors, n_parts, **kw)
    paths = []
    for i, data in enumerate(datas, 1):
        p = os.path.join(directory, part_name(prefix, i, len(datas)))
        with open(p, "wb") as f:
            f.write(data)
        paths.append(p)
    return paths, datas
