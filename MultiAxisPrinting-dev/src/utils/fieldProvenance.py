"""Small, geometry-independent provenance helpers for field-derived layers."""

PROVENANCE_KEYS = (
    "generator_axes", "three_axis_field_job", "five_axis_field_job",
    "field_generator_job", "host_build_axis",
)


def generator_axes(dataset):
    """Return a consistent known axis count, or None. Never infer from names.

    field_generator_job is the historical five-axis worker's metadata key.
    Inspect child metadata too, since older VTM roots were not stamped.
    """
    found = set()

    def visit(item):
        if item is None:
            return
        data = item.field_data
        if "generator_axes" in data:
            try:
                value = int(data["generator_axes"][0])
                if value in (3, 5):
                    found.add(value)
            except (ValueError, TypeError, IndexError):
                pass
        for key, axes in (("three_axis_field_job", 3), ("five_axis_field_job", 5),
                          ("field_generator_job", 5)):
            if key in data and len(data[key]) and str(data[key][0]).strip():
                found.add(axes)
        if hasattr(item, "n_blocks"):
            for block in item:
                visit(block)

    visit(dataset)
    if len(found) > 1:
        raise ValueError("Conflicting 3-axis and 5-axis layer provenance. Select a consistent layer collection or choose the planning approach explicitly.")
    return next(iter(found), None)


def copy_field_provenance(source, target):
    """Keep source job metadata on collections and patches, without geometry edits."""
    for key in PROVENANCE_KEYS:
        if key in source.field_data:
            target.field_data[key] = source.field_data[key].copy()
    if hasattr(target, "n_blocks"):
        for block in target:
            if block is not None:
                copy_field_provenance(source, block)
    return target
