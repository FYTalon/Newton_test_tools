# SPDX-License-Identifier: Apache-2.0
"""Scope the agreed Newton 1.6 Hydro reference settings to one trial."""

from __future__ import annotations
import __future__

import hashlib
import inspect
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import CodeType, FunctionType
from typing import Any
from unittest.mock import patch


@contextmanager
def hydro_reference(request: dict[str, Any]) -> Iterator[dict[str, Any] | None]:
    if request["case"]["id"] != "nut_bolt_hydro":
        yield None
        return
    from newton._src.geometry import contact_reduction_hydroelastic as reduction
    from newton._src.geometry import sdf_hydroelastic as sdf

    original_capacity = int(sdf._MAX_DETERMINISTIC_ISO_VOXELS)
    settings: dict[str, Any] = {"capacity": original_capacity, "runtime_patch": False}
    if not request["protocol"]["deterministic"]:
        yield settings
        return

    fingerprint = int(sdf._MAX_FACE_FINGERPRINT)
    target_fingerprint = 0x3FFF80
    target_capacity = target_fingerprint // int(sdf.MAX_MC_FACES_PER_VOXEL)
    if fingerprint not in (0x200000, target_fingerprint) or original_capacity != (
        fingerprint // int(sdf.MAX_MC_FACES_PER_VOXEL)
    ) or target_capacity != 838_835:
        raise ValueError("unsupported Newton Hydro fingerprint bounds; expected the v1.6.0 reference layout")
    factory_name = "create_export_hydroelastic_reduced_contacts_kernel"
    original_factory = getattr(reduction, factory_name)
    source = inspect.getsource(original_factory)
    old_key = "contact_data.sort_sub_key = 0x400000 | bin_id"
    new_key = "contact_data.sort_sub_key = 0x7FFF00 | bin_id"
    if (source.count(old_key), source.count(new_key)) not in ((1, 0), (0, 1)):
        raise ValueError("unsupported Newton Hydro anchor export; expected the v1.6.0 reference factory")
    effective_source = source.replace(old_key, new_key)
    settings.update(
        capacity=target_capacity,
        original_capacity=original_capacity,
        anchor_sort_key_base="0x7FFF00",
        runtime_patch=fingerprint != target_fingerprint or source != effective_source,
        patch_scope="trial_process",
        source_files_modified=False,
        factory_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        effective_factory_sha256=hashlib.sha256(effective_source.encode()).hexdigest(),
    )
    with ExitStack() as stack:
        stack.enter_context(patch.object(sdf, "_MAX_FACE_FINGERPRINT", target_fingerprint))
        stack.enter_context(patch.object(sdf, "_MAX_DETERMINISTIC_ISO_VOXELS", target_capacity))
        if source != effective_source:
            # Warp inspects the nested kernel's source at compilation time.
            # Keep a temporary copy alive for the entire trial, never write to
            # the installed Newton package or replace the full Newton module.
            directory = stack.enter_context(TemporaryDirectory(prefix="newton-hydro-reference-"))
            filename = Path(directory) / "export_reference.py"
            filename.write_text(effective_source, encoding="utf-8")
            flags = original_factory.__code__.co_flags & __future__.annotations.compiler_flag
            code = compile(effective_source, str(filename), "exec", flags=flags, dont_inherit=True)
            factory_code = next(item for item in code.co_consts if isinstance(item, CodeType))
            replacement = FunctionType(
                factory_code, original_factory.__globals__, factory_name, original_factory.__defaults__
            )
            replacement.__kwdefaults__ = original_factory.__kwdefaults__
            replacement.__annotations__ = original_factory.__annotations__
            stack.enter_context(patch.object(reduction, factory_name, replacement))
        yield settings
