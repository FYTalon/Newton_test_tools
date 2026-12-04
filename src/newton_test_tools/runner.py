"""Run independent adapters and recompute comparison reports from their files."""

from __future__ import annotations

import hashlib
import os
import shutil
import signal
import subprocess
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean
from typing import Any
from zipfile import ZipFile

from .accuracy import compare_accuracy
from .conservation import compare_conservation, summarize_conservation_trials
from .diagnostics import tgv_sample_frames
from .extended_accuracy import SPECTRUM, compare_box, compare_particles, compare_tgv
from .gpu import sample_gpu_memory, select_timed_memory
from .monitor import performance_metrics
from .protocol import (
    REQUEST_FORMAT,
    RESULT_FORMAT,
    case_protocol,
    check_runtime,
    load_suite,
    metric_kind,
    particle_error_scales,
    positive_int,
    read_json,
    reference_case,
    scene_root,
    validate_trace,
    write_json,
)

_COMPARISON_FORMAT: str = "sim-bench-comparison-v2"
_REPEATABILITY_IDENTITY: tuple[str, ...] = (
    "device_uuid",
    "engine_version",
    "checkout_commit",
    "example_sha256",
    "manifest_sha256",
)
_PHYSICAL_COUNTS: tuple[str, ...] = (
    "world_count",
    "body_count",
    "joint_count",
    "joint_dof_count",
    "particle_count",
    "collidable_shape_count",
)


def _sha256(path: Path) -> str:
    with path.open("rb") as source:
        digest = hashlib.sha256()
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): _sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path != root / "hashes.json"
    }


def compare_trajectories(
    case: dict[str, Any], frames: int, candidate: dict[str, Any], reference: dict[str, Any]
) -> dict[str, Any]:
    validate_trace(reference, case, frames)
    validate_trace(candidate, case, frames)
    floors = case["normalization_floor"]
    return compare_accuracy(
        candidate,
        reference,
        force_floor_N=floors["force_N"],
        torque_floor_Nm=floors["torque_com_Nm"],
        position_floor_m=floors.get("position_m"),
        linear_velocity_floor_mps=floors.get("linear_velocity_mps"),
        angular_velocity_floor_radps=floors.get("angular_velocity_radps"),
        kinematic_scales=case.get("kinematic_scales"),
    )


def _read_report(directory: Path, case: dict[str, Any], mode: str, protocol: dict[str, Any]) -> dict[str, Any]:
    result = read_json(directory / "report.json")
    if result["format"] != RESULT_FORMAT or result["case"] != case["id"] or result["mode"] != mode:
        raise ValueError(f"adapter result does not match the request in {directory}")
    if not isinstance(result["engine"], str) or not result["engine"].strip():
        raise ValueError(f"adapter did not identify its engine in {directory}")
    check_runtime({"case": case, "mode": mode, "protocol": protocol}, result["runtime"])
    return result


def _mode_directory(root: Path, case: dict[str, Any], mode: str) -> Path:
    return root / case["id"] / mode


def _roles(case: dict[str, Any]) -> tuple[str, ...]:
    return ("candidate",) if metric_kind(case) == "tgv" else ("reference", "candidate")


def _trial_directory(root: Path, case: dict[str, Any], mode: str, role: str, number: int, repetitions: int) -> Path:
    trial_case = reference_case(case) if role == "reference" else case
    path = _mode_directory(root, trial_case, mode) / role
    return path / f"run-{number}" if mode == "accuracy" or repetitions > 1 else path


def _read_accuracy(root: Path, case: dict[str, Any], protocol: dict[str, Any]) -> dict[str, Any]:
    captures = {}
    sides = {}
    for role in ("reference", "candidate"):
        repetition_hashes: list[str] = []
        for i in range(1, protocol["repetitions"] + 1):
            directory = root / role / f"run-{i}"
            report = _read_report(directory, case, "accuracy", protocol)
            path = directory / "trajectory.json"
            capture = read_json(path)
            validate_trace(capture, case, protocol["num_frames"])
            if report["metrics"]["completed_frames"] != protocol["num_frames"]:
                raise ValueError(f"adapter did not complete the declared frames in {directory}")
            repetition_hashes.append(_sha256(path))
            if i == 1:
                sides[role] = report
                captures[role] = capture
            elif report["engine"] != sides[role]["engine"] or any(
                report["runtime"].get(field) != sides[role]["runtime"].get(field) for field in _REPEATABILITY_IDENTITY
            ):
                raise ValueError(f"engine or runtime changed between repetitions in {directory}")
        sides[role]["repeatability"] = {
            "runs": len(repetition_hashes),
            "identical_trajectory": len(set(repetition_hashes)) == 1 if len(repetition_hashes) > 1 else None,
        }
    if sides["reference"]["runtime"]["device_uuid"] != sides["candidate"]["runtime"]["device_uuid"]:
        raise ValueError("accuracy results came from different devices")
    result = compare_trajectories(case, protocol["num_frames"], captures["candidate"], captures["reference"])
    return {**result, "engines": sides}


def _diagnostic_count(case: dict[str, Any], frames: int, sample_frames: tuple[int, ...] | None) -> int:
    if sample_frames is not None:
        return len(sample_frames)
    return frames * (case["substeps"] if metric_kind(case) == "conservation" else 1) + 1


def _read_diagnostic_accuracy(
    root: Path,
    case: dict[str, Any],
    protocol: dict[str, Any],
    *,
    save_event_details: bool = False,
    scoring_metrics: bool = False,
    aligned_metrics: bool = False,
) -> dict[str, Any]:
    kind = metric_kind(case)
    frames, repetitions = protocol["num_frames"], protocol["repetitions"]
    sides = {}
    dt = case["frame_dt_seconds"]
    sample_frames = (
        tgv_sample_frames(frames, dt, protocol["sample_dt_star"])
        if kind == "tgv" and "sample_dt_star" in protocol
        else None
    )
    expected = _diagnostic_count(case, frames, sample_frames)
    gpu_seen = None
    for role in _roles(case):
        runs = []
        for number in range(1, repetitions + 1):
            directory = _trial_directory(root, case, "accuracy", role, number, repetitions)
            trial_case = reference_case(case) if role == "reference" else case
            report = _read_report(directory, trial_case, "accuracy", protocol)
            count = len(list((directory / "samples").glob("*.npz")))
            if report["metrics"]["completed_frames"] != frames or count != expected:
                raise ValueError(f"incomplete {kind} accuracy capture in {directory}")
            device = report["runtime"]["device_uuid"]
            if gpu_seen is not None and device != gpu_seen:
                raise ValueError("accuracy results came from different devices")
            gpu_seen = device
            if runs and (
                report["engine"] != runs[0]["engine"]
                or any(report["runtime"].get(key) != runs[0]["runtime"].get(key) for key in _REPEATABILITY_IDENTITY)
            ):
                raise ValueError(f"engine or runtime changed between {kind} accuracy trials in {directory}")
            runs.append(report)
        sides[role] = runs
    coupled = case.get("coupled_summary", False)
    full_conservation = kind == "conservation" and case.get("energy_scope") == "full_trajectory"
    count = repetitions if case.get("paired_passes") or coupled or full_conservation else 1

    def compare_trial(number: int) -> dict[str, Any]:
        candidate = _trial_directory(root, case, "accuracy", "candidate", number, repetitions)
        if kind == "tgv":
            spectrum = _mode_directory(root, case, "accuracy") / "spectrum.gdiag"
            return compare_tgv(candidate, frames, dt, spectrum, sample_frames=sample_frames)
        reference = _trial_directory(root, case, "accuracy", "reference", number, repetitions)
        if kind == "conservation":
            return compare_conservation(candidate, reference, case, frames, save_event_details=save_event_details)
        if kind == "particles":
            return compare_particles(
                candidate, reference, frames, scales=particle_error_scales(case),
                implicit_rows=not aligned_metrics or case.get("implicit_particle_row_ids", False),
                aligned_metrics=aligned_metrics,
            )
        return compare_box(
            candidate,
            reference,
            frames,
            dt,
            volume=kind == "volume",
            pressure_grid=coupled,
            scoring_metrics=scoring_metrics and coupled,
            aligned_metrics=aligned_metrics and coupled,
        )

    rounds = range(1, count + 1)
    if full_conservation and count > 1:
        # Independent trials read different files. Preserve round order in the report.
        with ThreadPoolExecutor(max_workers=min(count, 3)) as pool:
            results = list(pool.map(compare_trial, rounds))
    else:
        results = [compare_trial(number) for number in rounds]
    summary = 0
    summary_field = {"particles": "x_F", "tgv": "mean_relative_l2"}.get(kind)
    if summary_field is not None and summary_field in results[0]:
        summary = max(range(len(results)), key=lambda index: results[index][summary_field])
    trials: dict[str, Any] = {"trials": results} if count > 1 else {}
    if count > 1 and not full_conservation:
        trials["summary_trial"] = summary + 1
    averaged = summarize_conservation_trials(results) if full_conservation and count > 1 else {}
    return {"metric": kind, **results[summary], **trials, **averaged, "engines": sides}


def _read_performance_trial(directory: Path, case: dict[str, Any], protocol: dict[str, Any]) -> dict[str, Any]:
    report = _read_report(directory, case, "performance", protocol)
    counters = report["metrics"]
    metrics = performance_metrics(
        {"case": case, "protocol": protocol}, counters["timed_frames"], counters["elapsed_seconds"]
    )
    memory = read_json(directory / "gpu-memory.json")
    if memory.get("scope") == "unavailable":
        if memory["peak_bytes"] is not None or memory["sample_count"] != 0:
            raise ValueError("invalid unavailable GPU memory record")
    else:
        positive_int(memory["peak_bytes"], "peak_bytes")
        positive_int(memory["sample_count"], "sample_count")
    if memory["sample_interval_ms"] != protocol["memory_sample_interval_ms"]:
        raise ValueError("GPU memory polling interval differs from the requested interval")
    for field in _PHYSICAL_COUNTS:
        positive_int(report["runtime"]["model_counts"][field], field, minimum=0)
    return {**report, "metrics": metrics, "gpu_memory": memory}


def _performance_totals(trials: list[dict]) -> tuple[int, float]:
    return (
        sum(trial["metrics"]["timed_frames"] for trial in trials),
        sum(trial["metrics"]["elapsed_seconds"] for trial in trials),
    )


def _performance_markdown(trials: list[dict]) -> str:
    lines = [
        f"# {trials[0]['case']} · 性能",
        "",
        "| 轮次 | 计时帧数 | 耗时 (s) | FPS | 计时窗口峰值显存 (MiB) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]

    def mib(size: float | None) -> str:
        return "—" if size is None else f"{size / 1024**2:.2f}"

    peaks = []
    for number, trial in enumerate(trials, start=1):
        metrics, memory = trial["metrics"], trial["gpu_memory"]
        peak = memory["peak_bytes"] if memory.get("scope") == "timed" else None
        if peak is not None:
            peaks.append(peak)
        lines.append(
            f"| {number} | {metrics['timed_frames']} | {metrics['elapsed_seconds']:.6f} | "
            f"{metrics['fps']:.2f} | {mib(peak)} |"
        )
    frames, elapsed = _performance_totals(trials)
    mean_peak = fmean(peaks) if len(peaks) == len(trials) else None
    lines.extend([
        f"| 汇总 | {frames} | {elapsed:.6f} | {frames / elapsed:.2f} | {mib(mean_peak)} |",
        "",
        "平均 FPS = 总计时帧数 ÷ 总耗时。平均峰值显存 = 各轮正式计时窗口内的进程显存峰值之和 ÷ 轮数。",
    ])
    if mean_peak is None:
        lines.append("— 表示该轮缺少计时窗口内的显存数据，平均峰值显存待定。")
    return "\n".join(lines) + "\n"


def _performance_means(side: dict[str, Any]) -> tuple[float, float | None]:
    if "mean" in side:
        return side["mean"]["fps"], side["mean"]["gpu_peak_bytes"]
    return side["metrics"]["fps"], side["gpu_memory"]["peak_bytes"]


def _read_performance(
    root: Path,
    case: dict[str, Any],
    protocol: dict[str, Any],
    *,
    legacy_fps: bool = False,
    legacy_frame_summary: bool = False,
) -> dict[str, Any]:
    sides = {}
    reasons: list[str] = []
    memory_reasons: list[str] = []
    require_timed_memory = protocol.get("require_timed_memory", False)
    repetitions = protocol.get("repetitions", 1)
    first_trials = {}
    kind = metric_kind(case)
    for role in _roles(case):
        trial_case = reference_case(case) if role == "reference" else case
        trials = [
            _read_performance_trial(
                _trial_directory(root, case, "performance", role, i, repetitions), trial_case, protocol
            )
            for i in range(1, repetitions + 1)
        ]
        first = trials[0]
        first_trials[role] = first
        for i, trial in enumerate(trials, 1):
            runtime, memory = trial["runtime"], trial["gpu_memory"]
            label = role if repetitions == 1 else f"{role} trial {i}"
            if runtime["device_uuid"] != memory["device_uuid"]:
                reasons.append(f"{label} used a different GPU from the one monitored")
            if memory.get("scope") == "unavailable":
                memory_reasons.append(f"{label} has no NVML process memory samples")
            elif require_timed_memory and memory.get("scope") != "timed":
                memory_reasons.append(f"{label} has no GPU memory samples inside the timed window")
            if runtime["model_counts"]["world_count"] != case["world_count"]:
                reasons.append(f"{label} model world count differs from the case")
            if i > 1 and (
                trial["engine"] != first["engine"]
                or any(runtime.get(field) != first["runtime"].get(field) for field in _REPEATABILITY_IDENTITY)
                or any(
                    runtime["model_counts"][field] != first["runtime"]["model_counts"][field]
                    for field in _PHYSICAL_COUNTS
                )
                or any(memory[field] != first["gpu_memory"][field] for field in ("device_uuid", "driver_version"))
            ):
                reasons.append(f"{label} engine, GPU or workload differs from its first trial")
        if repetitions == 1:
            sides[role] = first
        else:
            peaks = [trial["gpu_memory"]["peak_bytes"] for trial in trials]
            mean = {"gpu_peak_bytes": fmean(peaks) if all(peak is not None for peak in peaks) else None}
            if legacy_frame_summary:
                elapsed = fmean(trial["metrics"]["elapsed_seconds"] for trial in trials)
                mean.update(elapsed_seconds=elapsed, fps=protocol["num_frames"] / elapsed)
            elif legacy_fps:
                mean["fps"] = fmean(trial["metrics"]["fps"] for trial in trials)
            else:
                frames, elapsed = _performance_totals(trials)
                mean["fps"] = frames / elapsed
            sides[role] = {
                "engine": first["engine"],
                "mean": mean,
                "trials": trials,
            }
    candidate_fps, candidate_peak = _performance_means(sides["candidate"])
    if kind == "tgv":
        reference_fps, reference_peak = case["baseline"]["fps"], case["baseline"]["gpu_peak_bytes"]
        sides["reference"] = {
            "engine": "fixed baseline",
            "mean": {"fps": reference_fps, "gpu_peak_bytes": reference_peak},
        }
    else:
        a, b = first_trials["candidate"], first_trials["reference"]
        if (a["gpu_memory"]["device_uuid"], a["gpu_memory"]["driver_version"]) != (
            b["gpu_memory"]["device_uuid"],
            b["gpu_memory"]["driver_version"],
        ):
            reasons.append("GPU or driver differs between the two runs")
        fields = _PHYSICAL_COUNTS if kind in ("rigid", "conservation") else ("world_count", "particle_count")
        for field in fields:
            if a["runtime"]["model_counts"][field] != b["runtime"]["model_counts"][field]:
                reasons.append(f"runtime model {field} differs")
        reference_fps, reference_peak = _performance_means(sides["reference"])
    return {
        "case": case["id"],
        "engines": sides,
        "fps_ratio": None if reasons else candidate_fps / reference_fps,
        "gpu_peak_ratio": None if reasons or memory_reasons else candidate_peak / reference_peak,
        "reasons": reasons,
        **({"gpu_memory_reasons": memory_reasons} if require_timed_memory or memory_reasons else {}),
    }


def _read_comparison(
    root: Path, plan: dict[str, Any], *, save_event_details: bool = False, legacy_frame_summary: bool = False
) -> dict[str, Any]:
    rows = []
    legacy_fps = plan.get("comparison_version", 1) == 1
    scoring_metrics = plan.get("comparison_version", 1) >= 3
    for case in plan["cases"]:
        row: dict[str, Any] = {"case": case["id"]}
        if not legacy_fps:
            row["protocol"] = {mode: case_protocol(plan, case, mode) for mode in plan["modes"]}
        for mode in plan["modes"]:
            protocol = case_protocol(plan, case, mode)
            if mode == "performance":
                row[mode] = _read_performance(
                    root,
                    case,
                    protocol,
                    legacy_fps=legacy_fps,
                    legacy_frame_summary=legacy_frame_summary,
                )
            elif metric_kind(case) == "rigid":
                row[mode] = _read_accuracy(_mode_directory(root, case, mode), case, protocol)
            else:
                row[mode] = _read_diagnostic_accuracy(
                    root, case, protocol, save_event_details=save_event_details, scoring_metrics=scoring_metrics,
                    aligned_metrics=plan.get("comparison_version", 1) >= 4,
                )
        rows.append(row)
    by_case = {row["case"]: row for row in rows}
    for case in plan["cases"]:
        if metric_kind(case) != "volume" or not case.get("coupled_summary"):
            continue
        second = by_case[case["id"]]
        first = by_case.get(reference_case(case)["id"], {})
        if "performance" not in first or "performance" not in second:
            continue
        versions = (first["performance"], second["performance"])
        fps = fmean(_performance_means(version["engines"]["candidate"])[0] for version in versions)
        reference_fps, _ = _performance_means(versions[0]["engines"]["reference"])
        second["coupled_performance"] = {
            "candidate_fps": fps,
            "reference_fps": reference_fps,
            "fps_ratio": None if any(version["reasons"] for version in versions) else fps / reference_fps,
        }
        if scoring_metrics:
            peaks = [_performance_means(version["engines"]["candidate"])[1] for version in versions]
            candidate_peak = fmean(peaks) if all(peak is not None for peak in peaks) else None
            _, reference_peak = _performance_means(versions[0]["engines"]["reference"])
            memory_invalid = any(version["reasons"] or version.get("gpu_memory_reasons") for version in versions)
            second["coupled_performance"].update(
                candidate_mean_peak_bytes=candidate_peak,
                reference_mean_peak_bytes=reference_peak,
                gpu_peak_ratio=None if memory_invalid else candidate_peak / reference_peak,
                version_reduction="mean",
            )
    return {
        "format": "sim-bench-comparison-v1"
        if legacy_fps
        else "sim-bench-comparison-v3"
        if scoring_metrics
        else _COMPARISON_FORMAT,
        "protocol": plan["protocol"],
        "cases": rows,
    }


def _markdown(report: dict[str, Any]) -> str:
    def number(value: float | None) -> str:
        return "NA" if value is None else f"{value:.8g}"

    lines = ["# 仿真评测结果", ""]
    first = report["cases"][0]
    protocols = first.get("protocol", {})
    uniform = all(row.get("protocol", {}) == protocols for row in report["cases"])
    if uniform and "accuracy" in first:
        accuracy = protocols.get("accuracy", report["protocol"]["accuracy"])
        if "sample_dt_star" in accuracy:
            lines.append(
                f"精度每端推进 {accuracy['num_frames']} 帧，按无量纲间隔 "
                f"{accuracy['sample_dt_star']:g} 选择采样帧，独立运行 {accuracy['repetitions']} 次。"
            )
        else:
            lines.append(f"精度每端采集 {accuracy['num_frames']} 帧，独立运行 {accuracy['repetitions']} 次。")
    if uniform and "performance" in first:
        performance = protocols.get("performance", report["protocol"]["performance"])
        trials = performance.get("repetitions", 1)
        if "num_frames" in performance:
            length = f"每次预热后严格计时 {performance['num_frames']} 帧"
        else:
            length = f"每次目标计时 {performance['duration_seconds']:g} 秒"
        lines.append(f"性能每端独立运行 {trials} 次，{length}。")
    if "performance" in first:
        lines.append("FPS 为各轮总帧数除以总耗时。显存为各轮进程峰值的算术平均，单位为 MiB。")
    rigid_fields = [("x_C", "x_C"), ("x_D", "x_D"), ("x_K", "x_K")]
    if any("x" in row.get("accuracy", {}) for row in report["cases"]):
        rigid_fields.extend((("orientation_relative_max", "测地角 / π"), ("x", "x")))
    columns = [
        "场景",
        *(title for _, title in rigid_fields),
        "候选 FPS",
        "参考 FPS",
        "FPS 比",
        "候选显存",
        "参考显存",
        "显存比",
    ]
    lines.extend(
        [
            "",
            "| " + " | ".join(columns) + " |",
            "| --- |" + " ---: |" * (len(columns) - 1),
        ]
    )
    notes = []
    for row in report["cases"]:
        accuracy, performance = row.get("accuracy", {}), row.get("performance")
        cells = [row["case"], *(number(accuracy.get(key)) for key, _ in rigid_fields)]
        if performance is None:
            cells.extend(["NA"] * 6)
        else:
            (a_fps, a_peak), (b_fps, b_peak) = (
                _performance_means(performance["engines"][role]) for role in ("candidate", "reference")
            )
            cells.extend(
                [
                    number(a_fps),
                    number(b_fps),
                    number(performance["fps_ratio"]),
                    number(a_peak / 1024**2 if a_peak is not None else None),
                    number(b_peak / 1024**2 if b_peak is not None else None),
                    number(performance["gpu_peak_ratio"]),
                ]
            )
            notes.extend(f"- {row['case']} · {reason}" for reason in performance["reasons"])
            notes.extend(f"- {row['case']} · {reason}" for reason in performance.get("gpu_memory_reasons", []))
        if combined := row.get("coupled_performance"):
            notes.append(
                f"- 流固耦合两版本平均 {number(combined['candidate_fps'])} FPS，"
                f"Newton {number(combined['reference_fps'])} FPS，FPS 比 {number(combined['fps_ratio'])}。"
                "各版本显存见表。"
            )
        lines.append("| " + " | ".join(cells) + " |")
    extended = [row for row in report["cases"] if row.get("accuracy", {}).get("metric") not in (None, "conservation")]
    if extended:
        lines.extend(["", "| 扩展场景 | 精度指标 |", "| --- | --- |"])
        for row in extended:
            result = row["accuracy"]
            fields = {
                "particles": {key: result[key] for key in ("x_F", "x_p", "x_v")}
                if "x_F" in result
                else result.get("max_relative_rms"),
                "pressure_cube": {
                    key: result[key]
                    for key in ("floor_pressure_relative_error", "cube_center_mean_relative_error")
                    if key in result
                },
                "volume": {
                    key: result[key]
                    for key in ("candidate_mean_volume_loss_fraction", "reference_mean_volume_loss_fraction")
                    if key in result
                },
                "tgv": {
                    key: result[key]
                    for key in ("energy_relative_l2", "dissipation_relative_l2", "mean_relative_l2")
                    if key in result
                },
            }[result["metric"]]
            metrics = "，".join(f"{key}={number(value)}" for key, value in fields.items())
            lines.append(f"| {row['case']} | {metrics} |")
    conservation = [row for row in report["cases"] if row.get("accuracy", {}).get("metric") == "conservation"]
    if conservation:
        lines.extend(
            [
                "",
                "## 十万自由度物理指标",
                "",
                "列出双方归一化指标；穿透深度和负法向力的括号内同时列出物理量。多次试验使用各端指标均值。"
                "Newton 基准不大于记录阈值的分量按规则排除，比值列显示 —；实际值仍保留，排除不代表数据缺失。",
                "",
                "| 场景 | 指标 | 参评引擎 | Newton | 参评 / Newton | 计分状态 |",
                "| --- | --- | ---: | ---: | ---: | --- |",
            ]
        )
        for row in conservation:
            result = row["accuracy"]
            values = result.get("trial_means") or result
            scales = result.get("reference_scales", {})
            floor = result.get("newton_denominator_floor")
            for field, ratio in result["ratios"].items():
                actual, expected = (values[role].get(field) for role in ("candidate", "reference"))
                cells = [number(actual), number(expected)]
                scale, unit = {
                    "mean_penetration_over_length": (scales.get("L"), "m"),
                    "negative_normal_peak_over_force": (scales.get("F_ref"), "N"),
                }.get(field, (None, None))
                if scale is not None:
                    cells = [
                        text + f"（{number(value * scale)} {unit}）" if value is not None else text
                        for text, value in zip(cells, (actual, expected), strict=True)
                    ]
                if expected is None:
                    status = "数据缺失或无有效采样阶段"
                elif floor is not None and abs(expected) <= floor:
                    status = f"排除：Newton ≤ {number(floor)}"
                elif actual is None:
                    status = "数据缺失或无有效采样阶段"
                else:
                    status = "参与计分" if ratio is not None else "比值未定义"
                lines.append(
                    "| "
                    + " | ".join((row["case"], field, *cells, number(ratio) if ratio is not None else "—", status))
                    + " |"
                )
    if notes:
        lines.extend(["", *notes])
    return "\n".join(lines) + "\n"


def _run_adapter(command: list[str], request: dict[str, Any], directory: Path, timeout: float) -> None:
    directory.mkdir(parents=True, exist_ok=False)
    request_path = directory / "request.json"
    write_json(request_path, request)
    log = directory / "worker.log"
    argv = [*command, "--request", str(request_path), "--output", str(directory)]
    deadline = time.monotonic() + timeout
    memory = None
    with (
        log.open("wb") as output,
        subprocess.Popen(
            argv, stdout=output, stderr=subprocess.STDOUT, start_new_session=(os.name == "posix")
        ) as process,
    ):
        try:
            if request["mode"] == "performance":
                memory = sample_gpu_memory(
                    process,
                    selector=request["gpu_devices"][0],
                    interval_ms=request["protocol"]["memory_sample_interval_ms"],
                    deadline=deadline,
                    log=log,
                )
            code = process.wait(timeout=max(0.0, deadline - time.monotonic()))
        except BaseException:
            if process.poll() is None:
                if os.name == "posix":
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    process.kill()
                process.wait()
            raise
    if code != 0:
        raise RuntimeError(f"adapter exited with code {code}; see {log}")
    if memory is not None:
        if memory["sample_count"] == 0 or memory["peak_bytes"] <= 0:
            memory.update(scope="unavailable", peak_bytes=None)
            write_json(directory / "gpu-memory.json", memory)
            return
        metrics = read_json(directory / "report.json")["metrics"]
        write_json(directory / "gpu-memory.json", select_timed_memory(memory, metrics.get("timing_window")))


def _capture_trials(
    plan: dict[str, Any], role: str,
) -> Iterator[tuple[dict[str, Any], str, int, dict[str, Any]]]:
    seen = {}
    for case in plan["cases"]:
        if role not in _roles(case):
            continue
        trial_case = reference_case(case) if role == "reference" else case
        trials = []
        for mode in plan["modes"]:
            protocol = case_protocol(plan, case, mode)
            key = (trial_case["id"], mode)
            if key in seen:
                if seen[key] != (trial_case, protocol):
                    raise ValueError(f"inconsistent configuration for shared case {key}")
                continue
            seen[key] = trial_case, protocol
            repetitions = protocol.get("repetitions", 1)
            trials.extend((trial_case, mode, number, protocol) for number in range(1, repetitions + 1))
        if case.get("paired_passes"):
            trials.sort(key=lambda trial: trial[2])
        yield from trials


def _check_capture_trial(
    directory: Path, case: dict[str, Any], mode: str, protocol: dict[str, Any],
) -> dict[str, Any] | None:
    """Check raw trial data and return the validated measurements for a performance trial."""
    if mode == "performance":
        trial = _read_performance_trial(directory, case, protocol)
        memory = trial["gpu_memory"]
        if trial["runtime"]["device_uuid"] != memory["device_uuid"]:
            raise ValueError(f"worker and memory monitor used different GPUs in {directory}")
        if trial["runtime"]["model_counts"]["world_count"] != case["world_count"]:
            raise ValueError(f"worker model world count differs from the case in {directory}")
        return trial
    report = _read_report(directory, case, mode, protocol)
    frames = protocol["num_frames"]
    if report["metrics"]["completed_frames"] != frames:
        raise ValueError(f"incomplete accuracy trial in {directory}")
    kind = metric_kind(case)
    if kind == "rigid":
        validate_trace(read_json(directory / "trajectory.json"), case, frames)
        return
    sample_frames = (tgv_sample_frames(frames, case["frame_dt_seconds"], protocol["sample_dt_star"])
                     if kind == "tgv" and "sample_dt_star" in protocol else None)
    count = _diagnostic_count(case, frames, sample_frames)
    samples = {path.name for path in (directory / "samples").glob("*.npz") if path.is_file()}
    if not (directory / "model.npz").is_file() or samples != {f"{i:06d}.npz" for i in range(count)}:
        raise ValueError(f"incomplete diagnostic capture in {directory}")


def _capture_request(plan: dict[str, Any], case: dict[str, Any], mode: str, protocol: dict[str, Any]) -> dict[str, Any]:
    request = {"format": REQUEST_FORMAT, "case": case, "mode": mode, "protocol": protocol, "gpu_devices": [plan["gpu"]]}
    if metric_kind(case) == "volume" and "reference_snapshot" in plan:
        request["reference_snapshot"] = plan["reference_snapshot"]
    return request


def run(
    output: Path, plan: dict[str, Any], role: str, command: list[str], gpu: str, timeout: float, *, scene_archive: Path,
) -> None:
    """Collect the selected engine's trials."""
    trials = list(_capture_trials(plan, role))
    if not trials:
        raise ValueError(f"the selected cases have no {role} trials")
    output = output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    plan = {**plan, "capture_role": role, "commands": {role: command}, "gpu": gpu}
    if any(metric_kind(case) == "volume" for case, _, _, _ in trials):
        snapshot = output / "sealed_initial_state.npz"
        member = "newton/assets/datasets/coupled_water_cube/initial_state.npz"
        with ZipFile(scene_archive) as archive:
            with archive.open(member) as src, snapshot.open("xb") as dst:
                shutil.copyfileobj(src, dst)
        plan["reference_snapshot"] = str(snapshot)
    write_json(output / "run.json", plan)
    scenes = scene_root(output, plan)
    performance_trials = []
    for case, mode, number, protocol in trials:
        repetitions = protocol.get("repetitions", 1)
        directory = _trial_directory(scenes, case, mode, role, number, repetitions)
        request = _capture_request(plan, case, mode, protocol)
        if mode == "accuracy" and metric_kind(case) == "tgv" and number == 1:
            root = _mode_directory(scenes, case, mode)
            root.mkdir(parents=True)
            shutil.copyfile(SPECTRUM, root / "spectrum.gdiag")
        print(f"{case['id']} {mode} {role} ({number}/{repetitions})", flush=True)
        _run_adapter(command, request, directory, timeout)
        measured = _check_capture_trial(directory, case, mode, protocol)
        if measured is not None:
            performance_trials.append(measured)
            if number == repetitions:
                report_path = _mode_directory(scenes, case, mode) / role / "report.md"
                with report_path.open("x", encoding="utf-8") as stream:
                    stream.write(_performance_markdown(performance_trials))
                performance_trials.clear()
    if "comparison_reference" in plan:
        from .comparison import write_comparison

        write_comparison(output, plan)
    write_json(output / "hashes.json", _file_hashes(output))


def verify(output: Path) -> None:
    """Check raw captures or reproduce an archived paired report offline."""

    if read_json(output / "hashes.json") != _file_hashes(output):
        raise ValueError("run artifacts differ from hashes.json")
    plan = load_suite(output / "run.json")
    if not plan["modes"] or any(mode not in ("accuracy", "performance") for mode in plan["modes"]):
        raise ValueError("saved run has invalid modes")
    if "comparison_candidate" in plan:
        from .comparison import verify_comparison

        verify_comparison(output, plan)
        return
    if "capture_role" in plan:
        role = plan["capture_role"]
        if role not in ("reference", "candidate") or set(plan["commands"]) != {role}:
            raise ValueError("invalid capture role or command")
        trials = list(_capture_trials(plan, role))
        if not trials:
            raise ValueError(f"the saved run has no {role} trials")
        scenes = scene_root(output, plan)
        for case, mode, number, protocol in trials:
            directory = _trial_directory(scenes, case, mode, role, number, protocol.get("repetitions", 1))
            if mode == "accuracy" and metric_kind(case) == "tgv":
                if not (_mode_directory(scenes, case, mode) / "spectrum.gdiag").is_file():
                    raise ValueError("the recorded TGV spectrum is missing")
            if read_json(directory / "request.json") != _capture_request(plan, case, mode, protocol):
                raise ValueError(f"saved worker request differs from run.json in {directory}")
            _check_capture_trial(directory, case, mode, protocol)
        if "comparison_reference" in plan:
            from .comparison import verify_comparison

            verify_comparison(output, plan)
        return
    expected = read_json(output / "report.json")
    # The original fixed-frame release used v1 with a per-trial mean duration.
    legacy_frame_summary = (
        expected["format"] == "sim-bench-comparison-v1"
        and "num_frames" in plan["protocol"]["performance"]
        and any(
            "elapsed_seconds" in side.get("mean", {})
            for row in expected["cases"]
            for side in row.get("performance", {}).get("engines", {}).values()
        )
    )
    report = _read_comparison(scene_root(output, plan), plan, legacy_frame_summary=legacy_frame_summary)
    if report != expected:
        raise ValueError("recomputed comparison differs from the saved report")
