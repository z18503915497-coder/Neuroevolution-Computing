# -*- coding: utf-8 -*-
"""Expressiveness bound of the Lab 6 energy (6.2) against the true density contrast."""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from .generative.distributions import get_target
from .lab6_analysis import load_model, load_run
from .utils import resolve_project_path, save_json

OUTPUT = resolve_project_path("实验结果/实验6/分析/Lab6_energy_limits.json")


@dataclass
class BoundCase:
    target: str
    center: list[float]
    bridge: list[float]
    sigma: float
    scale: float
    r_min: float
    r_max: float
    true_logp_center: float
    true_logp_bridge: float
    true_log_ratio: float
    quadratic_center: float
    quadratic_bridge: float
    max_energy_contrast: float
    min_energy_contrast: float
    max_log_density_ratio: float
    deficit_nats: float
    ratio_shortfall_factor: float


def max_energy_contrast(
    center: torch.Tensor,
    bridge: torch.Tensor,
    *,
    scale: float = 3.0,
    r_min: float = -1.0,
    r_max: float = 1.0,
) -> dict:
    """Largest possible E(bridge) - E(center) under |r| <= 1 and r >= r_min."""
    qc = float((center.double() ** 2).sum() / (2.0 * scale**2))
    qb = float((bridge.double() ** 2).sum() / (2.0 * scale**2))
    return {
        "quadratic_center": qc,
        "quadratic_bridge": qb,
        "max_energy_contrast": (qb + r_max) - (qc + r_min),
        "min_energy_contrast": (qb + r_min) - (qc + r_max),
    }


def analyze_case(
    target_name: str,
    center: torch.Tensor,
    bridge: torch.Tensor,
    *,
    scale: float = 3.0,
    r_min: float = -1.0,
    r_max: float = 1.0,
) -> BoundCase:
    target = get_target(target_name)
    center = center.double()
    bridge = bridge.double()
    lp_center = float(target.log_prob(center.unsqueeze(0))[0].item())
    lp_bridge = float(target.log_prob(bridge.unsqueeze(0))[0].item())
    true_ratio = lp_center - lp_bridge
    bounds = max_energy_contrast(
        center, bridge, scale=scale, r_min=r_min, r_max=r_max
    )
    max_contrast = bounds["max_energy_contrast"]
    deficit = true_ratio - max_contrast
    return BoundCase(
        target=target_name,
        center=center.tolist(),
        bridge=bridge.tolist(),
        sigma=float(target.sigma),
        scale=float(scale),
        r_min=float(r_min),
        r_max=float(r_max),
        true_logp_center=lp_center,
        true_logp_bridge=lp_bridge,
        true_log_ratio=true_ratio,
        quadratic_center=bounds["quadratic_center"],
        quadratic_bridge=bounds["quadratic_bridge"],
        max_energy_contrast=max_contrast,
        min_energy_contrast=bounds["min_energy_contrast"],
        max_log_density_ratio=max_contrast,
        deficit_nats=deficit,
        ratio_shortfall_factor=math.exp(deficit),
    )


def observed_energies(model, case: BoundCase) -> dict:
    model.eval()
    center = torch.tensor(case.center, dtype=torch.float32)
    bridge = torch.tensor(case.bridge, dtype=torch.float32)
    zero = torch.zeros(1, 2, dtype=torch.float32)
    with torch.no_grad():
        e_center = float(model(center.unsqueeze(0))[0].item())
        e_bridge = float(model(bridge.unsqueeze(0))[0].item())
        e_zero = float(model(zero)[0].item())
    center_lower_bound = case.quadratic_center + case.r_min
    center_upper_bound = case.quadratic_center + case.r_max
    zero_lower_bound = case.r_min
    zero_upper_bound = case.r_max
    return {
        "energy_center": e_center,
        "energy_bridge": e_bridge,
        "energy_zero": e_zero,
        "observed_log_ratio_center_bridge": e_bridge - e_center,
        "observed_density_ratio_center_bridge": math.exp(e_bridge - e_center),
        "center_lower_bound": center_lower_bound,
        "center_upper_bound": center_upper_bound,
        "zero_lower_bound": zero_lower_bound,
        "zero_upper_bound": zero_upper_bound,
        "center_at_lower_bound": abs(e_center - center_lower_bound) <= 1e-4,
        "bridge_at_upper_bound": abs(e_bridge - (case.quadratic_bridge + case.r_max)) <= 1e-4,
        "zero_at_upper_bound": abs(e_zero - zero_upper_bound) <= 1e-4,
        "energy_contrast_observed": e_bridge - e_center,
    }


def _find_run(tag: str) -> Path:
    root = resolve_project_path("实验结果/实验6/runs")
    for summary_path in root.glob("*/summary.json"):
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("tag") == tag:
            return summary_path.parent
    raise FileNotFoundError(tag)


def build_analysis() -> dict:
    cases = []
    cases.append(analyze_case("two_blobs", get_target("two_blobs").centers[0], torch.zeros(2)))
    corners = get_target("four_corners").centers
    cases.append(
        analyze_case("four_corners", corners[0], 0.5 * (corners[0] + corners[1]))
    )
    target_table = []
    for name in ("two_blobs", "eight_gaussians", "four_corners", "three_blobs"):
        target = get_target(name)
        center = target.centers[0]
        bridge = 0.5 * (target.centers[0] + target.centers[1])
        entry = analyze_case(name, center, bridge)
        target_table.append(asdict(entry))

    trained = []
    e1_dir = _find_run("e1_ebm")
    summary, _ = load_run(e1_dir)
    model, _ = load_model(summary, e1_dir)
    trained.append(
        {
            "tag": "e1_ebm",
            "run_id": summary["run_id"],
            **observed_energies(model, cases[0]),
        }
    )
    for seed in (1, 2, 3):
        tag = f"e3_ebm_s{seed}"
        run_dir = _find_run(tag)
        summary, _ = load_run(run_dir)
        model, _ = load_model(summary, run_dir)
        trained.append(
            {
                "tag": tag,
                "run_id": summary["run_id"],
                **observed_energies(model, cases[1]),
            }
        )
    result = {
        "stage": "Lab 6 energy expressiveness bound",
        "formula": "E(x)=||x||^2/(2s^2)+r(x), s=3, |r|<1, r_min=-1",
        "cases": [asdict(case) for case in cases],
        "target_table": target_table,
        "trained_models": trained,
        "interpretation_ru": (
            "Отношение плотностей, которое способна представить энергия (6.2), "
            "ограничено сверху exp(ΔE_max), где ΔE_max — максимальная разность "
            "энергии между точкой и центром при |r|<1. Для two_blobs истинное "
            "отношение exp(21.529) на много порядков больше exp(1.778); для "
            "four_corners — exp(34.029) против exp(1.653). Наблюдаемые энергии "
            "обученных моделей стоят на границах r=-1 и r=+1, то есть модель "
            "использовала весь доступный диапазон. Следовательно, недостаток "
            "EBM нельзя объяснять только короткой цепью: класс энергии сам по "
            "себе не воспроизводит концентрацию цели."
        ),
        "interpretation_zh": (
            "受限能量最多表示 exp(ΔE_max) 的密度比；two_blobs 真实对比 exp(21.529) "
            "远大于 exp(1.778)，four_corners 为 exp(34.029) 对 exp(1.653)。"
            "已训练模型的观察能量位于 r=-1/+1 边界，说明表达能力已饱和。"
        ),
    }
    return result


def main() -> None:
    result = build_analysis()
    save_json(OUTPUT, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
