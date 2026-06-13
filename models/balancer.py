import copy
import math
from typing import Dict, List, Tuple

from configs.config import (
    CR_BENCHMARKS, CR_ABILITY_RANGES,
    MonsterStatBlock,
)

def get_cr_tier(cr: str) -> str:
    cr_val = float(cr.replace("1/8", "0.125").replace("1/4", "0.25").replace("1/2", "0.5"))
    if cr_val <= 4:
        return "low"
    elif cr_val <= 10:
        return "mid"
    elif cr_val <= 16:
        return "high"
    else:
        return "epic"


def ability_modifier(score: int) -> int:
    return (score - 10) // 2


def clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


class StatCorrection:
    def __init__(self, field: str, original, corrected, reason: str):
        self.field = field
        self.original = original
        self.corrected = corrected
        self.reason = reason

    def __repr__(self):
        return f"  {self.field}: {self.original} → {self.corrected} ({self.reason})"


class BalancerResult:
    def __init__(
        self,
        original: MonsterStatBlock,
        balanced: MonsterStatBlock,
        corrections: List[StatCorrection],
    ):
        self.original = original
        self.balanced = balanced
        self.corrections = corrections

    @property
    def num_corrections(self) -> int:
        return len(self.corrections)

    @property
    def was_corrected(self) -> bool:
        return len(self.corrections) > 0

    def summary(self) -> str:
        if not self.corrections:
            return f"'{self.balanced.name}' (CR {self.balanced.cr}): No corrections needed."
        lines = [f"'{self.balanced.name}' (CR {self.balanced.cr}): {self.num_corrections} corrections:"]
        for c in self.corrections:
            lines.append(str(c))
        return "\n".join(lines)


def balance_stat_block(stat: MonsterStatBlock) -> BalancerResult:
    corrections: List[StatCorrection] = []
    balanced = copy.deepcopy(stat)
    cr = stat.cr

    if cr not in CR_BENCHMARKS:
        corrections.append(StatCorrection("cr", cr, "1", "Unknown CR, defaulting to 1"))
        cr = "1"
        balanced.cr = cr

    bench = CR_BENCHMARKS[cr]
    tier = get_cr_tier(cr)
    ability_ranges = CR_ABILITY_RANGES[tier]

    hp_low, hp_high = bench["hp"]
    if stat.hp < hp_low or stat.hp > hp_high:
        new_hp = clamp(stat.hp, hp_low, hp_high)
        corrections.append(StatCorrection(
            "hp", stat.hp, new_hp,
            f"CR {cr} expects HP {hp_low}-{hp_high}",
        ))
        balanced.hp = new_hp

    expected_ac = bench["ac"]
    if abs(stat.ac - expected_ac) > 2:
        new_ac = clamp(stat.ac, expected_ac - 2, expected_ac + 2)
        corrections.append(StatCorrection(
            "ac", stat.ac, new_ac,
            f"CR {cr} expects AC ~{expected_ac} (±2)",
        ))
        balanced.ac = new_ac

    expected_atk = bench["atk_bonus"]
    if abs(stat.attack_bonus - expected_atk) > 2:
        new_atk = clamp(stat.attack_bonus, expected_atk - 1, expected_atk + 2)
        corrections.append(StatCorrection(
            "attack_bonus", stat.attack_bonus, new_atk,
            f"CR {cr} expects attack bonus ~+{expected_atk}",
        ))
        balanced.attack_bonus = new_atk

    dmg_low, dmg_high = bench["dmg_per_round"]
    if stat.damage_per_round < dmg_low or stat.damage_per_round > dmg_high:
        new_dmg = clamp(stat.damage_per_round, dmg_low, dmg_high)
        corrections.append(StatCorrection(
            "damage_per_round", stat.damage_per_round, new_dmg,
            f"CR {cr} expects DPR {dmg_low}-{dmg_high}",
        ))
        balanced.damage_per_round = new_dmg

    expected_dc = bench["save_dc"]
    if abs(stat.save_dc - expected_dc) > 2:
        new_dc = clamp(stat.save_dc, expected_dc - 1, expected_dc + 2)
        corrections.append(StatCorrection(
            "save_dc", stat.save_dc, new_dc,
            f"CR {cr} expects save DC ~{expected_dc}",
        ))
        balanced.save_dc = new_dc

    expected_prof = bench["prof_bonus"]

    for attr, field_name in [
        ("str", "strength"), ("dex", "dexterity"), ("con", "constitution"),
        ("int", "intelligence"), ("wis", "wisdom"), ("cha", "charisma"),
    ]:
        low, high = ability_ranges[attr]
        current = getattr(stat, field_name)
        if current < low or current > high:
            new_val = clamp(current, low, high)
            corrections.append(StatCorrection(
                field_name, current, new_val,
                f"CR tier '{tier}' expects {attr.upper()} {low}-{high}",
            ))
            setattr(balanced, field_name, new_val)


    con_mod = ability_modifier(balanced.constitution)
    cr_val = float(cr.replace("1/8", "0.125").replace("1/4", "0.25").replace("1/2", "0.5"))

    hit_die_map = {
        "Tiny": 4, "Small": 6, "Medium": 8,
        "Large": 10, "Huge": 12, "Gargantuan": 20,
    }
    hit_die = hit_die_map.get(balanced.size, 8)

    if balanced.hp > 0:
        avg_per_die = (hit_die / 2 + 0.5) + con_mod
        if avg_per_die > 0:
            estimated_dice = round(balanced.hp / avg_per_die)
            estimated_dice = max(1, estimated_dice)
            recalc_hp = int(estimated_dice * avg_per_die)
            if abs(recalc_hp - balanced.hp) > 10:
                corrections.append(StatCorrection(
                    "hp_consistency", f"{balanced.hp} (stated)",
                    f"~{recalc_hp} ({estimated_dice}d{hit_die}+{con_mod * estimated_dice})",
                    "HP may not match CON modifier and hit dice",
                ))

    return BalancerResult(
        original=stat,
        balanced=balanced,
        corrections=corrections,
    )


def compute_deviation_score(stat: MonsterStatBlock) -> Dict[str, float]:
    cr = stat.cr
    if cr not in CR_BENCHMARKS:
        return {"error": "unknown_cr"}

    bench = CR_BENCHMARKS[cr]
    deviations = {}

    hp_low, hp_high = bench["hp"]
    hp_mid = (hp_low + hp_high) / 2
    deviations["hp_deviation_pct"] = ((stat.hp - hp_mid) / hp_mid * 100) if hp_mid > 0 else 0

    deviations["ac_deviation"] = stat.ac - bench["ac"]

    deviations["atk_deviation"] = stat.attack_bonus - bench["atk_bonus"]

    dmg_low, dmg_high = bench["dmg_per_round"]
    dmg_mid = (dmg_low + dmg_high) / 2
    deviations["dpr_deviation_pct"] = ((stat.damage_per_round - dmg_mid) / dmg_mid * 100) if dmg_mid > 0 else 0

    deviations["save_dc_deviation"] = stat.save_dc - bench["save_dc"]

    abs_devs = [
        abs(deviations["hp_deviation_pct"]) / 100, 
        abs(deviations["ac_deviation"]) / 5,
        abs(deviations["atk_deviation"]) / 5,
        abs(deviations["dpr_deviation_pct"]) / 100,
        abs(deviations["save_dc_deviation"]) / 5,
    ]
    deviations["overall_deviation"] = sum(abs_devs) / len(abs_devs)

    return deviations
