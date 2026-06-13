import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import matplotlib.pyplot as plt

from configs.config import CR_BENCHMARKS, MonsterStatBlock, PathConfig
from models.balancer import balance_stat_block, compute_deviation_score
from models.stat_gen import MonsterStatGenerator
from models.pipeline import random_monster_spec


def evaluate_batch(
    results: List[Dict],
    save_dir: Optional[Path] = None,
) -> Dict:
    
    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

    n = len(results)
    print(f"\n{'='*60}")
    print(f"  EVALUATING {n} GENERATED MONSTERS")
    print(f"{'='*60}")

    raw_deviations = []
    balanced_deviations = []
    correction_counts = []
    correction_types = {}

    for r in results:
        raw = r["raw_stat_block"]
        balanced = r["stat_block"]
        br = r["balance_result"]

        raw_dev = compute_deviation_score(raw)
        bal_dev = compute_deviation_score(balanced)

        raw_deviations.append(raw_dev)
        balanced_deviations.append(bal_dev)
        correction_counts.append(br.num_corrections)

        for c in br.corrections:
            correction_types[c.field] = correction_types.get(c.field, 0) + 1

    raw_overall = [d.get("overall_deviation", 0) for d in raw_deviations]
    bal_overall = [d.get("overall_deviation", 0) for d in balanced_deviations]

    stats = {
        "num_monsters": n,
        "raw_mean_deviation": np.mean(raw_overall),
        "raw_std_deviation": np.std(raw_overall),
        "balanced_mean_deviation": np.mean(bal_overall),
        "balanced_std_deviation": np.std(bal_overall),
        "mean_corrections_per_monster": np.mean(correction_counts),
        "max_corrections": max(correction_counts),
        "min_corrections": min(correction_counts),
        "monsters_needing_correction": sum(1 for c in correction_counts if c > 0),
        "correction_type_distribution": correction_types,
    }

    for stat_name in ["hp_deviation_pct", "ac_deviation", "atk_deviation",
                      "dpr_deviation_pct", "save_dc_deviation"]:
        raw_vals = [d.get(stat_name, 0) for d in raw_deviations]
        bal_vals = [d.get(stat_name, 0) for d in balanced_deviations]
        stats[f"raw_{stat_name}_mean"] = np.mean(raw_vals)
        stats[f"raw_{stat_name}_std"] = np.std(raw_vals)
        stats[f"balanced_{stat_name}_mean"] = np.mean(bal_vals)
        stats[f"balanced_{stat_name}_std"] = np.std(bal_vals)

    print(f"\n  Monsters generated:        {n}")
    print(f"  Needing correction:        {stats['monsters_needing_correction']}/{n} "
          f"({stats['monsters_needing_correction']/n*100:.0f}%)")
    print(f"  Mean corrections/monster:  {stats['mean_corrections_per_monster']:.1f}")
    print(f"\n  Overall Deviation Score (lower = better):")
    print(f"    Raw LLM:    {stats['raw_mean_deviation']:.3f} ± {stats['raw_std_deviation']:.3f}")
    print(f"    Balanced:   {stats['balanced_mean_deviation']:.3f} ± {stats['balanced_std_deviation']:.3f}")
    improvement = (1 - stats['balanced_mean_deviation'] / max(stats['raw_mean_deviation'], 0.001)) * 100
    print(f"    Improvement: {improvement:.1f}%")

    print(f"\n  Most Common Corrections:")
    sorted_types = sorted(correction_types.items(), key=lambda x: x[1], reverse=True)
    for field, count in sorted_types[:8]:
        print(f"    {field:<25} {count:>3} times ({count/n*100:.0f}% of monsters)")

    if save_dir:
        _plot_deviation_comparison(raw_deviations, balanced_deviations, save_dir)
        _plot_correction_distribution(correction_counts, correction_types, save_dir)
        _plot_per_stat_deviations(raw_deviations, balanced_deviations, save_dir)

        report_path = save_dir / "evaluation_report.json"
        serialisable = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
                        for k, v in stats.items()}
        with open(report_path, "w") as f:
            json.dump(serialisable, f, indent=2)
        print(f"\n  Report saved: {report_path}")

    return stats


def _plot_deviation_comparison(raw_devs, bal_devs, save_dir):
    raw_scores = [d.get("overall_deviation", 0) for d in raw_devs]
    bal_scores = [d.get("overall_deviation", 0) for d in bal_devs]

    fig, ax = plt.subplots(figsize=(8, 5))
    bp = ax.boxplot(
        [raw_scores, bal_scores],
        labels=["Raw LLM Stats", "After Balancing"],
        patch_artist=True,
        boxprops=dict(facecolor="lightcoral", alpha=0.7),
        medianprops=dict(color="black", linewidth=2),
    )
    bp["boxes"][1].set_facecolor("lightgreen")

    ax.set_ylabel("Overall Deviation Score (lower = better)")
    ax.set_title("Stat Deviation from CR Benchmarks: Before vs After Balancing")
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(save_dir / "deviation_comparison.png", dpi=150, bbox_inches="tight")
    plt.show()


def _plot_correction_distribution(counts, types, save_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(counts, bins=range(0, max(counts) + 2), color="steelblue",
                 alpha=0.8, edgecolor="black", align="left")
    axes[0].set_xlabel("Number of Corrections")
    axes[0].set_ylabel("Number of Monsters")
    axes[0].set_title("Corrections Needed per Monster")
    axes[0].grid(True, alpha=0.3, axis="y")

    sorted_types = sorted(types.items(), key=lambda x: x[1], reverse=True)[:10]
    names = [t[0] for t in sorted_types]
    values = [t[1] for t in sorted_types]
    axes[1].barh(names, values, color="coral", alpha=0.8, edgecolor="black")
    axes[1].set_xlabel("Count")
    axes[1].set_title("Most Common Correction Types")
    axes[1].invert_yaxis()
    axes[1].grid(True, alpha=0.3, axis="x")

    plt.tight_layout()
    plt.savefig(save_dir / "correction_distribution.png", dpi=150, bbox_inches="tight")
    plt.show()


def _plot_per_stat_deviations(raw_devs, bal_devs, save_dir):
    stat_names = ["hp_deviation_pct", "ac_deviation", "atk_deviation",
                  "dpr_deviation_pct", "save_dc_deviation"]
    labels = ["HP (%)", "AC", "Atk Bonus", "DPR (%)", "Save DC"]

    raw_means = [np.mean([abs(d.get(s, 0)) for d in raw_devs]) for s in stat_names]
    bal_means = [np.mean([abs(d.get(s, 0)) for d in bal_devs]) for s in stat_names]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width/2, raw_means, width, label="Raw LLM", color="lightcoral", alpha=0.8)
    ax.bar(x + width/2, bal_means, width, label="After Balancing", color="lightgreen", alpha=0.8)

    ax.set_ylabel("Mean Absolute Deviation")
    ax.set_title("Per-Stat Deviation: Raw LLM vs Balanced")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(save_dir / "per_stat_deviations.png", dpi=150, bbox_inches="tight")
    plt.show()

SRD_MONSTER_NAMES = {
    "aboleth", "acolyte", "adult black dragon", "adult blue dragon",
    "adult brass dragon", "adult bronze dragon", "adult copper dragon",
    "adult gold dragon", "adult green dragon", "adult red dragon",
    "adult silver dragon", "adult white dragon", "air elemental",
    "ancient black dragon", "ancient blue dragon", "ancient brass dragon",
    "androsphinx", "animated armor", "ankheg", "ape", "archmage",
    "assassin", "awakened shrub", "awakened tree", "axe beak",
    "azer", "baboon", "badger", "balor", "bandit", "bandit captain",
    "banshee", "barbed devil", "basilisk", "bat", "bearded devil",
    "behir", "berserker", "black bear", "black dragon wyrmling",
    "black pudding", "blink dog", "blood hawk", "blue dragon wyrmling",
    "boar", "bone devil", "brown bear", "bugbear", "bulette",
    "bullywug", "camel", "cat", "centaur", "chain devil",
    "chimera", "chuul", "clay golem", "cloaker", "cloud giant",
    "cockatrice", "commoner", "constrictor snake", "copper dragon wyrmling",
    "couatl", "crab", "crocodile", "cult fanatic", "cultist",
    "cyclops", "darkmantle", "death dog", "deer", "deva",
    "dire wolf", "displacer beast", "djinni", "doppelganger",
    "draft horse", "dragon turtle", "dretch", "drider", "drow",
    "druid", "dryad", "duergar", "dust mephit", "eagle",
    "earth elemental", "efreeti", "elephant", "elk", "erinyes",
    "ettercap", "ettin", "fire elemental", "fire giant",
    "flesh golem", "flying snake", "flying sword", "frog",
    "frost giant", "gargoyle", "gelatinous cube", "ghast",
    "ghost", "ghoul", "giant ape", "giant badger", "giant bat",
    "gnoll", "gnome", "goat", "goblin", "gold dragon wyrmling",
    "gorgon", "gray ooze", "green dragon wyrmling", "green hag",
    "grick", "griffon", "grimlock", "guard", "guardian naga",
    "gynosphinx", "half-dragon", "harpy", "hawk", "hell hound",
    "hezrou", "hill giant", "hippogriff", "hobgoblin", "homunculus",
    "horned devil", "hunter shark", "hydra", "hyena", "ice devil",
    "ice mephit", "imp", "invisible stalker", "iron golem",
    "jackal", "killer whale", "knight", "kobold", "kraken",
    "lamia", "lemure", "lich", "lion", "lizard", "lizardfolk",
    "mage", "magma mephit", "magmin", "mammoth", "manticore",
    "marilith", "mastiff", "medusa", "merfolk", "merrow",
    "mimic", "mind flayer", "minotaur", "mummy", "mummy lord",
    "nalfeshnee", "night hag", "nightmare", "noble", "nothic",
    "ochre jelly", "octopus", "ogre", "oni", "orc", "otyugh",
    "owl", "owlbear", "panther", "pegasus", "phase spider",
    "pit fiend", "planetar", "plesiosaurus", "poisonous snake",
    "polar bear", "pony", "priest", "pseudodragon", "purple worm",
    "quasit", "rakshasa", "rat", "raven", "red dragon wyrmling",
    "reef shark", "remorhaz", "rhinoceros", "riding horse", "roc",
    "roper", "rug of smothering", "rust monster", "sahuagin",
    "salamander", "satyr", "scorpion", "scout", "sea hag",
    "shadow", "shambling mound", "shield guardian", "shrieker",
    "silver dragon wyrmling", "skeleton", "solar", "specter",
    "spider", "spirit naga", "spy", "steam mephit", "stirge",
    "stone giant", "stone golem", "storm giant", "succubus",
    "swarm of bats", "swarm of insects", "swarm of rats",
    "tarrasque", "thug", "tiger", "treant", "tribal warrior",
    "triceratops", "troll", "tusked beast", "tyrannosaurus rex",
    "unicorn", "vampire", "vampire spawn", "veteran", "violet fungus",
    "vrock", "vulture", "warhorse", "water elemental", "wight",
    "will-o-wisp", "winter wolf", "wolf", "worg", "wraith",
    "wyvern", "xorn", "yeti", "young black dragon", "young blue dragon",
    "young brass dragon", "young bronze dragon", "young copper dragon",
    "young gold dragon", "young green dragon", "young red dragon",
    "young silver dragon", "young white dragon", "zombie",
}


def evaluate_novelty(results: List[Dict]) -> Dict:
    generated_names = [r["stat_block"].name.lower() for r in results]
    exact_matches = [n for n in generated_names if n in SRD_MONSTER_NAMES]
    novel = [n for n in generated_names if n not in SRD_MONSTER_NAMES]

    partial_matches = []
    for name in generated_names:
        for srd_name in SRD_MONSTER_NAMES:
            if srd_name in name or name in srd_name:
                partial_matches.append((name, srd_name))
                break

    unique_names = len(set(generated_names))

    report = {
        "total": len(generated_names),
        "exact_matches": len(exact_matches),
        "novel_names": len(novel),
        "novelty_rate": len(novel) / len(generated_names) if generated_names else 0,
        "partial_overlaps": len(partial_matches),
        "unique_in_batch": unique_names,
        "uniqueness_rate": unique_names / len(generated_names) if generated_names else 0,
    }

    print(f"\n  Novelty Evaluation:")
    print(f"    Total monsters:    {report['total']}")
    print(f"    Novel names:       {report['novel_names']} ({report['novelty_rate']*100:.0f}%)")
    print(f"    Exact SRD matches: {report['exact_matches']}")
    print(f"    Partial overlaps:  {report['partial_overlaps']}")
    print(f"    Unique in batch:   {report['unique_in_batch']} ({report['uniqueness_rate']*100:.0f}%)")

    return report
