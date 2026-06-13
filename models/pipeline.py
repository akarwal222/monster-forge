import json
import random
from pathlib import Path
from typing import Dict, List, Optional

import torch

from configs.config import (
    ImageGenConfig, LLMConfig, MonsterStatBlock, PathConfig,
    CREATURE_TYPES, SIZES, ALIGNMENTS,
)
from models.image_gen import MonsterImageGenerator
from models.stat_gen import MonsterStatGenerator
from models.balancer import balance_stat_block, BalancerResult


class MonsterPipeline:

    def __init__(
        self,
        image_cfg: ImageGenConfig,
        llm_cfg: LLMConfig,
        path_cfg: PathConfig,
        device: Optional[torch.device] = None,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.image_gen = MonsterImageGenerator(image_cfg, self.device)
        self.stat_gen = MonsterStatGenerator(llm_cfg, self.device)
        self.path_cfg = path_cfg
        path_cfg.create_dirs()

    def generate_monster(
        self,
        name: str,
        cr: str = "1",
        creature_type: str = "Monstrosity",
        size: str = "Medium",
        description: str = "a dangerous fantasy creature",
        seed: Optional[int] = None,
        skip_image: bool = False,
        skip_balance: bool = False,
    ) -> Dict:
        result = {}

        print(f"\n[PIPE] Phase A: Generating stats for '{name}' (CR {cr})...")
        raw_stat = self.stat_gen.generate_stat_block(
            name=name,
            cr=cr,
            creature_type=creature_type,
            size=size,
            description=description,
        )

        if len(raw_stat.lore) < 50:
            print("[PIPE] Generating additional lore...")
            raw_stat.lore = self.stat_gen.generate_lore(
                name=name,
                creature_type=creature_type,
                size=size,
                cr=cr,
                alignment=raw_stat.alignment,
                description=description,
            )

        print(f"[PIPE] Translating description into optimized image prompt...")
        optimized_prompt = self.stat_gen.generate_sd_prompt(name, description)
        print(f"  -> Optimized Tags: {optimized_prompt}")

        self.stat_gen.unload_model()

        image_path = None
        if not skip_image:
            print(f"[PIPE] Phase B: Generating image for '{name}'...")
            try:
                image = self.image_gen.generate_monster_art(
                    name=name,
                    creature_type=creature_type,
                    size=size,
                    cr=cr,
                    extra_details=optimized_prompt,
                    seed=seed,
                )
                safe_name = name.lower().replace(" ", "_").replace("'", "")
                image_path = self.path_cfg.generated_images / f"{safe_name}.png"
                image.save(str(image_path))
                print(f"  Image saved: {image_path}")
            except Exception as e:
                print(f"  [WARN] Image generation failed: {e}")

            self.image_gen.unload_model()

        raw_stat.image_path = str(image_path) if image_path else None

        if not skip_balance:
            print(f"[PIPE] Step 3: Balancing stats...")
            balance_result = balance_stat_block(raw_stat)
            balanced_stat = balance_result.balanced
            balanced_stat.image_path = raw_stat.image_path

            print(balance_result.summary())
        else:
            balanced_stat = raw_stat
            balance_result = BalancerResult(raw_stat, raw_stat, [])

        result = {
            "stat_block": balanced_stat,
            "raw_stat_block": raw_stat,
            "balance_result": balance_result,
            "image_path": image_path,
        }

        safe_name = name.lower().replace(" ", "_").replace("'", "")
        json_path = self.path_cfg.generated_monsters / f"{safe_name}.json"
        with open(json_path, "w") as f:
            json.dump(balanced_stat.to_dict(), f, indent=2)
        print(f"[PIPE] Monster saved: {json_path}")

        return result

    def generate_batch(
        self,
        monster_specs: List[Dict],
        skip_image: bool = False,
    ) -> List[Dict]:
        results = []

        print(f"\n{'='*50}")
        print(f"  Phase A: Generating stats for {len(monster_specs)} monsters")
        print(f"{'='*50}")
        raw_stats = []
        for i, spec in enumerate(monster_specs):
            print(f"\n[{i+1}/{len(monster_specs)}] {spec['name']}")

            raw_stat = self.stat_gen.generate_stat_block(
                name=spec["name"],
                cr=spec.get("cr", "1"),
                creature_type=spec.get("creature_type", "Monstrosity"),
                size=spec.get("size", "Medium"),
                description=spec.get("description", ""),
            )
            raw_stats.append(raw_stat)
            if not skip_image:
                optimized_prompt = self.stat_gen.generate_sd_prompt(
                    name=spec["name"], 
                    description=spec.get("description", "")
                )
                spec["_optimized_prompt"] = optimized_prompt
                print(f"  -> SD Prompt prepared: {optimized_prompt}")

        self.stat_gen.unload_model()

        if not skip_image:
            print(f"\n{'='*50}")
            print(f"  Phase B: Generating images for {len(monster_specs)} monsters")
            print(f"{'='*50}")
            for i, spec in enumerate(monster_specs):
                print(f"\n[{i+1}/{len(monster_specs)}] {spec['name']}")
                try:
                    image = self.image_gen.generate_monster_art(
                        name=spec["name"],
                        creature_type=spec.get("creature_type", "Monstrosity"),
                        size=spec.get("size", "Medium"),
                        cr=spec.get("cr", "1"),
                        extra_details=spec.get("_optimized_prompt", spec.get("description", "")),
                        seed=spec.get("seed", i * 42),
                    )
                    safe_name = spec["name"].lower().replace(" ", "_").replace("'", "")
                    path = self.path_cfg.generated_images / f"{safe_name}.png"
                    image.save(str(path))
                    spec["_image_path"] = str(path)
                except Exception as e:
                    print(f"  [WARN] Failed: {e}")
                    spec["_image_path"] = None

            self.image_gen.unload_model()

        print(f"\n{'='*50}")
        print(f"  Phase C: Balancing {len(raw_stats)} stat blocks")
        print(f"{'='*50}")
        for i, (raw_stat, spec) in enumerate(zip(raw_stats, monster_specs)):
            raw_stat.image_path = spec.get("_image_path")
            balance_result = balance_stat_block(raw_stat)

            results.append({
                "stat_block": balance_result.balanced,
                "raw_stat_block": raw_stat,
                "balance_result": balance_result,
                "image_path": spec.get("_image_path"),
            })

        self.stat_gen.unload_model()

        for r in results:
            sb = r["stat_block"]
            safe_name = sb.name.lower().replace(" ", "_").replace("'", "")
            json_path = self.path_cfg.generated_monsters / f"{safe_name}.json"
            with open(json_path, "w") as f:
                json.dump(sb.to_dict(), f, indent=2)

        return results


def random_monster_spec(seed: Optional[int] = None) -> Dict:
    if seed is not None:
        random.seed(seed)

    cr_options = ["1/4", "1/2", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10",
                  "11", "12", "13", "14", "15"]
    creature_type = random.choice(CREATURE_TYPES)
    size = random.choice(SIZES)
    cr = random.choice(cr_options)

    name_prefixes = [
        "Shadow", "Flame", "Frost", "Storm", "Bone", "Iron", "Crystal",
        "Void", "Thorn", "Ash", "Blood", "Stone", "Moon", "Sun", "Deep",
        "Rot", "Silk", "Dusk", "Plague", "Ember",
    ]
    name_suffixes = {
        "Aberration": ["Crawler", "Maw", "Horror", "Thing", "Beholder"],
        "Beast": ["Stalker", "Fang", "Claw", "Hunter", "Prowler"],
        "Celestial": ["Herald", "Guardian", "Watcher", "Seraph", "Beacon"],
        "Construct": ["Golem", "Sentinel", "Automaton", "Forge", "Warden"],
        "Dragon": ["Wyrm", "Drake", "Wyvern", "Serpent", "Wing"],
        "Elemental": ["Elemental", "Tempest", "Surge", "Core", "Spirit"],
        "Fey": ["Sprite", "Wisp", "Dancer", "Trickster", "Dreamer"],
        "Fiend": ["Fiend", "Daemon", "Imp", "Wretch", "Tormentor"],
        "Giant": ["Giant", "Colossus", "Titan", "Brute", "Crusher"],
        "Humanoid": ["Warrior", "Shaman", "Brute", "Raider", "Champion"],
        "Monstrosity": ["Beast", "Horror", "Chimera", "Hydra", "Stalker"],
        "Ooze": ["Slime", "Ooze", "Pudding", "Jelly", "Blob"],
        "Plant": ["Vine", "Blight", "Treant", "Fungus", "Bloom"],
        "Undead": ["Revenant", "Wraith", "Lich", "Ghoul", "Spectre"],
    }
    suffixes = name_suffixes.get(creature_type, ["Creature"])
    name = f"{random.choice(name_prefixes)} {random.choice(suffixes)}"

    return {
        "name": name,
        "cr": cr,
        "creature_type": creature_type,
        "size": size,
        "description": f"a {size.lower()} {creature_type.lower()} of challenge rating {cr}",
    }
