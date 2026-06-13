from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from pathlib import Path

# Each CR maps to expected stat ranges. These are the ground truth we evaluate the LLM against.

CR_BENCHMARKS: Dict[str, Dict] = {
    "0":   {"hp": (1, 6),      "ac": 13, "atk_bonus": 3,  "dmg_per_round": (0, 1),    "save_dc": 13, "prof_bonus": 2, "xp": 10},
    "1/8": {"hp": (7, 35),     "ac": 13, "atk_bonus": 3,  "dmg_per_round": (2, 3),    "save_dc": 13, "prof_bonus": 2, "xp": 25},
    "1/4": {"hp": (36, 49),    "ac": 13, "atk_bonus": 3,  "dmg_per_round": (4, 5),    "save_dc": 13, "prof_bonus": 2, "xp": 50},
    "1/2": {"hp": (50, 70),    "ac": 13, "atk_bonus": 3,  "dmg_per_round": (6, 8),    "save_dc": 13, "prof_bonus": 2, "xp": 100},
    "1":   {"hp": (71, 85),    "ac": 13, "atk_bonus": 3,  "dmg_per_round": (9, 14),   "save_dc": 13, "prof_bonus": 2, "xp": 200},
    "2":   {"hp": (86, 100),   "ac": 13, "atk_bonus": 3,  "dmg_per_round": (15, 20),  "save_dc": 13, "prof_bonus": 2, "xp": 450},
    "3":   {"hp": (101, 115),  "ac": 13, "atk_bonus": 4,  "dmg_per_round": (21, 26),  "save_dc": 13, "prof_bonus": 2, "xp": 700},
    "4":   {"hp": (116, 130),  "ac": 14, "atk_bonus": 5,  "dmg_per_round": (27, 32),  "save_dc": 14, "prof_bonus": 2, "xp": 1100},
    "5":   {"hp": (131, 145),  "ac": 15, "atk_bonus": 6,  "dmg_per_round": (33, 38),  "save_dc": 15, "prof_bonus": 3, "xp": 1800},
    "6":   {"hp": (146, 160),  "ac": 15, "atk_bonus": 6,  "dmg_per_round": (39, 44),  "save_dc": 15, "prof_bonus": 3, "xp": 2300},
    "7":   {"hp": (161, 175),  "ac": 15, "atk_bonus": 6,  "dmg_per_round": (45, 50),  "save_dc": 15, "prof_bonus": 3, "xp": 2900},
    "8":   {"hp": (176, 190),  "ac": 16, "atk_bonus": 7,  "dmg_per_round": (51, 56),  "save_dc": 16, "prof_bonus": 3, "xp": 3900},
    "9":   {"hp": (191, 205),  "ac": 16, "atk_bonus": 7,  "dmg_per_round": (57, 62),  "save_dc": 16, "prof_bonus": 4, "xp": 5000},
    "10":  {"hp": (206, 220),  "ac": 17, "atk_bonus": 7,  "dmg_per_round": (63, 68),  "save_dc": 17, "prof_bonus": 4, "xp": 5900},
    "11":  {"hp": (221, 235),  "ac": 17, "atk_bonus": 8,  "dmg_per_round": (69, 74),  "save_dc": 17, "prof_bonus": 4, "xp": 7200},
    "12":  {"hp": (236, 250),  "ac": 17, "atk_bonus": 8,  "dmg_per_round": (75, 80),  "save_dc": 17, "prof_bonus": 4, "xp": 8400},
    "13":  {"hp": (251, 265),  "ac": 18, "atk_bonus": 8,  "dmg_per_round": (81, 86),  "save_dc": 18, "prof_bonus": 5, "xp": 10000},
    "14":  {"hp": (266, 280),  "ac": 18, "atk_bonus": 8,  "dmg_per_round": (87, 92),  "save_dc": 18, "prof_bonus": 5, "xp": 11500},
    "15":  {"hp": (281, 295),  "ac": 18, "atk_bonus": 8,  "dmg_per_round": (93, 98),  "save_dc": 18, "prof_bonus": 5, "xp": 13000},
    "16":  {"hp": (296, 310),  "ac": 18, "atk_bonus": 9,  "dmg_per_round": (99, 104), "save_dc": 18, "prof_bonus": 5, "xp": 15000},
    "17":  {"hp": (311, 325),  "ac": 19, "atk_bonus": 10, "dmg_per_round": (105, 110),"save_dc": 19, "prof_bonus": 6, "xp": 18000},
    "18":  {"hp": (326, 340),  "ac": 19, "atk_bonus": 10, "dmg_per_round": (111, 116),"save_dc": 19, "prof_bonus": 6, "xp": 20000},
    "19":  {"hp": (341, 355),  "ac": 19, "atk_bonus": 10, "dmg_per_round": (117, 122),"save_dc": 19, "prof_bonus": 6, "xp": 22000},
    "20":  {"hp": (356, 400),  "ac": 19, "atk_bonus": 10, "dmg_per_round": (123, 140),"save_dc": 19, "prof_bonus": 6, "xp": 25000},
}

CR_ABILITY_RANGES: Dict[str, Dict[str, Tuple[int, int]]] = {
    "low":  {"str": (8, 16),  "dex": (8, 16),  "con": (10, 16), "int": (1, 14),  "wis": (8, 14),  "cha": (3, 12)},   # CR 0-4
    "mid":  {"str": (14, 22), "dex": (10, 18), "con": (14, 20), "int": (6, 18),  "wis": (10, 18), "cha": (6, 18)},   # CR 5-10
    "high": {"str": (18, 26), "dex": (12, 22), "con": (18, 26), "int": (10, 22), "wis": (12, 22), "cha": (10, 24)},  # CR 11-16
    "epic": {"str": (22, 30), "dex": (14, 24), "con": (22, 30), "int": (14, 26), "wis": (14, 26), "cha": (14, 28)},  # CR 17-20
}

CREATURE_TYPES = [
    "Aberration", "Beast", "Celestial", "Construct", "Dragon",
    "Elemental", "Fey", "Fiend", "Giant", "Humanoid",
    "Monstrosity", "Ooze", "Plant", "Undead",
]

SIZES = ["Tiny", "Small", "Medium", "Large", "Huge", "Gargantuan"]
ALIGNMENTS = [
    "Lawful Good", "Neutral Good", "Chaotic Good",
    "Lawful Neutral", "True Neutral", "Chaotic Neutral",
    "Lawful Evil", "Neutral Evil", "Chaotic Evil", "Unaligned",
]

DAMAGE_TYPES = [
    "Acid", "Bludgeoning", "Cold", "Fire", "Force", "Lightning",
    "Necrotic", "Piercing", "Poison", "Psychic", "Radiant",
    "Slashing", "Thunder",
]

CONDITIONS = [
    "Blinded", "Charmed", "Deafened", "Exhaustion", "Frightened",
    "Grappled", "Incapacitated", "Invisible", "Paralyzed",
    "Petrified", "Poisoned", "Prone", "Restrained", "Stunned",
    "Unconscious",
]

@dataclass
class ImageGenConfig:
    base_model: str = "runwayml/stable-diffusion-v1-5"
    lora_weights: Optional[str] = None  
    num_inference_steps: int = 30
    guidance_scale: float = 7.5
    height: int = 512
    width: int = 512
    negative_prompt: str = (
        "blurry, low quality, text, watermark, signature, "
        "photorealistic, 3d render, photograph, realistic, "
        "smooth shading, gradient, anti-aliased, "
        "deformed, ugly, duplicate, extra limbs"
    )
    seed: Optional[int] = None


@dataclass
class LoRATrainingConfig:
    rank: int = 4
    alpha: int = 4
    learning_rate: float = 1e-4
    num_epochs: int = 50
    batch_size: int = 1  
    gradient_accumulation_steps: int = 4  
    resolution: int = 512
    train_data_dir: str = "data/monster_art"
    output_dir: str = "checkpoints/lora"
    save_every_n_epochs: int = 10


@dataclass
class LLMConfig:
    model_name: str = "google/gemma-2-2b-it"
    max_new_tokens: int = 1024
    temperature: float = 0.8
    top_p: float = 0.9
    torch_dtype: str = "float16"

@dataclass
class MonsterStatBlock:
    name: str = ""
    cr: str = "1"
    creature_type: str = "Monstrosity"
    size: str = "Medium"
    alignment: str = "Unaligned"

    hp: int = 45
    ac: int = 13
    speed: str = "30 ft."

    strength: int = 14
    dexterity: int = 12
    constitution: int = 14
    intelligence: int = 6
    wisdom: int = 12
    charisma: int = 8

    attack_bonus: int = 4
    damage_per_round: int = 11
    save_dc: int = 13

    abilities: List[str] = field(default_factory=list)
    actions: List[str] = field(default_factory=list)
    lore: str = ""

    damage_resistances: List[str] = field(default_factory=list)
    damage_immunities: List[str] = field(default_factory=list)
    condition_immunities: List[str] = field(default_factory=list)

    senses: str = "darkvision 60 ft., passive Perception 11"
    languages: str = "—"

    image_path: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "cr": self.cr,
            "creature_type": self.creature_type,
            "size": self.size,
            "alignment": self.alignment,
            "hp": self.hp,
            "ac": self.ac,
            "speed": self.speed,
            "abilities": {
                "STR": self.strength,
                "DEX": self.dexterity,
                "CON": self.constitution,
                "INT": self.intelligence,
                "WIS": self.wisdom,
                "CHA": self.charisma,
            },
            "attack_bonus": self.attack_bonus,
            "damage_per_round": self.damage_per_round,
            "save_dc": self.save_dc,
            "special_abilities": self.abilities,
            "actions": self.actions,
            "lore": self.lore,
            "damage_resistances": self.damage_resistances,
            "damage_immunities": self.damage_immunities,
            "condition_immunities": self.condition_immunities,
            "senses": self.senses,
            "languages": self.languages,
            "image_path": self.image_path,
        }

@dataclass
class PathConfig:
    project_root: Path = Path(".")

    @property
    def training_images(self) -> Path:
        return self.project_root / "data" / "monster_art"

    @property
    def checkpoints(self) -> Path:
        return self.project_root / "checkpoints"

    @property
    def lora_dir(self) -> Path:
        return self.project_root / "checkpoints" / "lora"

    @property
    def outputs(self) -> Path:
        return self.project_root / "outputs"

    @property
    def generated_images(self) -> Path:
        return self.project_root / "outputs" / "images"

    @property
    def generated_monsters(self) -> Path:
        return self.project_root / "outputs" / "monsters"

    @property
    def evaluation_dir(self) -> Path:
        return self.project_root / "outputs" / "evaluation"

    def create_dirs(self):
        for p in [
            self.training_images, self.checkpoints, self.lora_dir,
            self.outputs, self.generated_images, self.generated_monsters,
            self.evaluation_dir,
        ]:
            p.mkdir(parents=True, exist_ok=True)
