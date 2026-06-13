"""
LLM-based Monster Stat & Lore Generator.

Uses Gemma 2B or Mistral 7B (instruction-tuned) to generate:
- Complete D&D 5e stat blocks
- Special abilities and actions
- Lore and flavour text

Supports two loading modes:
- float16: For A100/high-VRAM GPUs during development
- 4-bit quantized: For Colab free tier T4 (via bitsandbytes)

Sequential loading: unload SD first, then load LLM.
"""

import gc
import json
import re
from typing import Optional

import torch

from configs.config import LLMConfig, MonsterStatBlock, CREATURE_TYPES, SIZES, ALIGNMENTS


STAT_GENERATION_PROMPT = """You are a D&D 5th Edition monster designer. Generate a complete monster stat block as valid JSON.

Create a monster with these specifications:
- Name: {name}
- Challenge Rating: {cr}
- Creature Type: {creature_type}
- Size: {size}
- Theme/Description: {description}

CRITICAL RULES:
1. Return ONLY valid JSON. No markdown formatting, no intro text.
2. For integers like attack_bonus, do NOT use '+' signs (e.g., output 5, not +5).
3. Do NOT use unescaped double quotes inside your strings.

Return ONLY a JSON object with exactly these fields (no extra text, no markdown):
{{
  "name": "{name}",
  "cr": "{cr}",
  "creature_type": "{creature_type}",
  "size": "{size}",
  "alignment": "<choose appropriate alignment>",
  "hp": <integer>,
  "ac": <integer>,
  "speed": "<e.g. 30 ft., fly 60 ft.>",
  "strength": <integer 1-30>,
  "dexterity": <integer 1-30>,
  "constitution": <integer 1-30>,
  "intelligence": <integer 1-30>,
  "wisdom": <integer 1-30>,
  "charisma": <integer 1-30>,
  "attack_bonus": <integer>,
  "damage_per_round": <integer total across all attacks>,
  "save_dc": <integer>,
  "abilities": ["<special ability 1 with description>", "<special ability 2>"],
  "actions": ["<action 1: name. attack/effect description with damage>", "<action 2>"],
  "damage_resistances": ["<type>"],
  "damage_immunities": ["<type>"],
  "condition_immunities": ["<condition>"],
  "senses": "<e.g. darkvision 60 ft., passive Perception 14>",
  "languages": "<e.g. Common, Draconic>",
  "lore": "<2-3 sentences of flavour text describing this creature's nature, habitat, and behaviour>"
}}"""


LORE_GENERATION_PROMPT = """You are a D&D loremaster. Write 2-3 paragraphs of rich lore for this monster:

Name: {name}
Type: {creature_type} ({size}, CR {cr})
Alignment: {alignment}
Brief: {description}

Write evocative, flavourful lore covering:
1. What this creature is and where it's found
2. Its behaviour, tactics, and motivations
3. How adventurers typically encounter it

Write ONLY the lore text, no headers or formatting."""


class MonsterStatGenerator:

    def __init__(self, cfg: LLMConfig, device: Optional[torch.device] = None):
        self.cfg = cfg
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.tokenizer = None

    def load_model(self):
        if self.model is not None:
            print("[INFO] LLM already loaded")
            return

        print(f"[INFO] Loading LLM: {self.cfg.model_name}")
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.cfg.model_name)

        use_4bit = False
        if torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            try:
                from transformers import BitsAndBytesConfig
                use_4bit = vram_gb < 24
                print(f"[INFO] VRAM: {vram_gb:.1f}GB → {'4-bit quantized' if use_4bit else 'float16'}")
            except ImportError:
                print("[INFO] bitsandbytes not available, using float16")

        if use_4bit:
            from transformers import BitsAndBytesConfig
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                self.cfg.model_name,
                quantization_config=bnb_config,
                device_map="auto",
            )
            print("[INFO] LLM loaded in 4-bit (~4-5GB VRAM)")
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.cfg.model_name,
                torch_dtype=torch.float16,
                device_map="auto",
            )
            print("[INFO] LLM loaded in float16")

    def _generate_text(self, prompt: str, max_tokens: Optional[int] = None) -> str:
        self.load_model()

        max_tok = max_tokens or self.cfg.max_new_tokens

        messages = [{"role": "user", "content": prompt}]

        try:
            formatted = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
        except Exception:
            formatted = prompt

        inputs = self.tokenizer(formatted, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tok,
                temperature=self.cfg.temperature,
                top_p=self.cfg.top_p,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        generated = outputs[0][inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        return text.strip()

    def _parse_stat_json(self, raw_text: str) -> dict:
        json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', raw_text, re.DOTALL)
        if json_match:
            raw_text = json_match.group(1)

        start = raw_text.find('{')
        end = raw_text.rfind('}')
        if start != -1 and end != -1:
            raw_text = raw_text[start:end + 1]

        raw_text = re.sub(r':\s*\+([0-9]+)', r': \1', raw_text)
        raw_text = re.sub(r',\s*}', '}', raw_text)
        raw_text = re.sub(r',\s*]', ']', raw_text)

        try:
            return json.loads(raw_text)
        except json.JSONDecodeError:
            pass

        try:
            fixed = re.sub(r'(?<=\w)"(?=\w)', '\\"', raw_text)
            return json.loads(fixed)
        except json.JSONDecodeError:
            pass

        for i in range(len(raw_text) - 1, 0, -1):
            if raw_text[i] == '}':
                try:
                    return json.loads(raw_text[:i+1])
                except json.JSONDecodeError:
                    continue

        try:
            result = {}
            for field in ["hp", "ac", "strength", "dexterity", "constitution",
                          "intelligence", "wisdom", "charisma", "attack_bonus",
                          "damage_per_round", "save_dc"]:
                match = re.search(rf'"{field}"\s*:\s*(\d+)', raw_text)
                if match:
                    result[field] = int(match.group(1))
            for field in ["name", "cr", "creature_type", "size", "alignment",
                          "speed", "senses", "languages", "lore"]:
                match = re.search(rf'"{field}"\s*:\s*"([^"]*)"', raw_text)
                if match:
                    result[field] = match.group(1)
            for field in ["abilities", "actions", "damage_resistances",
                          "damage_immunities", "condition_immunities"]:
                match = re.search(rf'"{field}"\s*:\s*\[(.*?)\]', raw_text, re.DOTALL)
                if match:
                    items = re.findall(r'"([^"]*)"', match.group(1))
                    result[field] = items

            if result:
                print(f"[INFO] Partial JSON recovery: got {len(result)} fields")
                return result
        except Exception:
            pass

        print(f"[WARN] JSON parse failed completely")
        print(f"[WARN] Raw text: {raw_text[:200]}...")
        return {}

    def generate_stat_block(
        self,
        name: str,
        cr: str = "1",
        creature_type: str = "Monstrosity",
        size: str = "Medium",
        description: str = "a dangerous fantasy creature",
    ) -> MonsterStatBlock:

        def safe_int(val, default=10):
            if isinstance(val, (int, float)):
                return int(val)
            val = str(val).strip()
            match = re.match(r'[+\-]?\d+', val)
            if match:
                return int(match.group())
            return default

        prompt = STAT_GENERATION_PROMPT.format(
            name=name,
            cr=cr,
            creature_type=creature_type,
            size=size,
            description=description,
        )

        raw = self._generate_text(prompt)
        data = self._parse_stat_json(raw)

        if not data:
            print("[WARN] Failed to generate stats, returning defaults")
            return MonsterStatBlock(name=name, cr=cr, creature_type=creature_type, size=size)

        stat = MonsterStatBlock(
            name=data.get("name", name),
            cr=str(data.get("cr", cr)),
            creature_type=data.get("creature_type", creature_type),
            size=data.get("size", size),
            alignment=data.get("alignment", "Unaligned"),
            hp=safe_int(data.get("hp", 45), 45),
            ac=safe_int(data.get("ac", 13), 13),
            speed=data.get("speed", "30 ft."),
            strength=safe_int(data.get("strength", 10)),
            dexterity=safe_int(data.get("dexterity", 10)),
            constitution=safe_int(data.get("constitution", 10)),
            intelligence=safe_int(data.get("intelligence", 10)),
            wisdom=safe_int(data.get("wisdom", 10)),
            charisma=safe_int(data.get("charisma", 10)),
            attack_bonus=safe_int(data.get("attack_bonus", 3), 3),
            damage_per_round=safe_int(data.get("damage_per_round", 10), 10),
            save_dc=safe_int(data.get("save_dc", 13), 13),
            abilities=data.get("abilities", []),
            actions=data.get("actions", []),
            lore=data.get("lore", ""),
            damage_resistances=data.get("damage_resistances", []),
            damage_immunities=data.get("damage_immunities", []),
            condition_immunities=data.get("condition_immunities", []),
            senses=data.get("senses", "passive Perception 10"),
            languages=data.get("languages", "\u2014"),
        )

        return stat

    def generate_lore(
        self,
        name: str,
        creature_type: str,
        size: str,
        cr: str,
        alignment: str = "Unaligned",
        description: str = "",
    ) -> str:
        prompt = LORE_GENERATION_PROMPT.format(
            name=name,
            creature_type=creature_type,
            size=size,
            cr=cr,
            alignment=alignment,
            description=description,
        )
        return self._generate_text(prompt, max_tokens=512)

    def generate_sd_prompt(self, name: str, description: str) -> str:
        prompt = f"""You are a prompt engineer for an AI image generator. Translate this D&D monster concept into a simple visual illustration caption.
        Name: {name}
        Description: {description}
        
        RULES:
        1. You MUST start your response exactly with: "dnd_monster, fantasy art, {name}, a drawing of a "
        2. Finish the sentence with a simple, literal visual description of the creature. 
        3. Focus purely on physical appearance and colors. No stats or lore.
        
        Caption:"""

        raw_caption = self._generate_text(prompt, max_tokens=75)

        if not raw_caption.startswith("dnd_monster"):
            return f"dnd_monster, fantasy art, {name}, a drawing of a {description}"

        return raw_caption

    def unload_model(self):
        if self.model is not None:
            del self.model
            del self.tokenizer
            self.model = None
            self.tokenizer = None
            gc.collect()
            torch.cuda.empty_cache()
            print("[INFO] LLM unloaded")
