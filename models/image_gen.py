import gc
from pathlib import Path
from typing import List, Optional

import torch

from configs.config import ImageGenConfig


def build_image_prompt(
    name: str,
    creature_type: str,
    size: str,
    cr: str,
    extra_details: str = "",
    use_lora_trigger: bool = True,
) -> str:
    tags = []

    if use_lora_trigger:
        tags.append("dnd_monster")
        tags.append("fantasy art")

    type_tags = {
        "Aberration": ["eldritch creature", "tentacles", "alien horror"],
        "Beast": ["wild beast", "animal", "natural creature"],
        "Celestial": ["angelic being", "divine", "wings", "radiant"],
        "Construct": ["golem", "mechanical", "construct", "metal"],
        "Dragon": ["dragon", "scales", "wings", "fangs"],
        "Elemental": ["elemental", "energy", "magical aura"],
        "Fey": ["fairy", "mystical", "woodland spirit"],
        "Fiend": ["demon", "hellish", "fiend", "horns"],
        "Giant": ["giant", "towering", "humanoid"],
        "Humanoid": ["humanoid", "warrior", "armored"],
        "Monstrosity": ["monster", "chimeric", "beast", "fearsome"],
        "Ooze": ["slime", "amorphous", "ooze", "blob"],
        "Plant": ["plant creature", "vines", "overgrown"],
        "Undead": ["undead", "skeleton", "necrotic", "decayed"],
    }
    tags.extend(type_tags.get(creature_type, ["fantasy creature"]))

    size_tags = {
        "Tiny": "tiny creature",
        "Small": "small creature",
        "Medium": "medium creature",
        "Large": "large creature",
        "Huge": "massive creature",
        "Gargantuan": "colossal creature",
    }
    if size in size_tags:
        tags.append(size_tags[size])

    cr_val = float(cr.replace("1/8", "0.125").replace("1/4", "0.25").replace("1/2", "0.5"))
    if cr_val >= 10:
        tags.extend(["glowing eyes", "powerful", "menacing aura"])
    elif cr_val >= 5:
        tags.extend(["dangerous", "battle-ready"])

    if extra_details:
        tags.append(extra_details)

    prompt = ", ".join(tags)
    return prompt.strip()


class MonsterImageGenerator:

    def __init__(self, cfg: ImageGenConfig, device: Optional[torch.device] = None):
        self.cfg = cfg
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.pipe = None

    def load_model(self):
        if self.pipe is not None:
            print("[INFO] Stable Diffusion already loaded")
            return

        print(f"[INFO] Loading Stable Diffusion: {self.cfg.base_model}")
        from diffusers import StableDiffusionPipeline

        self.pipe = StableDiffusionPipeline.from_pretrained(
            self.cfg.base_model,
            torch_dtype=torch.float16,
            safety_checker=None,
        )
        self.pipe = self.pipe.to(self.device)

        self.pipe.enable_attention_slicing()
        try:
            self.pipe.enable_xformers_memory_efficient_attention()
            print("[INFO] xformers enabled")
        except Exception:
            print("[INFO] xformers not available, using attention slicing")

        if self.cfg.lora_weights:
            lora_path = self.cfg.lora_weights
            try:
                print(f"[INFO] Loading LoRA weights: {lora_path}")
                self.pipe.load_lora_weights(lora_path)
                print("[INFO] LoRA loaded successfully")
            except Exception as e:
                print(f"[WARN] LoRA loading failed: {e}")
                print("[INFO] Continuing with base SD model")

        print("[INFO] Stable Diffusion ready")

    def generate(
        self,
        prompt: str,
        negative_prompt: Optional[str] = None,
        seed: Optional[int] = None,
        num_images: int = 1,
    ) -> list:
        self.load_model()

        neg = negative_prompt or self.cfg.negative_prompt
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
        elif self.cfg.seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(self.cfg.seed)

        result = self.pipe(
            prompt=prompt,
            negative_prompt=neg,
            num_inference_steps=self.cfg.num_inference_steps,
            guidance_scale=self.cfg.guidance_scale,
            height=self.cfg.height,
            width=self.cfg.width,
            num_images_per_prompt=num_images,
            generator=generator,
        )
        return result.images

    def generate_monster_art(
        self,
        name: str,
        creature_type: str,
        size: str,
        cr: str,
        extra_details: str = "",
        seed: Optional[int] = None,
    ) -> "PIL.Image":
        has_lora = self.cfg.lora_weights is not None
        prompt = build_image_prompt(
            name, creature_type, size, cr, extra_details,
            use_lora_trigger=has_lora,
        )
        print(f"[IMG] Prompt: {prompt[:80]}...")
        images = self.generate(prompt, seed=seed)
        return images[0]

    def unload_model(self):
        if self.pipe is not None:
            del self.pipe
            self.pipe = None
            gc.collect()
            torch.cuda.empty_cache()
            print("[INFO] Stable Diffusion unloaded")


def _save_lora_diffusers(unet, save_path: Path):
    from safetensors.torch import save_file

    try:
        from peft import get_peft_model_state_dict
        from diffusers.utils import convert_state_dict_to_diffusers

        peft_state = get_peft_model_state_dict(unet)
        diffusers_state = convert_state_dict_to_diffusers(peft_state)
        save_file(diffusers_state, str(save_path / "pytorch_lora_weights.safetensors"))
        print(f"    Saved {len(diffusers_state)} LoRA tensors (via diffusers converter)")
        return
    except ImportError:
        pass
    except Exception as e:
        print(f"    [INFO] diffusers converter failed ({e}), trying manual conversion...")

    try:
        from peft import get_peft_model_state_dict

        peft_state = get_peft_model_state_dict(unet)

        converted = {}
        for key, value in peft_state.items():
            new_key = key
            new_key = new_key.replace("base_model.model.", "")
            new_key = new_key.replace(".lora_A.weight", ".lora.down.weight")
            new_key = new_key.replace(".lora_B.weight", ".lora.up.weight")
            new_key = new_key.replace(".lora_A.default.weight", ".lora.down.weight")
            new_key = new_key.replace(".lora_B.default.weight", ".lora.up.weight")
            converted[new_key] = value.detach().cpu()

        save_file(converted, str(save_path / "pytorch_lora_weights.safetensors"))
        print(f"    Saved {len(converted)} LoRA tensors (via PEFT state dict)")
        return
    except Exception as e:
        print(f"    [INFO] PEFT state dict approach failed ({e}), trying raw extraction...")

    lora_state_dict = {}
    for name, param in unet.named_parameters():
        if "lora_" in name and param.requires_grad:
            clean = name.replace("base_model.model.", "")
            clean = clean.replace(".lora_A.default.weight", ".lora.down.weight")
            clean = clean.replace(".lora_B.default.weight", ".lora.up.weight")
            lora_state_dict[clean] = param.detach().cpu()

    save_file(lora_state_dict, str(save_path / "pytorch_lora_weights.safetensors"))
    print(f"    Saved {len(lora_state_dict)} LoRA tensors (raw extraction)")


def train_lora(cfg: "LoRATrainingConfig", device: Optional[torch.device] = None):
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import Dataset, DataLoader
    from torchvision import transforms
    from PIL import Image
    from datasets import load_dataset

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[LORA] Loading dataset from: {cfg.train_data_dir}")
    if cfg.train_data_dir == 'auto':
        hf_dataset = load_dataset("pookie3000/pookie-pixel-512")
    else:
        hf_dataset = load_dataset("imagefolder", data_dir=cfg.train_data_dir)

    if "train" in hf_dataset:
        hf_data = hf_dataset["train"]
    else:
        split_name = list(hf_dataset.keys())[0]
        hf_data = hf_dataset[split_name]

    print(f"[LORA] Dataset loaded: {len(hf_data)} samples")
    print(f"[LORA] Columns: {hf_data.column_names}")

    class PixelArtDataset(Dataset):

        def __init__(self, hf_data, resolution=512):
            self.hf_data = hf_data
            self.transform = transforms.Compose([
                transforms.Resize((resolution, resolution)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ])

            cols = hf_data.column_names
            self.image_col = next(
                (c for c in cols if c in ("image", "img", "pixel_values")),
                cols[0]
            )
            self.caption_col = next(
                (c for c in cols if c in ("text", "caption", "prompt", "label", "description")),
                None
            )
            print(f"[LORA] Image column: '{self.image_col}'")
            print(f"[LORA] Caption column: '{self.caption_col or 'None (using defaults)'}'")

        def __len__(self):
            return len(self.hf_data)

        def __getitem__(self, idx):
            item = self.hf_data[idx]

            img = item[self.image_col]
            if not isinstance(img, Image.Image):
                img = Image.open(img)
            img = img.convert("RGB")
            img = self.transform(img)

            try:
                image_path = item['image'].filename 
                txt_path = image_path.replace('.png', '.txt').replace('.jpg', '.txt')

                with open(txt_path, 'r', encoding='utf-8') as f:
                    caption = f.read().strip()
            except Exception as e:
                print(f"[WARN] Failed to read text file for {item.get('image', 'unknown')}: {e}")
                caption = "dnd_monster, fantasy art"

            return {"pixel_values": img, "caption": caption}

    dataset = PixelArtDataset(hf_data, cfg.resolution)
    dataloader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=0,
    )

    sample = dataset[0]
    print(f"[LORA] Sample shape: {sample['pixel_values'].shape}")
    print(f"[LORA] Sample caption: '{sample['caption'][:80]}'")

    print("[LORA] Loading base model for fine-tuning...")
    from diffusers import AutoencoderKL, UNet2DConditionModel, DDPMScheduler
    from transformers import CLIPTextModel, CLIPTokenizer

    base = "runwayml/stable-diffusion-v1-5"

    tokenizer = CLIPTokenizer.from_pretrained(base, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(
        base, subfolder="text_encoder", torch_dtype=torch.float16
    ).to(device)
    vae = AutoencoderKL.from_pretrained(
        base, subfolder="vae", torch_dtype=torch.float16
    ).to(device)
    unet = UNet2DConditionModel.from_pretrained(
        base, subfolder="unet", torch_dtype=torch.float16
    ).to(device)
    noise_scheduler = DDPMScheduler.from_pretrained(base, subfolder="scheduler")

    text_encoder.requires_grad_(False)
    vae.requires_grad_(False)

    lora_config = LoraConfig(
        r=cfg.rank,
        lora_alpha=cfg.alpha,
        target_modules=["to_q", "to_v", "to_k", "to_out.0"],
        lora_dropout=0.05,
    )
    unet = get_peft_model(unet, lora_config)
    unet.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        unet.parameters(), lr=cfg.learning_rate, weight_decay=1e-4,
    )

    print(f"\n[LORA] Training for {cfg.num_epochs} epochs on {len(dataset)} images...")
    print(f"[LORA] Effective batch size: {cfg.batch_size * cfg.gradient_accumulation_steps}")
    unet.train()

    for epoch in range(1, cfg.num_epochs + 1):
        total_loss = 0
        num_steps = 0

        for step, batch in enumerate(dataloader):
            pixel_values = batch["pixel_values"].to(device, dtype=torch.float16)
            captions = batch["caption"]

            tokens = tokenizer(
                captions, padding="max_length", max_length=77,
                truncation=True, return_tensors="pt",
            ).input_ids.to(device)
            encoder_hidden = text_encoder(tokens).last_hidden_state

            with torch.no_grad():
                latents = vae.encode(pixel_values).latent_dist.sample() * 0.18215

            noise = torch.randn_like(latents)
            timesteps = torch.randint(0, 1000, (latents.shape[0],), device=device).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            noise_pred = unet(noisy_latents, timesteps, encoder_hidden).sample

            loss = torch.nn.functional.mse_loss(noise_pred, noise)
            loss.backward()

            if (step + 1) % cfg.gradient_accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()

            total_loss += loss.item()
            num_steps += 1

        avg_loss = total_loss / max(num_steps, 1)
        print(f"  Epoch {epoch}/{cfg.num_epochs} | Loss: {avg_loss:.4f}")

        if epoch % cfg.save_every_n_epochs == 0:
            save_path = output_dir / f"lora_epoch_{epoch}"
            save_path.mkdir(parents=True, exist_ok=True)
            _save_lora_diffusers(unet, save_path)
            print(f"  [CKPT] Saved to {save_path}")

    final_path = output_dir / "lora_final"
    final_path.mkdir(parents=True, exist_ok=True)
    _save_lora_diffusers(unet, final_path)
    print(f"\n[LORA] Training complete!")
    print(f"[LORA] Final weights: {final_path}")
    print(f"[LORA] Upload to HuggingFace Hub for Colab inference")

    del unet, vae, text_encoder
    gc.collect()
    torch.cuda.empty_cache()