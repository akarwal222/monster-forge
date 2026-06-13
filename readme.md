# Monster Forge

### AI-Powered D&D 5e Monster Trading Card Generator

> *Type a description. Get a fully playable, mechanically balanced monster trading card - art, stats, lore, and all.*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/10wuhiPQPtK8d62D0kd_QG-GIZBWzFhAi?usp=sharing)

---

## Example Outputs

<p align="center">
  <img src="assets/examples/the_ossuary_seraph_front.png" alt="The Ossuary Seraph - Front" width="45%">
  &nbsp;&nbsp;
  <img src="assets/examples/the_ossuary_seraph_back.png" alt="The Ossuary Seraph - Back" width="45%">
</p>
<p align="center"><i>The Ossuary Seraph - CR 12 · Huge Undead · Lawful Neutral</i></p>

<p align="center">
  <img src="assets/examples/the_whispering_monolith_front.png" alt="The Whispering Monolith - Front" width="45%">
  &nbsp;&nbsp;
  <img src="assets/examples/the_whispering_monolith_back.png" alt="The Whispering Monolith - Back" width="45%">
</p>
<p align="center"><i>The Whispering Monolith - CR 15 · Gargantuan Aberration · Chaotic Neutral</i></p>

<details>
<summary><b>See more monsters</b></summary>
<br>

<p align="center">
  <img src="assets/examples/the_alabaster_glutton_front.png" alt="The Alabaster Glutton - Front" width="45%">
  &nbsp;&nbsp;
  <img src="assets/examples/the_alabaster_glutton_back.png" alt="The Alabaster Glutton - Back" width="45%">
</p>
<p align="center"><i>The Alabaster Glutton - CR 6 · Large Ooze · Unaligned</i></p>

<p align="center">
  <img src="assets/examples/the_weeping_glass_front.png" alt="The Weeping Glass - Front" width="45%">
  &nbsp;&nbsp;
  <img src="assets/examples/the_weeping_glass_back.png" alt="The Weeping Glass - Back" width="45%">
</p>
<p align="center"><i>The Weeping Glass - CR 8 · Medium Construct · Lawful Neutral</i></p>

<p align="center">
  <img src="assets/examples/monster_gallery.png" alt="Monster Gallery" width="90%">
</p>
<p align="center"><i>Gallery of generated monsters spanning CR 1/4 to CR 15</i></p>

</details>

---

## What Is This?

Monster Forge is a multimodal generative AI system that produces complete D&D 5th Edition monster trading cards from natural language descriptions. It chains four stages across two neural models and a deterministic rules engine:

| Phase | What Happens | Tech |
|-------|-------------|------|
| **A - Logic & Lore** | LLM generates stat block, abilities, lore + translates prompt to image tags | Gemma 2B (4-bit NF4) |
| **B - Art** | Generates creature portrait in D&D Monster Manual style | SD 1.5 + Custom LoRA |
| **C - Balancing** | Corrects combat math against official DMG CR benchmarks | Rule-based engine (CPU) |
| **D - Card Forge** | Composites everything into print-ready front & back trading cards | PIL layout engine |

Only **one model occupies VRAM at a time** - runs on Colab free tier T4 (16GB).

---

## Architecture

```
User Input (name, CR, type, description)
         │
         ▼
┌──────────────────────────────┐
│  Phase A: Gemma 2B LLM       │  ← 4-bit NF4 quantized
│  • JSON stat block            │     (~2GB VRAM)
│  • Lore & abilities           │
│  • BLIP prompt translation    │
└───────────┬──────────────────┘
            │ unload LLM → free VRAM
            ▼
┌──────────────────────────────┐
│  Phase B: SD 1.5 + LoRA      │  ← lora_v4_dnd (rank=16)
│  • 512×512 creature portrait  │     (~4GB VRAM)
│  • D&D Monster Manual style   │
└───────────┬──────────────────┘
            │ unload SD → free VRAM
            ▼
┌──────────────────────────────┐
│  Phase C: CR Balancer        │  ← CPU only, no GPU
│  • DMG benchmark table        │
│  • HP, AC, DPR, ATK, DC      │
│  • Full audit trail logged    │
└───────────┬──────────────────┘
            │
            ▼
┌──────────────────────────────┐
│  Phase D: Card Renderer      │  ← PIL dynamic layout
│  • Front: art + stats         │
│  • Back: lore + ecology       │
│  • Zero text clipping         │
└──────────────────────────────┘
            │
            ▼
   Front + Back Trading Card PNGs
```

---

## Project Structure

```
monster-forge/
├── configs/
│   └── config.py              # CR benchmarks (DMG p.274), model configs, stat schema
├── models/
│   ├── image_gen.py           # SD 1.5 + LoRA wrapper, BLIP captioning pipeline
│   ├── stat_gen.py            # Gemma 2B stat/lore/prompt-translation (4-bit)
│   ├── balancer.py            # Rule-based CR balancer with full audit trail
│   └── pipeline.py            # Sequential VRAM orchestration (Phase A→B→C→D)
├── evaluation/
│   └── evaluate.py            # 50-monster benchmark + novelty checker
├── interface/
│   └── card_renderer.py       # PIL trading card layout engine
├── notebooks/
│   └── main.ipynb             # Full pipeline notebook (run top to bottom)
├── assets/
│   └── examples/              # Sample output images for README
├── requirements.txt
└── README.md
```

---

## Custom LoRA

The `lora_v4_dnd` adapter was trained on [TravisHudson/DND-Monster-Diffusion](https://huggingface.co/datasets/TravisHudson/DND-Monster-Diffusion) - 247 official Monster Manual-style illustrations auto-captioned using Salesforce BLIP:

| Parameter | Value |
|-----------|-------|
| Base model | `runwayml/stable-diffusion-v1-5` |
| Dataset | 247 D&D creature illustrations |
| Auto-captioning | Salesforce BLIP-image-captioning-base |
| Rank | 16 · Alpha 8 |
| Learning rate | 2e-5 |
| Epochs | 20 |
| Training GPU | NVIDIA A100 80GB |
| Adapter size | ~3MB |

<details>
<summary><b>Hyperparameter grid search</b></summary>
<br>
<p align="center">
  <img src="assets/lora_v4_dnd_grid_test.png" alt="LoRA Grid Search" width="80%">
</p>
<p align="center"><i>Scale (0.4–0.8) × CFG (4.0–7.0). Final: scale 0.6, CFG 5.5.</i></p>
</details>

---

## Evaluation

**50-monster benchmark** - raw LLM stats vs rule-based balanced:

| Metric | Raw LLM | After Balancing |
|--------|---------|-----------------|
| Overall Deviation Score | 0.478 ± 0.168 | 0.175 ± 0.043 |
| Monsters Needing Correction | 49/50 (98%) | - |
| Mean Corrections/Monster | 4.3 | - |
| **Improvement** | | **63.5%** |

HP (92% of monsters) and DPR (88%) are the most commonly wrong stats - small LLMs systematically underestimate combat scaling. The balancer corrects them against the DMG CR benchmark table.

**100% novel** monster names (0 SRD matches). 98% unique within the batch.

---

## Quick Start

### Option 1: Colab (Recommended)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/10wuhiPQPtK8d62D0kd_QG-GIZBWzFhAi?usp=sharing)

Three cells. Everything downloads automatically. Runs on free-tier T4.

### Option 2: Local / JupyterHub

```bash
git clone https://github.com/akarwal222/monster-forge.git
cd monster-forge
pip install -r requirements.txt

# Open notebooks/main.ipynb and run top to bottom
# LoRA weights download automatically via the notebook
```

**Requirements:** NVIDIA GPU ≥ 16GB VRAM, Python 3.10+

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Image Generation | Stable Diffusion v1.5 + Custom LoRA (`lora_v4_dnd`) |
| Text Generation | Google Gemma-2-2B-it (4-bit NF4 quantized) |
| Stat Balancing | Rule-based D&D 5e CR engine (DMG p.274) |
| Auto-captioning | Salesforce BLIP-image-captioning-base |
| Card Rendering | Pillow (PIL) dynamic layout engine |
| Interface | Gradio |
| Training Data | [TravisHudson/DND-Monster-Diffusion](https://huggingface.co/datasets/TravisHudson/DND-Monster-Diffusion) |
| Training GPU | NVIDIA A100 80GB |
| Inference | Colab T4 16GB (free tier) |

---

<p align="center">
  <i>Built with 🎲 for dungeon masters who'd rather fight dragons than design them.</i>
</p>