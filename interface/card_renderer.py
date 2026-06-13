import os
import re
import textwrap
from pathlib import Path
from typing import Dict, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont, ImageFilter

COLORS = {
    "bg_dark": "#1a1410",
    "bg_card": "#2a2218",
    "bg_parchment": "#3d3225",
    "bg_stat_bar": "#1e1a14",
    "border_gold": "#c9a84c",
    "border_dark_gold": "#8b7332",
    "accent_gold": "#e8c860",
    "accent_red": "#c94040",
    "accent_blue": "#4a8fc9",
    "text_white": "#f0e6d3",
    "text_cream": "#d4c5a9",
    "text_gold": "#e8c860",
    "text_dim": "#9a8b72",
    "text_stat_label": "#b8a88a",
    "divider": "#5a4a35",
    "hp_red": "#8b2020",
    "ac_blue": "#2a4a6b",
}

def _load_fonts() -> dict:
    """Load fonts with multiple fallback paths."""
    font_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ]
    font_paths_regular = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    ]

    bold_path = None
    regular_path = None
    for p in font_paths:
        if os.path.exists(p):
            bold_path = p
            break
    for p in font_paths_regular:
        if os.path.exists(p):
            regular_path = p
            break

    def _font(path, size):
        if path:
            try:
                return ImageFont.truetype(path, size)
            except IOError:
                pass
        return ImageFont.load_default()

    return {
        "title": _font(bold_path, 36),
        "subtitle": _font(bold_path, 20),
        "stat_large": _font(bold_path, 32),
        "stat_label": _font(bold_path, 13),
        "stat_value": _font(bold_path, 22),
        "stat_mod": _font(regular_path, 14),
        "body": _font(regular_path, 17),
        "body_bold": _font(bold_path, 17),
        "small": _font(regular_path, 14),
        "cr_badge": _font(bold_path, 28),
    }


FONTS = _load_fonts()

def _hex(color: str) -> str:
    return color if color.startswith("#") else f"#{color}"


def _modifier(score: int) -> str:
    mod = (score - 10) // 2
    return f"+{mod}" if mod >= 0 else str(mod)


def _clean_text(text: str) -> str:
    text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)  
    text = re.sub(r'\*([^*]+)\*', r'\1', text)  
    text = re.sub(r'__([^_]+)__', r'\1', text)  
    text = text.replace("\\n", "\n")
    return text.strip()


def _draw_rounded_rect(draw, xy, radius, fill=None, outline=None, width=1):
    x1, y1, x2, y2 = xy
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def _draw_divider(draw, y, x1=50, x2=700, color=COLORS["divider"]):
    draw.line([(x1, y), (x2, y)], fill=color, width=1)


def _wrap_and_draw(draw, text, x, y, font, fill, max_width=600, line_spacing=4):
    avg_char_width = font.size * 0.55 if hasattr(font, 'size') else 8
    chars_per_line = max(20, int(max_width / avg_char_width))

    wrapper = textwrap.TextWrapper(width=chars_per_line)
    lines = wrapper.wrap(text)

    for line in lines:
        draw.text((x, y), line, fill=fill, font=font)
        bbox = font.getbbox(line)
        line_height = bbox[3] - bbox[1] + line_spacing
        y += line_height

    return y

def create_front_card(
    stat_dict: Dict,
    image_path: Optional[str],
    output_path: str,
    card_width: int = 750,
) -> str:
    
    abilities = stat_dict.get("special_abilities", stat_dict.get("abilities", []))
    actions = stat_dict.get("actions", [])

    base_height = 850  
    for text in abilities:
        base_height += max(40, len(_clean_text(str(text))) // 2 + 30)
    for text in actions:
        base_height += max(40, len(_clean_text(str(text))) // 2 + 30)
    base_height = max(1200, base_height + 100)

    card_height = base_height

    card = Image.new("RGB", (card_width, card_height), COLORS["bg_dark"])
    draw = ImageDraw.Draw(card)

    draw.rounded_rectangle(
        [8, 8, card_width - 8, card_height - 8],
        radius=12, outline=COLORS["border_gold"], width=3
    )
    draw.rounded_rectangle(
        [14, 14, card_width - 14, card_height - 14],
        radius=10, outline=COLORS["border_dark_gold"], width=1
    )

    y = 28

    name = stat_dict.get("name", "Unknown Creature")
    cr = str(stat_dict.get("cr", "?"))
    c_type = stat_dict.get("creature_type", "Unknown")
    size = stat_dict.get("size", "Medium")
    alignment = stat_dict.get("alignment", "Unaligned")

    draw.text((35, y), name.upper(), fill=COLORS["accent_gold"], font=FONTS["title"])

    cr_x = card_width - 90
    draw.rounded_rectangle(
        [cr_x - 5, y + 2, card_width - 30, y + 42],
        radius=6, fill=COLORS["accent_red"], outline=COLORS["border_gold"], width=1
    )
    draw.text((cr_x + 8, y + 5), f"CR {cr}", fill="#ffffff", font=FONTS["subtitle"])

    y += 45

    subtitle = f"{size} {c_type}, {alignment}"
    draw.text((35, y), subtitle, fill=COLORS["text_dim"], font=FONTS["small"])
    y += 25

    _draw_divider(draw, y, 30, card_width - 30, COLORS["border_dark_gold"])
    y += 8

    img_size = 500
    img_x = (card_width - img_size) // 2

    if image_path and os.path.exists(image_path):
        monster_img = Image.open(image_path).convert("RGB")
        monster_img = monster_img.resize((img_size, img_size), Image.Resampling.LANCZOS)

        frame_pad = 4
        draw.rectangle(
            [img_x - frame_pad, y - frame_pad,
             img_x + img_size + frame_pad, y + img_size + frame_pad],
            outline=COLORS["border_gold"], width=3
        )
        card.paste(monster_img, (img_x, y))
    else:
        draw.rectangle(
            [img_x, y, img_x + img_size, y + img_size],
            fill=COLORS["bg_stat_bar"], outline=COLORS["border_dark_gold"], width=2
        )
        draw.text(
            (img_x + 180, y + 240), "No Image",
            fill=COLORS["text_dim"], font=FONTS["subtitle"]
        )

    y += img_size + 12

    _draw_divider(draw, y, 30, card_width - 30, COLORS["border_dark_gold"])
    y += 10

    hp = stat_dict.get("hp", 0)
    ac = stat_dict.get("ac", 0)
    speed = stat_dict.get("speed", "30 ft.")

    stats_data = [
        ("HP", str(hp), COLORS["accent_red"]),
        ("AC", str(ac), COLORS["accent_blue"]),
        ("SPEED", str(speed), COLORS["accent_gold"]),
    ]

    stat_box_w = (card_width - 80) // 3
    for i, (label, value, color) in enumerate(stats_data):
        sx = 35 + i * stat_box_w
        draw.rounded_rectangle(
            [sx, y, sx + stat_box_w - 10, y + 55],
            radius=6, fill=COLORS["bg_stat_bar"], outline=COLORS["divider"], width=1
        )
        draw.text((sx + 8, y + 4), label, fill=COLORS["text_stat_label"], font=FONTS["stat_label"])
        draw.text((sx + 8, y + 22), value, fill=color, font=FONTS["stat_value"])

    y += 65

    abilities_map = stat_dict.get("abilities", {})
    if isinstance(abilities_map, dict):
        ability_names = ["STR", "DEX", "CON", "INT", "WIS", "CHA"]
        ability_keys = ["STR", "DEX", "CON", "INT", "WIS", "CHA"]
    else:
        ability_names = ["STR", "DEX", "CON", "INT", "WIS", "CHA"]
        ability_keys = None

    ab_box_w = (card_width - 80) // 6
    for i, ab_name in enumerate(ability_names):
        ax = 35 + i * ab_box_w

        if ability_keys and isinstance(abilities_map, dict):
            score = abilities_map.get(ab_name, 10)
        else:
            key_map = {
                "STR": "strength", "DEX": "dexterity", "CON": "constitution",
                "INT": "intelligence", "WIS": "wisdom", "CHA": "charisma"
            }
            score = stat_dict.get(key_map.get(ab_name, ""), 10)

        score = int(score) if score else 10
        mod = _modifier(score)

        draw.rounded_rectangle(
            [ax, y, ax + ab_box_w - 6, y + 60],
            radius=4, fill=COLORS["bg_stat_bar"], outline=COLORS["divider"], width=1
        )
        label_bbox = FONTS["stat_label"].getbbox(ab_name)
        label_w = label_bbox[2] - label_bbox[0]
        draw.text(
            (ax + (ab_box_w - 6 - label_w) // 2, y + 4),
            ab_name, fill=COLORS["text_stat_label"], font=FONTS["stat_label"]
        )
        score_str = str(score)
        score_bbox = FONTS["stat_value"].getbbox(score_str)
        score_w = score_bbox[2] - score_bbox[0]
        draw.text(
            (ax + (ab_box_w - 6 - score_w) // 2, y + 20),
            score_str, fill=COLORS["text_white"], font=FONTS["stat_value"]
        )
        mod_bbox = FONTS["stat_mod"].getbbox(f"({mod})")
        mod_w = mod_bbox[2] - mod_bbox[0]
        mod_color = COLORS["text_gold"] if not mod.startswith("-") else COLORS["accent_red"]
        draw.text(
            (ax + (ab_box_w - 6 - mod_w) // 2, y + 44),
            f"({mod})", fill=mod_color, font=FONTS["stat_mod"]
        )

    y += 70

    _draw_divider(draw, y, 30, card_width - 30, COLORS["border_dark_gold"])
    y += 10

    special_abilities = stat_dict.get("special_abilities", stat_dict.get("abilities", []))
    if isinstance(special_abilities, list) and special_abilities:
        draw.text((35, y), "TRAITS", fill=COLORS["accent_gold"], font=FONTS["subtitle"])
        y += 28

        for ability in special_abilities:
            text = _clean_text(str(ability))
            parts = text.split(". ", 1)
            if len(parts) == 2 and len(parts[0]) < 40:
                draw.text((35, y), f"◆ {parts[0]}.", fill=COLORS["text_gold"], font=FONTS["body_bold"])
                y += 22
                y = _wrap_and_draw(draw, parts[1], 50, y, FONTS["body"], COLORS["text_cream"], max_width=650)
            else:
                y = _wrap_and_draw(draw, f"◆ {text}", 35, y, FONTS["body"], COLORS["text_cream"], max_width=665)
            y += 8

        _draw_divider(draw, y, 30, card_width - 30, COLORS["border_dark_gold"])
        y += 10

    if isinstance(actions, list) and actions:
        draw.text((35, y), "ACTIONS", fill=COLORS["accent_red"], font=FONTS["subtitle"])
        y += 28

        for action in actions:
            text = _clean_text(str(action))
            parts = text.split(". ", 1)
            if len(parts) == 2 and len(parts[0]) < 40:
                draw.text((35, y), f"⚔ {parts[0]}.", fill=COLORS["text_gold"], font=FONTS["body_bold"])
                y += 22
                y = _wrap_and_draw(draw, parts[1], 50, y, FONTS["body"], COLORS["text_cream"], max_width=650)
            else:
                y = _wrap_and_draw(draw, f"⚔ {text}", 35, y, FONTS["body"], COLORS["text_cream"], max_width=665)
            y += 8

    final_height = min(y + 40, card_height)
    card = card.crop((0, 0, card_width, final_height))

    draw = ImageDraw.Draw(card)
    draw.rounded_rectangle(
        [8, final_height - 20, card_width - 8, final_height - 8],
        radius=6, fill=COLORS["bg_dark"]
    )
    draw.line([(8, final_height - 12), (card_width - 8, final_height - 12)],
              fill=COLORS["border_gold"], width=3)

    card.save(output_path, quality=95)
    return output_path

def create_back_card(
    stat_dict: Dict,
    output_path: str,
    card_width: int = 750,
) -> str:
    
    name = stat_dict.get("name", "Unknown Creature")
    lore = _clean_text(stat_dict.get("lore", "No lore has been recorded for this creature."))

    base_height = 250
    base_height += max(100, len(lore) // 2 + 60)

    resistances = stat_dict.get("damage_resistances", [])
    immunities = stat_dict.get("damage_immunities", [])
    cond_immunities = stat_dict.get("condition_immunities", [])
    senses = stat_dict.get("senses", "")
    languages = stat_dict.get("languages", "")

    if resistances:
        base_height += 30
    if immunities:
        base_height += 30
    if cond_immunities:
        base_height += 30
    if senses:
        base_height += 30
    if languages:
        base_height += 30

    card_height = max(500, base_height + 80)

    card = Image.new("RGB", (card_width, card_height), COLORS["bg_dark"])
    draw = ImageDraw.Draw(card)

    draw.rounded_rectangle(
        [8, 8, card_width - 8, card_height - 8],
        radius=12, outline=COLORS["border_gold"], width=3
    )
    draw.rounded_rectangle(
        [14, 14, card_width - 14, card_height - 14],
        radius=10, outline=COLORS["border_dark_gold"], width=1
    )

    y = 30

    draw.text((35, y), name.upper(), fill=COLORS["accent_gold"], font=FONTS["title"])
    y += 45

    label = "LORE & ECOLOGY"
    label_bbox = FONTS["subtitle"].getbbox(label)
    label_w = label_bbox[2] - label_bbox[0]
    label_x = (card_width - label_w) // 2

    line_y = y + 10
    draw.line([(35, line_y), (label_x - 15, line_y)], fill=COLORS["border_dark_gold"], width=1)
    draw.text((label_x, y), label, fill=COLORS["text_dim"], font=FONTS["subtitle"])
    draw.line([(label_x + label_w + 15, line_y), (card_width - 35, line_y)],
              fill=COLORS["border_dark_gold"], width=1)
    y += 35

    paragraphs = lore.split("\n")
    for para in paragraphs:
        para = para.strip()
        if not para:
            y += 10
            continue
        y = _wrap_and_draw(draw, para, 40, y, FONTS["body"], COLORS["text_cream"], max_width=660, line_spacing=6)
        y += 12

    y += 10
    _draw_divider(draw, y, 30, card_width - 30, COLORS["border_dark_gold"])
    y += 15

    def _draw_info_line(label, value, y_pos):
        draw.text((35, y_pos), f"{label}: ", fill=COLORS["text_stat_label"], font=FONTS["body_bold"])
        label_bbox = FONTS["body_bold"].getbbox(f"{label}: ")
        lw = label_bbox[2] - label_bbox[0]
        if isinstance(value, list):
            value = ", ".join(str(v) for v in value)
        draw.text((35 + lw, y_pos), str(value), fill=COLORS["text_cream"], font=FONTS["body"])
        return y_pos + 25

    if resistances:
        y = _draw_info_line("Damage Resistances", resistances, y)
    if immunities:
        y = _draw_info_line("Damage Immunities", immunities, y)
    if cond_immunities:
        y = _draw_info_line("Condition Immunities", cond_immunities, y)
    if senses:
        y = _draw_info_line("Senses", senses, y)
    if languages:
        y = _draw_info_line("Languages", languages, y)

    final_height = min(y + 40, card_height)
    card = card.crop((0, 0, card_width, final_height))

    draw = ImageDraw.Draw(card)
    draw.line([(8, final_height - 12), (card_width - 8, final_height - 12)],
              fill=COLORS["border_gold"], width=3)

    card.save(output_path, quality=95)
    return output_path
