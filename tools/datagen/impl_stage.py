"""The `impl` stage: what the engine implements so far (M3+ incremental conformance; 11 §3 targeted fuzz).

impl = core (05 §1.1) + every v0 entity whose mechanics the engine supports, so that conformance corpora drawn from
it (oracle.js gen --teams stage:impl, --require <entity>) only exercise implemented code. Moves join through
SUPPORTED_REFS: a DATA_ONLY move qualifies when its census data_refs only name supported conditions and it has no
core_refs; other entities are listed by id in EXTRA as their handlers land. Output: data/export/stages/impl.json.

    python -I tools/datagen/impl_stage.py
"""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
EXPORT = ROOT / "data" / "export"

# census data_refs kind -> condition ids the engine implements (vgcjax/effects)
SUPPORTED_REFS = {
    "status": {"brn", "par", "psn", "tox", "slp", "frz"},
    "volatile": {"flinch", "confusion", "partiallytrapped"},
    "weather": {"sunnyday", "raindance", "sandstorm", "snowscape"},
    "terrain": {"electricterrain", "grassyterrain", "psychicterrain", "mistyterrain"},
}
# entities implemented beyond the data-only rule, by kind (filled in as handlers land)
EXTRA: dict[str, set[str]] = {
    # cosmetic formes without their own Pokedex entry (not in the v0 list; same data as the base species)
    "species": {"alcremiesaltedcream"},
    "moves": {"crushgrip", "dragonenergy", "magmastorm", "thundercage",   # Reg M-D (callbacks / partial trap)
              "orderup", "conversion", "conversion2", "doodle",                                  # Reg M-D (batch_md)
              "protect", "detect", "wideguard", "fakeout", "feint",     # effects/protect.py (Quick Guard: no learner yet)
              "tailwind", "trickroom", "reflect", "lightscreen",         # effects/field.py
              "sunnyday", "raindance", "sandstorm", "snowscape",         # effects/weather.py
              "weatherball", "thunder", "hurricane", "blizzard",
              "electricterrain", "grassyterrain", "psychicterrain", "mistyterrain",    # effects/terrain.py
              "taunt", "followme", "ragepowder", "helpinghand", "partingshot",         # effects/disables.py
              "quickguard", "ironhead", "toxic", "lowkick", "grassknot", "heavyslam", "heatcrash", "lastrespects",
              "stompingtantrum", "temperflare", "eruption", "waterspout", "acrobatics", "powertrip", "storedpower",
              "ragefist", "risingvoltage", "superfang", "grassyglide", "suckerpunch", "psychicfangs", "brickbreak",
              "terrainpulse",                                                          # effects/move_callbacks.py
              "spikyshield", "banefulbunker", "kingsshield", "auroraveil", "knockoff", "throatchop", "direclaw",
              "triattack", "alluringvoice", "freezedry", "haze",                       # effects/moves_b1.py
              "hyperbeam", "gigaimpact", "meteorassault", "blastburn", "frenzyplant", "hydrocannon", "rockwrecker",
              "electroshot", "solarbeam", "solarblade", "meteorbeam", "skyattack",     # effects/locked.py
              "expandingforce",                                                        # effects/move_callbacks.py
              "perishsong", "yawn", "clangoroussoul", "roost", "encore", "imprison", "trick", "steelroller", "doubleshock", "glaiverush", "disable",
              "assurance", "payback", "hardpress", "lashout", "gyroball", "hex", "facade", "venoshock", "poltergeist",
              "firstimpression", "upperhand", "tripleaxel", "finalgambit", "endeavor", "steelbeam", "icespinner",
              "bind", "firespin", "infestation", "sandtomb", "snaptrap", "whirlpool", "wrap",   # effects/volatiles.py
              "stealthrock", "spikes", "toxicspikes", "stickyweb",                     # effects/hazards.py
              "phantomforce",                                                          # effects/locked.py
              "healingwish", "stoneaxe", "healpulse", "strengthsap", "soak", "pollenpuff",
              "substitute", "revivalblessing",                                         # effects/moves_b2.py
              "explosion", "selfdestruct",
              "beatup", "psychicnoise", "ragingbull", "highjumpkick", "ceaselessedge", "bugbite", "mortalspin",
              "watershuriken",                                                        # effects/batch_damaging.py
              "batonpass", "skillswap", "worryseed", "psychup", "transform",          # effects/batch_copy.py
              "leechseed", "bellydrum", "focusenergy", "quash", "allyswitch", "destinybond", "noretreat",
              "dragoncheer", "chillyreception", "round",                               # effects/batch_utility.py
              "octolock", "outrage", "lastresort", "synthesis", "moonlight", "mirrorcoat", "counter", "endure",
              "electrify", "wish", "supercellslam", "shedtail", "simplebeam", "entrainment",
              "focuspunch",                                                            # effects/batch7c.py
              "attract", "rest", "reversal", "fairylock", "magicpowder", "minimize", "stockpile", "curse",
              "instruct",                                                             # effects/batch8a.py
              "avalanche", "painsplit", "afteryou", "mistyexplosion", "fly", "gravity", "fling",    # effects/batch8b.py
              "clearsmog", "burningjealousy", "ficklebeam", "speedswap", "barbbarrage", "shellsidearm", "defog",
              "flail", "metalburst",                                                  # effects/batch9a.py
              "healbell", "thrash", "futuresight", "saltcure", "safeguard", "acupressure", "gravapple", "burnup",
              "morningsun"},                                                           # effects/batch9b.py
    "abilities": {"toxicboost", "transistor", "dragonsmaw", "waterveil", "watercompaction", "specialorder",
                  "stormdrain", "download", "commander", "costar", "slowstart",     # Reg M-D (batch_md)
                  "colorchange", "battlebond", "opportunist",
                  "imposter", "protean", "libero",                              # effects/batch_copy.py
                  "magicbounce", "queenlymajesty", "sturdy", "stancechange", "parentalbond", "trace", "unaware", "lightningrod", "mirrorarmor", "toxicdebris", "drought", "drizzle", "sandstream", "snowwarning", "electricsurge", "grassysurge", "psychicsurge",
                  "mistysurge", "cloudnine", "intimidate", "pressure", "unnerve", "frisk",    # effects/abilities.py
                  "technician", "toughclaws", "ironfist", "sharpness", "megalauncher", "strongjaw", "reckless",
                  "punkrock", "sandforce", "hugepower", "purepower", "hustle", "guts", "blaze", "torrent",
                  "overgrow", "swarm", "thickfat", "solarpower", "multiscale", "filter", "solidrock", "friendguard",
                  "sniper", "adaptability", "compoundeyes",                                   # effects/ability_mods.py
                  "limber", "insomnia", "vitalspirit", "immunity", "waterveil", "waterbubble", "magmaarmor",
                  "leafguard", "purifyingsalt", "innerfocus", "owntempo", "oblivious", "clearbody", "whitesmoke",
                  "hypercutter", "keeneye", "bigpecks", "scrappy", "guarddog", "sweetveil", "flowerveil",
                  "voltabsorb", "waterabsorb", "eartheater", "sapsipper", "motordrive", "flashfire", "soundproof",
                  "bulletproof", "telepathy", "goodasgold", "static", "flamebody", "poisonpoint", "roughskin",
                  "stamina", "weakarmor", "gooey", "effectspore", "poisontouch", "spicyspray", "justified", "rattled",
                  "defiant", "competitive", "speedboost", "regenerator", "naturalcure", "angerpoint", "steadfast",
                  "unburden", "aerilate", "pixilate", "noguard", "fairyaura", "prankster", "rockhead",
                  "chlorophyll", "swiftswim", "sandrush",                                     # batch C1a
                  "armortail", "contrary", "shadowtag", "hospitality",                        # batch C1b
                  "cursedbody", "snowcloak", "liquidvoice", "auraguard", "thermalexchange", "galewings",
                  "infiltrator", "emergencyexit", "sheerforce",                                # batch C2a / C3
                  "sandveil", "overcoat", "damp", "raindish", "dryskin", "superluck", "healer",
                  "cutecharm",                                                                 # effects/batch_passive.py
                  "synchronize", "moody", "magician", "berserk", "electromorphosis", "cudchew", "moxie",
                  "supremeoverlord", "moldbreaker",
                  "firemane", "piercingdrill", "disguise", "illusion",                   # effects/batch_forme.py
                  "megasol", "unseenfist", "skilllink", "eelevate", "stalwart",          # effects/batch7a.py
                  "heatproof", "magicguard", "rivalry", "pickpocket", "gluttony", "shedskin",
                  "quickdraw", "furcoat",                                                    # effects/batch7b.py
                  "simple",                                                                  # effects/batch7c.py (Simple Beam)
                  "zerotohero", "icebody", "surgesurfer", "marvelscale",                    # effects/batch8c.py
                  "refrigerate", "dragonize",                                                # effects/batch8b.py (-ate)
                  "wanderingspirit", "heavymetal", "aromaveil", "tangledfeet", "symbiosis", "illuminate",
                  "slushrush", "mummy", "seedsower", "analytic", "curiousmedicine"},         # effects/batch9c.py
                                                                                              # effects/ability_blocks.py
    "items": {"choiceband", "choicespecs", "assaultvest", "flameorb", "toxicorb", "weaknesspolicy",  # Reg M-D (batch_md)
              "adrenalineorb", "mirrorherb",
              "latiasite", "latiosite", "heatranite",
              "kangaskhanite", "lumberry", "sceptilite", "bindingband", "blackbelt", "blackglasses", "charcoal", "dragonfang", "fairyfeather", "hardstone", "magnet", "metalcoat",
              "miracleseed", "mysticwater", "nevermeltice", "poisonbarb", "sharpbeak", "silkscarf", "silverpowder",
              "softsand", "spelltag", "twistedspoon", "lifeorb", "expertbelt", "leftovers", "rockyhelmet",
              "focussash", "lightclay", "heatrock", "damprock", "smoothrock", "icyrock", "terrainextender",
              "sitrusberry", "babiriberry", "chartiberry", "chopleberry", "cobaberry", "colburberry", "habanberry",
              "kasibberry", "kebiaberry", "occaberry", "passhoberry", "payapaberry", "rindoberry", "roseliberry",
              "shucaberry", "tangaberry", "wacanberry", "yacheberry", "choicescarf",                          # + effects/berries.py
              "grassyseed", "electricseed", "psychicseed", "mistyseed", "ejectbutton", "whiteherb", "widelens",
              "scopelens", "muscleband", "wiseglasses", "brightpowder", "normalgem",   # effects/batch_passive.py
              "chestoberry",
              "airballoon", "mentalherb",                                                     # effects/batch_forme.py
              "leek", "lightball", "metronome", "zoomlens",                                   # effects/batch7a.py
              "quickclaw", "bigroot", "redcard",                                              # effects/batch7b.py
              "ironball", "shellbell", "leppaberry",                                          # effects/batch8b.py
              "kingsrock", "persimberry"},                                                    # effects/batch9c.py
                                                                                              # effects/items.py
    "conditions": {"commanding", "commanded",                                 # Reg M-D (batch_md Commander)
                   "protect", "stall", "wideguard", "quickguard", "tailwind", "trickroom", "reflect", "lightscreen",
                   "sunnyday", "raindance", "sandstorm", "snowscape",
                   "electricterrain", "grassyterrain", "psychicterrain", "mistyterrain",
                   "taunt", "choicelock", "followme", "ragepowder", "helpinghand",
                   "spikyshield", "banefulbunker", "kingsshield", "auroraveil", "throatchop",
                   "mustrecharge", "twoturnmove", "perishsong", "yawn", "roost", "encore", "imprison", "glaiverush", "disable",
                   "gem", "attract", "healblock",
                   "leechseed", "focusenergy", "dragoncheer", "noretreat", "trapped", "destinybond", "allyswitch",
                   "chillyreception",                                        # effects/batch_utility.py
                   "charge",                                                  # Electromorphosis (batch_reactive.py)
                   "metronome",                                               # Metronome item (batch7a.py)
                   "octolock", "lockedmove", "mirrorcoat", "counter", "endure", "electrify", "wish",
                   "focuspunch",                                              # effects/batch7c.py
                   "curse", "stockpile", "minimize", "fairylock",            # effects/batch8a.py
                   "fly", "gravity", "fling",                                # effects/batch8b.py
                   "futuremove", "saltcure", "safeguard"},                    # effects/batch9b.py
}


def supported_move(rec: dict) -> bool:
    if rec.get("class") != "DATA_ONLY" or rec.get("core_refs"):
        return False
    for kind, conds in (rec.get("data_refs") or {}).items():
        if kind not in SUPPORTED_REFS or not set(conds) <= SUPPORTED_REFS[kind]:
            return False
    return True


def main() -> None:
    core = json.loads((EXPORT / "stages" / "core.json").read_text())
    v0 = json.loads((EXPORT / "stages" / "v0.json").read_text())
    census = json.loads((EXPORT / "handler_census.json").read_text())["records"]
    species_data = json.loads((EXPORT / "species.json").read_text())
    abilities = set(core["abilities"]) | EXTRA["abilities"]
    toid = lambda s: "".join(ch for ch in s.lower() if ch.isalnum())  # noqa: E731
    species = set(core["species"]) | {s for s in v0["species"] if any(
        toid(a) in abilities for a in species_data[s]["abilities"].values())}
    species |= {s for s in EXTRA["species"] if toid(species_data[s]["baseSpecies"]) in species}
    # Mega Stones (effects/mega.py) whose base species is in the pool and whose Mega's ability is implemented
    items_data = json.loads((EXPORT / "items.json").read_text())
    megas = set()
    for it in v0["items"]:
        for base, mega in (items_data.get(it, {}).get("megaStone") or {}).items():
            md = species_data.get(toid(mega), {})
            if toid(base) in species and toid(md.get("abilities", {}).get("0", "")) in abilities:
                megas.add(it)
    moves = set(core["moves"]) | {m for m in v0["moves"] if supported_move(census["move"].get(m, {}))} | EXTRA["moves"]
    conds = set(core["conditions"]) | set().union(*SUPPORTED_REFS.values()) | EXTRA["conditions"]
    out = {
        "stage": "impl",
        "species": sorted(species),
        "moves": sorted(moves),
        "abilities": sorted(abilities),
        "items": sorted(set(core["items"]) | EXTRA["items"] | megas),
        "conditions": sorted(conds),
        "implemented_conditions": sorted(set().union(*SUPPORTED_REFS.values()) | EXTRA["conditions"]),
        "meta": {"rule": "core + DATA_ONLY v0 moves whose data_refs are implemented (tools/datagen/impl_stage.py "
                         "SUPPORTED_REFS) + EXTRA", "supported_refs": {k: sorted(v) for k, v in SUPPORTED_REFS.items()}},
    }
    (EXPORT / "stages" / "impl.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"impl: {len(out['moves'])} moves ({len(out['moves']) - len(core['moves'])} beyond core), "
          f"{len(out['abilities'])} abilities, {len(out['items'])} items, {len(out['species'])} species")


if __name__ == "__main__":
    main()
