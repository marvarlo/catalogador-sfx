"""Motor de clasificación de SFX priorizando Función Sonora > Diseño > Procesamiento > Fuente."""

from __future__ import annotations

from typing import Any

from src.config import setup_logging
from src.database.db import SFXDatabase
from src.llm.gemma_client import GemmaClient

logger = setup_logging("sfx_catalog.classifiers")

# Mapeo base de prefijos/CatIDs UCS hacia Categoría estandarizada
UCS_CATEGORY_MAP: dict[str, tuple[str, str]] = {
    "DSGNRise": ("SFX - Cinematic & Transitions", "Risers & Build-Ups"),
    "DSGNImpt": ("SFX - Cinematic & Impacts", "Deep Impacts & Hits"),
    "DSGNBram": ("SFX - Cinematic & Impacts", "Braaams & Brass Hits"),
    "DSGNBass": ("SFX - Cinematic & Impacts", "Bass Drops & Sub Booms"),
    "DSGNWhsh": ("SFX - Cinematic & Transitions", "Whooshes & Whips"),
    "DSGNDron": ("SFX - Drones & Textures", "Atmospheric & Cinematic Drones"),
    "DSGNRythm": ("SFX - Drones & Textures", "Rhythmic & Pulsing Drones"),
    "DSGNGran": ("SFX - Drones & Textures", "Granular & Processed Drones"),
    "DSGNErie": ("SFX - Horror & Dark", "Eerie & Dark Textures"),
    "DSGNDist": ("SFX - Cinematic & Transitions", "Distorted Risers & Transitions"),
    "DSGNTonl": ("SFX - Cinematic & Transitions", "Tonal Risers & Swells"),
    "DSGNVocl": ("SFX - Cinematic & Designed", "Processed Vocal Elements"),
    "EXPLDsgn": ("SFX - Explosions & Destruction", "Designed & Heavy Explosions"),
    "VEHMisc": ("SFX - Vehicle / Automotive", "Pass-Bys, Engines & Maneuvers"),
    "VEHInt": ("SFX - Vehicle / Automotive", "Interior & Cabin Mechanics"),
    "VEHBike": ("SFX - Vehicle / Automotive", "Motorcycles & Bikes"),
    "AEROInt": ("SFX - Vehicle / Aerospace", "Aircraft Interior & Avionics"),
    "TRNInt": ("SFX - Vehicle / Rail", "Train Interior & Ambience"),
    "BOATInt": ("SFX - Vehicle / Marine", "Boat & Ship Interior"),
    "SCIShip": ("SFX - Sci-Fi & Futuristic", "Spaceships, Thrusters & Flybys"),
    "SCIWeap": ("SFX - Sci-Fi & Futuristic", "Laser & Energy Weapons"),
    "SCIDoor": ("SFX - Sci-Fi & Futuristic", "Pneumatic & Sci-Fi Doors"),
    "SCIMech": ("SFX - Sci-Fi & Futuristic", "Futuristic Mechanisms"),
    "UIGlitch-Futuristic": ("SFX - UI & Glitch", "Futuristic Glitches & Data Telemetry"),
    "ROBTMvmt": ("SFX - Robotics & Mechanics", "Robot Servos, Actuators & Movement"),
    "ROBTVox": ("SFX - Robotics & Mechanics", "Robotic Vocalizations & Comms"),
    "MECHGear": ("SFX - Robotics & Mechanics", "Gears, Pulleys & Heavy Clockwork"),
    "CLOCKMech": ("SFX - Robotics & Mechanics", "Clockwork & Precision Mechanisms"),
    "FOLYFeet": ("SFX - Foley & Movement", "Footsteps & Body Falls"),
    "FOLYClth": ("SFX - Foley & Movement", "Cloth, Fabric & Gear Rustle"),
    "FOLYProp": ("SFX - Foley & Movement", "Props & Object Handling"),
    "COMCam": ("SFX - Devices & Cameras", "Camera Shutters, Flashes & Mechanics"),
    "MAGSpel": ("SFX - Fantasy & Magic", "Spells, Elemental Casts & Enchantments"),
    "WEAPSwrd": ("SFX - Weapons & Combat", "Swords, Blades & Medieval Melee"),
    "WEAPBlnt": ("SFX - Weapons & Combat", "Blunt Impacts & Crushes"),
    "WEAPArro": ("SFX - Weapons & Combat", "Arrows & Bows"),
    "GOREStab": ("SFX - Gore & Horror", "Flesh Stabs, Cuts & Visceral Impacts"),
    "CREAMnstr": ("SFX - Creatures & Monsters", "Monster Roars, Growls & Vocals"),
    "CREAHmn": ("SFX - Horror & Vocal", "Human Screams, Whispers & Breaths"),
    "CREAInsc": ("SFX - Creatures & Nature", "Insect Swarms & Buzzing"),
    "CREABeast": ("SFX - Creatures & Monsters", "Beast Growls & Attacks"),
}


def classify_by_rules(
    filename: str,
    description: str,
    catid: str = "",
    library: str = "",
    audio_tags: str = "",
) -> tuple[str, str]:
    """
    Clasifica un sonido aplicando la Regla Principal de Clasificación:
    1. Función sonora -> 2. Diseño de sonido -> 3. Procesamiento -> 4. Fuente original.
    """
    text_all = f"{filename} {description} {library} {audio_tags}".lower()
    desc_lower = f"{filename} {description}".lower()

    # Detectar funciones sonoras primarias (Riser, Transition, Whoosh, Impact, Drone)
    is_riser = any(
        k in desc_lower
        for k in ("riser", "rising", "rise", "build up", "buildup", "launch", "builder", "up downer", "swell")
    )
    is_transition = any(
        k in desc_lower
        for k in ("transition", "pass by", "passing by", "by pass", "reversal", "reverse", "wipe", "sweep")
    )
    is_whoosh = any(
        k in desc_lower
        for k in ("whoosh", "woosh", "whip", "swish", "swoosh", "swipe", "flyby", "fly by", "frisbee")
    )
    is_impact = any(
        k in desc_lower
        for k in ("impact", "hit", "slam", "crash", "smash", "braaam", "bass drop", "sub boom", "drop", "fall")
    )
    is_drone = any(k in desc_lower for k in ("drone", "pad", "texture", "atmos", "undertone"))

    # Regla específica de vehículo/motor con función de transición/riser (Ejemplo PROJECT_CONTEXT.md)
    has_vehicle_source = (
        catid.startswith("VEH")
        or "car " in text_all
        or "motor" in desc_lower
        or "engine" in desc_lower
        or "automotive" in text_all
    )
    if has_vehicle_source and (is_riser or is_transition or "cinematic" in text_all):
        return ("SFX - Vehicle / Automotive", "Processed & Cinematic Transitions")

    # Mapeo directo si está en el diccionario UCS y ajustamos subcategoría según función/procesamiento
    if catid in UCS_CATEGORY_MAP:
        base_cat, base_sub = UCS_CATEGORY_MAP[catid]
        if catid == "DSGNRise":
            if "metal" in text_all:
                return (base_cat, "Metallic & Resonant Risers")
            if "wind" in text_all or "airy" in text_all:
                return (base_cat, "Wind & Airy Risers")
            if "distort" in text_all:
                return (base_cat, "Distorted & Aggressive Risers")
            if "tonal" in text_all or "choir" in text_all or "string" in text_all:
                return (base_cat, "Tonal & Musical Risers")
            return (base_cat, "Epic & Cinematic Risers")
        if catid == "DSGNDron":
            if "space" in text_all or "sci" in text_all:
                return (base_cat, "Space & Sci-Fi Drones")
            if "dark" in text_all or "eerie" in text_all or "horror" in text_all:
                return (base_cat, "Dark & Eerie Drones")
            if "airy" in text_all:
                return (base_cat, "Airy & Ethereal Drones")
            if "musical" in text_all or "tonal" in text_all:
                return (base_cat, "Musical & Tonal Drones")
        if catid == "DSGNWhsh":
            if "long" in text_all:
                return (base_cat, "Long Cinematic Whooshes")
            if "short" in text_all or "quick" in text_all or "whip" in text_all:
                return (base_cat, "Short Whooshes & Quick Whips")
            return (base_cat, "Epic & Heavy Whooshes")
        return (base_cat, base_sub)

    # Prefijos generales UCS (FIRE, WATR, ROCK, AMB, FOOD, GYM/SPRT, DOOR, MUSC)
    if catid.startswith("FIRE") or "fire" in text_all:
        if is_whoosh or is_transition or "burst" in desc_lower:
            return ("SFX - Elements / Fire", "Fire Whooshes, Bursts & Transitions")
        return ("SFX - Elements / Fire", "Flames, Torch & Burning Textures")

    if catid.startswith("WATR") or catid.startswith("RAIN") or catid.startswith("LIQ"):
        if is_impact or "splash" in desc_lower:
            return ("SFX - Elements / Water", "Splashes, Waves & Liquid Impacts")
        return ("SFX - Elements / Water", "Water Flow, Bubbles & Rain")

    if catid.startswith("ROCK") or "stone" in text_all:
        if is_impact or "brk" in catid.lower() or "break" in desc_lower:
            return ("SFX - Materials / Stone & Rock", "Rock Impacts, Shatters & Destruction")
        return ("SFX - Materials / Stone & Rock", "Stone Grinding, Friction & Movement")

    if catid.startswith("WIND"):
        if is_riser:
            return ("SFX - Cinematic & Transitions", "Wind & Airy Risers")
        return ("SFX - Elements / Wind", "Wind Gusts, Howls & Turbulence")

    if catid.startswith("AMB"):
        if "sci" in catid.lower() or "futuristic" in text_all:
            return ("SFX - Ambiences & Environments", "Futuristic & Sci-Fi Ambiences")
        if "fant" in catid.lower() or "fantasy" in text_all:
            return ("SFX - Ambiences & Environments", "Fantasy & Mystical Ambiences")
        if "urbn" in catid.lower() or "city" in text_all or "publ" in catid.lower() or "tran" in catid.lower():
            return ("SFX - Ambiences & Environments", "Urban, Cityscapes & Crowd Ambiences")
        return ("SFX - Ambiences & Environments", "Nature, Forest & Rural Ambiences")

    if catid.startswith("FOOD") or "kitchen" in text_all:
        return ("SFX - Foley & Household", "Kitchen, Cooking & Tableware")

    if "GYM" in catid or "gym" in text_all:
        return ("SFX - Sports & Gym", "Weights, Machines & Workout Foley")

    if catid.startswith("DOOR"):
        return ("SFX - Foley & Architecture", "Doors, Creaks, Slams & Latches")

    if catid.startswith("MUSC"):
        return ("SFX - Musical Elements", "Cinematic Strings, Synths & Stingers")

    if catid.startswith("TOOL") or catid.startswith("MACH") or catid.startswith("MECH") or catid.startswith("METL"):
        return ("SFX - Robotics & Mechanics", "Tools, Machinery & Metallic Actions")

    if catid.startswith("OBJ") or catid.startswith("EQUIP") or catid.startswith("LETHR") or catid.startswith("PAPR"):
        return ("SFX - Foley & Movement", "Objects, Bags, Gear & Material Handling")

    if catid.startswith("WEAP") or catid.startswith("FGHT"):
        return ("SFX - Weapons & Combat", "Combat Impacts, Melee & Armour")

    if catid.startswith("CREA") or catid.startswith("FEET") or catid.startswith("WING") or catid.startswith("HMN"):
        return ("SFX - Creatures & Organic", "Creature Movement, Wings & Vocalizations")

    # Reglas enriquecidas para colecciones por carpetas temáticas (ej. 10000+ Audio Assests)
    if any(k in text_all for k in ("laser", "plasma", "sci-fi", "scifi", "space ship", "spaceship", "beaming")):
        if is_impact:
            return ("SFX - Sci-Fi & Futuristic", "Sci-Fi Impacts, Laser Hits & Drops")
        if is_whoosh or is_transition:
            return ("SFX - Sci-Fi & Futuristic", "Spaceships, Thrusters & Flybys")
        return ("SFX - Sci-Fi & Futuristic", "Laser, Plasma & Sci-Fi Elements")

    if any(k in text_all for k in ("glitch", "digi ", "digital", "beep", "monitor", "satellite", "bad signal", "electro")):
        if is_impact:
            return ("SFX - UI & Glitch", "Electro & Digital Smash Impacts")
        if is_whoosh or is_transition:
            return ("SFX - UI & Glitch", "Digital Swipes & Glitch Transitions")
        return ("SFX - UI & Glitch", "Futuristic Glitches & Data Telemetry")

    if any(k in text_all for k in ("scratch", "vinyl", "broken tape")):
        return ("SFX - Musical Elements", "Vinyl Scratches, Tape & Turntable FX")

    if any(k in text_all for k in ("trumpet", "horn", "braaam")):
        return ("SFX - Cinematic & Impacts", "Braaams & Brass Hits")

    if any(k in text_all for k in ("string", "pizzicato", "staccato", "piano")):
        if is_drone:
            return ("SFX - Drones & Textures", "Musical & Tonal Drones")
        return ("SFX - Musical Elements", "Cinematic Strings, Synths & Stingers")

    if "explosive" in text_all or "explosion" in text_all or "torpedo" in text_all:
        return ("SFX - Explosions & Destruction", "Designed & Heavy Explosions")

    if "metal slice" in text_all or "blade" in text_all or "sword" in text_all:
        return ("SFX - Weapons & Combat", "Swords, Blades & Metallic Slices")

    if "monster" in text_all or "life form" in text_all or "cow " in text_all or "cricket" in text_all:
        if is_impact:
            return ("SFX - Cinematic & Impacts", "Monster & Massive Cinematic Hits")
        return ("SFX - Creatures & Organic", "Creature Movement, Wings & Vocalizations")

    if "voice" in text_all or "baby" in text_all:
        return ("SFX - Cinematic & Designed", "Processed Vocal Elements")

    if "siren" in text_all or "alarm" in text_all:
        return ("SFX - Ambiences & Environments", "Sirens, Alarms & Urban Signals")

    if "train" in text_all or "subway" in text_all:
        return ("SFX - Vehicle / Rail", "Train Interior & Ambience")

    if "ferry" in text_all or "seaside" in text_all or "dock" in text_all:
        return ("SFX - Elements / Water", "Water Flow, Bubbles & Rain")

    if any(k in text_all for k in ("marble", "coin", "money", "typewriter", "newspaper", "letter", "cloth", "sponge", "seating", "cupboard", "shaver", "dropping")):
        return ("SFX - Foley & Household", "Objects, Props & Household Foley")

    if "ambience" in text_all or "silentscape" in text_all or "suburban" in text_all or "village" in text_all or "jungle" in text_all:
        return ("SFX - Ambiences & Environments", "Nature, Urban & Designed Ambiences")

    # Fallback por función sonora
    if is_riser:
        return ("SFX - Cinematic & Transitions", "Processed & Cinematic Transitions")
    if is_impact:
        return ("SFX - Cinematic & Impacts", "Designed Impacts & Hits")
    if is_whoosh or is_transition:
        return ("SFX - Cinematic & Transitions", "Whooshes & Motion Transitions")
    if is_drone:
        return ("SFX - Drones & Textures", "Atmospheric Drones")

    # Último recurso: usar tags acústicos de CLAP si están disponibles
    if "deep-sub-impact-hit" in text_all or "heavy-explosion-blast" in text_all:
        return ("SFX - Cinematic & Impacts", "Designed Impacts & Hits")
    if "cinematic-riser-buildup" in text_all or "fast-whoosh-whip" in text_all:
        return ("SFX - Cinematic & Transitions", "Processed & Cinematic Transitions")
    if "dark-eerie-drone" in text_all or "airy-ethereal-drone" in text_all or "rhythmic-pulsing-drone" in text_all:
        return ("SFX - Drones & Textures", "Atmospheric Drones")

    return ("SFX - General & Designed", "Miscellaneous Sound Effects")


def classify_catalog_with_gemma(
    db: SFXDatabase,
    client: GemmaClient,
    limit: int | None = 50,
    batch_size: int = 10,
    refine_rules: bool = False,
) -> int:
    """
    Clasifica registros pendientes (o refinables) usando Gemma en Lemonade Server.
    Si el servidor falla en algún ítem, aplica el clasificador de reglas como respaldo seguro.
    """
    target_source = "rules" if refine_rules else None
    pending = db.fetch_unclassified(limit=limit, target_classified_by=target_source)
    if not pending:
        logger.info("No hay registros pendientes de clasificación.")
        return 0

    total_updated = 0
    for idx in range(0, len(pending), batch_size):
        chunk = pending[idx : idx + batch_size]
        updates: list[tuple[str, str, str, str, int]] = []

        try:
            llm_results = client.classify_batch(chunk)
        except Exception as exc:
            logger.error("Error invocando Gemma en lote (%s). Usando clasificador de reglas para el lote.", exc)
            llm_results = {}

        for row in chunk:
            sfx_id = int(row["id"])
            if sfx_id in llm_results:
                res = llm_results[sfx_id]
                existing_tags = row.get("audio_tags") or ""
                new_tags = res.get("Tags", "")
                seen_tags: list[str] = []
                for t in f"{existing_tags}, {new_tags}".split(","):
                    clean_t = t.strip(" []'\"")
                    if clean_t and clean_t not in seen_tags:
                        seen_tags.append(clean_t)
                combined_tags = ", ".join(seen_tags)
                updates.append((res["Category"], res["SubCategory"], combined_tags, f"gemma:{client.model}", sfx_id))
            else:
                cat, subcat = classify_by_rules(
                    filename=row.get("filename", ""),
                    description=row.get("description", ""),
                    catid=row.get("catid", ""),
                    library=row.get("library", ""),
                    audio_tags=row.get("audio_tags", ""),
                )
                updates.append((cat, subcat, row.get("audio_tags") or "", "rules", sfx_id))

        total_updated += db.update_classifications_batch(updates)
        logger.info("Progreso clasificación: %d / %d procesados", min(idx + batch_size, len(pending)), len(pending))

    return total_updated

