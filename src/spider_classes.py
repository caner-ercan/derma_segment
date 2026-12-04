"""SPIDER-skin class -> skin compartment mapping (pretraining labels).

Mapped classes match the segmentation classes (without background):
epidermis, dermis, adnexa. Classes in DROP are skipped. Any class in the data
that is in neither table is an error, so a renamed class cannot slip through.
"""

MAPPED_CLASSES = ("epidermis", "dermis", "adnexa")

KEEP = {
    # epidermis
    "epidermis": "epidermis",
    "keratin": "epidermis",
    "actinic keratosis": "epidermis",
    "seborrheic keratosis": "epidermis",
    "wart": "epidermis",
    # dermis
    "collagen": "dermis",
    "solar elastosis": "dermis",
    "vessels": "dermis",
    "nerves": "dermis",
    "inflammation": "dermis",
    "fat": "dermis",
    "nevus": "dermis",
    "muscle": "dermis",
    # adnexa
    "follicle": "adnexa",
    "sebaceous gland": "adnexa",
    "apocrine glands": "adnexa",
}

DROP = {
    "basal cell carcinoma",
    "squamous cell carcinoma",
    "invasive melanoma",
    "melanoma in situ",
    "carcinoma in situ",
    "merkel cell carcinoma",
    "mercel cell carcinoma",  # spelling used on the dataset card
    "kaposi's sarcoma",
    "necrosis",
}


def normalise(name: str) -> str:
    return " ".join(name.replace("’", "'").replace("`", "'").lower().split())


def map_class(name: str):
    """Return the mapped class, or None if the class is dropped."""
    key = normalise(name)
    if key in KEEP:
        return KEEP[key]
    if key in DROP:
        return None
    raise KeyError(f"SPIDER class not in KEEP or DROP: {name!r}")
