"""Wafer map defect pattern classification and SPC on WM-811K."""

# Order fixes the integer label of each class everywhere (arrays, metrics, figures).
CLASSES: tuple[str, ...] = (
    "none",
    "Center",
    "Donut",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Near-full",
    "Random",
    "Scratch",
)
