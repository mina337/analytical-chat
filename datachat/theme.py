"""One visual system for every dashboard: validated categorical order (fixed, never cycled), one sequential hue,
reserved tone colors for insights, recessive ink for axes and grid."""

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQUENTIAL = ["#dbe9fa", "#9cc3f0", "#5a9ae3", "#2a78d6", "#1b56a0", "#103766"]
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e7e6e2"
TONES = {
    "info": ("#eef4fc", "#2a78d6", "ℹ"),
    "positive": ("#e9f6ef", "#1b7f52", "▲"),
    "warning": ("#fdf3e1", "#a96a00", "!"),
    "risk": ("#fcebea", "#b3302f", "▼"),
}
FONT = "Inter, -apple-system, Segoe UI, Roboto, sans-serif"
