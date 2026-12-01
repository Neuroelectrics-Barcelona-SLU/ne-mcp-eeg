"""Report palettes.

"ne" is the look matched to the NE strategy memo and stays the default. "nic-ai" follows the
NIC-AI viewer: the Neuroelectrics pink (CB475D) for the header bar and accents, ink and
graphite for text and tables. Select one for a process with NE_EEG_REPORT_THEME.
"""

import logging
import os

THEMES = {
    "ne": {
        "header_bar": "#2C3E50", "header_rule": "#00A5B5", "header_sub": "#7FB5BE",
        "heading": "#2C3E50", "accent": "#00A5B5", "table_head": "#3A7D8C",
        "alt_row": "#F7F8F9", "text": "#333333", "gray": "#888888", "plot_line": "#0074D9",
    },
    "nic-ai": {
        "header_bar": "#CB475D", "header_rule": "#A12D43", "header_sub": "#F3C5CD",
        "heading": "#2B2B2D", "accent": "#CB475D", "table_head": "#20262E",
        "alt_row": "#F7F6F5", "text": "#2B2B2D", "gray": "#6B6F72", "plot_line": "#BE354C",
    },
}


def select(name=None):
    """Return (name, palette) for the requested theme, or for NE_EEG_REPORT_THEME."""
    requested = (os.environ.get("NE_EEG_REPORT_THEME", "ne") if name is None else name).strip().lower() or "ne"
    if requested not in THEMES:
        logging.getLogger(__name__).warning("Unknown report theme %r; using 'ne'.", requested)
        requested = "ne"
    return requested, THEMES[requested]


NAME, PALETTE = select()
