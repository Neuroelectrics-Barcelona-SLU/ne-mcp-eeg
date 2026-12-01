"""The report palette: the NE look stays the default; NIC-AI is selected by environment."""

import importlib

import pytest

from ne_eeg_server import theme


def test_default_theme_keeps_the_ne_report_colors():
    name, palette = theme.select("ne")
    assert name == "ne"
    assert palette == {
        "header_bar": "#2C3E50", "header_rule": "#00A5B5", "header_sub": "#7FB5BE",
        "heading": "#2C3E50", "accent": "#00A5B5", "table_head": "#3A7D8C",
        "alt_row": "#F7F8F9", "text": "#333333", "gray": "#888888", "plot_line": "#0074D9",
    }


def test_nic_ai_theme_uses_the_viewer_palette():
    name, palette = theme.select(" NIC-AI ")
    assert name == "nic-ai"
    assert palette["header_bar"] == palette["accent"] == "#CB475D"
    assert palette["heading"] == palette["text"] == "#2B2B2D"
    assert set(palette) == set(theme.THEMES["ne"])


def test_unknown_theme_falls_back_to_ne(caplog):
    name, palette = theme.select("magenta")
    assert name == "ne" and palette is theme.THEMES["ne"]
    assert "Unknown report theme" in caplog.text


@pytest.mark.parametrize("value, bar, line", [(None, "#2C3E50", "#0074D9"), ("nic-ai", "#CB475D", "#BE354C")])
def test_environment_selects_the_palette_used_by_reports_and_plots(monkeypatch, value, bar, line):
    from ne_eeg_server.analysis import plotting
    from ne_eeg_server.reports import pdf

    if value is None:
        monkeypatch.delenv("NE_EEG_REPORT_THEME", raising=False)
    else:
        monkeypatch.setenv("NE_EEG_REPORT_THEME", value)
    try:
        importlib.reload(theme)
        importlib.reload(plotting)
        importlib.reload(pdf)
        assert pdf._HEADER_BAR == bar
        assert pdf._PLOT_LINE == plotting._PLOT_LINE == line
    finally:
        monkeypatch.delenv("NE_EEG_REPORT_THEME", raising=False)
        importlib.reload(theme)
        importlib.reload(plotting)
        importlib.reload(pdf)
