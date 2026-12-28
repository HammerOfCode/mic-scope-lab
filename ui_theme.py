"""Visual tokens and native widget styles for the Mic Scope workbench."""

from dataclasses import dataclass
import tkinter as tk
from tkinter import font, ttk


INSET = 16
GAP = 8
TRACK_LEFT = 60
CHART_BACKGROUND = "#101e29"
CHART_PLOT = "#0b1721"
CHART_GRID = "#344c5d"
CHART_TEXT = "#b1c6d4"
CHART_CURSOR = "#f4f7fb"
SIGNAL_COLORS = ("#63d9f7", "#ff9d9e")


@dataclass(frozen=True)
class Palette:
    background: str
    surface: str
    text: str
    muted: str
    rule: str
    outline: str
    accent: str
    on_accent: str
    accent_tint: str
    active: str
    error: str


THEMES = {
    "Light": Palette(
        background="#eaf0f3", surface="#f8fafb", text="#172939", muted="#496072",
        rule="#cbd8df", outline="#637d8e", accent="#12799a", on_accent="#ffffff",
        accent_tint="#d6eaf3", active="#dfe8ed", error="#a33b49",
    ),
    "Dark": Palette(
        background="#101e29", surface="#172939", text="#e1edf3", muted="#b1c6d4",
        rule="#344c5d", outline="#7796aa", accent="#63d9f7", on_accent="#0b1721",
        accent_tint="#254559", active="#243a4a", error="#ff9d9e",
    ),
}


class DesktopTheme:
    def __init__(self, root):
        self.root = root
        root.scope_theme = self
        self.style = ttk.Style(root)
        self.style.theme_use("clam")
        installed = set(font.families(root))
        self.family = next((name for name in ("Malgun Gothic", "맑은 고딕", "Segoe UI")
                            if name in installed), "TkDefaultFont")
        self.set("Light")

    def set(self, name):
        self.palette = p = THEMES[name]
        style = self.style
        body = (self.family, 10)
        small = (self.family, 9)
        bold = (self.family, 10, "bold")
        style.configure(".", background=p.background, foreground=p.text, font=body, focuscolor=p.accent)
        style.configure("TFrame", background=p.background)
        style.configure("Surface.TFrame", background=p.surface)
        style.configure("Top.TFrame", background=p.surface)
        style.configure("TSeparator", background=p.rule)
        style.configure("TLabel", background=p.background, foreground=p.text)
        style.configure("Muted.TLabel", foreground=p.muted, font=small)
        style.configure("Strong.TLabel", font=bold)
        style.configure("Title.TLabel", background=p.surface, font=(self.family, 21, "bold"))
        style.configure("Top.TLabel", background=p.surface, foreground=p.muted, font=small)
        style.configure("Section.TLabel", font=(self.family, 11, "bold"))
        style.configure("Metric.TLabel", font=(self.family, 13, "bold"))
        style.configure("Error.TLabel", foreground=p.error, font=bold)
        style.configure("Status.TLabel", font=bold)
        style.configure("TButton", background=p.surface, foreground=p.text, bordercolor=p.outline,
                        lightcolor=p.surface, darkcolor=p.surface, relief="solid", borderwidth=1,
                        focusthickness=2, focuscolor=p.accent, padding=(12, 7))
        style.map("TButton", background=[("disabled", p.background), ("pressed", p.accent_tint),
                                        ("active", p.active)],
                  bordercolor=[("disabled", p.rule), ("focus", p.accent)],
                  foreground=[("disabled", p.muted)])
        style.configure("Primary.TButton", background=p.accent, foreground=p.on_accent,
                        bordercolor=p.accent, lightcolor=p.accent, darkcolor=p.accent,
                        font=bold, focuscolor=p.on_accent)
        style.map("Primary.TButton", background=[("disabled", p.active), ("pressed", p.accent_tint),
                                                ("active", p.accent_tint)],
                  foreground=[("disabled", p.muted), ("pressed", p.text), ("active", p.text)],
                  bordercolor=[("disabled", p.rule), ("focus", p.text)],
                  focuscolor=[("pressed", p.accent), ("active", p.accent)])
        style.configure("TCombobox", background=p.surface, fieldbackground=p.surface, foreground=p.text,
                        bordercolor=p.outline, lightcolor=p.surface, darkcolor=p.surface,
                        arrowcolor=p.text, arrowsize=13, padding=(7, 5),
                        selectbackground=p.accent_tint, selectforeground=p.text)
        style.map("TCombobox", fieldbackground=[("disabled", p.background), ("readonly", p.surface)],
                  bordercolor=[("disabled", p.rule), ("focus", p.accent)],
                  foreground=[("disabled", p.muted)], arrowcolor=[("disabled", p.muted)])
        style.configure("TCheckbutton", background=p.background, foreground=p.text, padding=(3, 5),
                        focuscolor=p.accent, focusthickness=2, indicatorbackground=p.surface,
                        indicatorforeground=p.on_accent)
        style.map("TCheckbutton", indicatorbackground=[("selected", p.accent), ("disabled", p.rule)],
                  background=[("active", p.active)], foreground=[("disabled", p.muted)])
        style.configure("TNotebook", background=p.background, bordercolor=p.rule,
                        lightcolor=p.rule, darkcolor=p.rule, borderwidth=1, tabmargins=(0, 0, 0, 0))
        style.configure("TNotebook.Tab", background=p.background, foreground=p.muted,
                        bordercolor=p.outline, lightcolor=p.background, darkcolor=p.background,
                        focuscolor=p.accent, padding=(14, 7), expand=(0, 0, 0, 0))
        style.map("TNotebook.Tab", background=[("selected", p.accent_tint), ("active", p.active)],
                  foreground=[("selected", p.text)], bordercolor=[("focus", p.accent)],
                  padding=[("selected", (14, 7))], expand=[("selected", (0, 0, 0, 0))],
                  lightcolor=[("selected", p.outline)], darkcolor=[("selected", p.outline)])
        style.configure("Treeview", background=p.surface, fieldbackground=p.surface, foreground=p.text,
                        bordercolor=p.outline, lightcolor=p.surface, darkcolor=p.surface,
                        rowheight=27, font=body)
        style.map("Treeview", background=[("selected", p.accent_tint)],
                  foreground=[("selected", p.text)], bordercolor=[("focus", p.accent)])
        style.configure("Treeview.Heading", background=p.active, foreground=p.text, font=bold,
                        bordercolor=p.rule, lightcolor=p.active, darkcolor=p.active, padding=(6, 5))
        style.configure("Vertical.TScrollbar", background=p.active, troughcolor=p.background,
                        bordercolor=p.outline, arrowcolor=p.text, lightcolor=p.active, darkcolor=p.active)
        for option, color in (("background", p.surface), ("foreground", p.text),
                              ("selectBackground", p.accent), ("selectForeground", p.on_accent)):
            self.root.option_add(f"*TCombobox*Listbox.{option}", color)
        self.update_native(self.root)

    def update_native(self, widget):
        if isinstance(widget, (tk.Tk, tk.Toplevel)):
            widget.configure(background=self.palette.background)
        elif isinstance(widget, tk.Canvas):
            widget.configure(background=CHART_BACKGROUND, highlightbackground=CHART_GRID,
                             highlightcolor=SIGNAL_COLORS[0])
        for child in widget.winfo_children():
            self.update_native(child)
