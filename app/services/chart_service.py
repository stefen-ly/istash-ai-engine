"""
ChartService
============

Generates chart images server-side (matplotlib) and returns them as
base64 PNG data URIs, embedded directly into the Jinja2 HTML so the PDF
renders fully offline through Playwright.

Palette below was sampled directly from the client's reference screenshot
(iStash dashboard export) so chart colors match the approved design.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.ticker import FuncFormatter

# Register the local Noto Sans Khmer font so Khmer axis/legend labels
# (month names, category names) render correctly in chart images.
_KHMER_FONT_PATH = Path("fonts/NotoSansKhmer.ttf")

if _KHMER_FONT_PATH.exists():
    fm.fontManager.addfont(str(_KHMER_FONT_PATH))
    KHMER_FONT = fm.FontProperties(
        fname=str(_KHMER_FONT_PATH)
    )
else:
    raise FileNotFoundError(
        f"Khmer font not found: {_KHMER_FONT_PATH}"
    )

# Colors sampled from the approved iStash reference design
NAVY = "#123273"
SLATE_BLUE = "#496595"
GOLD = "#F6CA5A"
GREEN = "#5EC269"
RED = "#DD524C"
ORANGE = "#E9A23B"

# Category donut palette, in the order the reference screenshot uses
CATEGORY_COLORS = [GOLD, NAVY, GREEN, RED, SLATE_BLUE, ORANGE, "#7C6FE8", "#2AA8B0"]

GRID_GRAY = "#E5E7EB"
AXIS_GRAY = "#9CA3AF"


def _currency_axis_formatter(currency: str):
    currency = (currency or "").upper()
    def fmt(value, _pos):
        if currency == "USD":
            return f"${value:,.0f}"
        if currency == "KHR":
            return f"{value:,.0f}\u17DB"
        return f"{value:,.0f}"
    return FuncFormatter(fmt)


class ChartService:
    # ------------------------------------------------------------------
    # Donut chart -- "Expense Distribution"
    # ------------------------------------------------------------------
    @staticmethod
    def generate_donut_chart(categories: List[Tuple[str, float]], currency: str = "") -> str:
        if not categories:
            return ""
        values = [c[1] for c in categories]
        if sum(values) <= 0:
            return ""

        colors = [CATEGORY_COLORS[i % len(CATEGORY_COLORS)] for i in range(len(categories))]

        fig, ax = plt.subplots(figsize=(2.6, 2.6), dpi=200)
        ax.pie(
            values,
            colors=colors,
            startangle=90,
            counterclock=False,
            wedgeprops=dict(width=0.38, edgecolor="white", linewidth=2),
        )
        ax.set_aspect("equal")
        fig.patch.set_alpha(0.0)
        plt.tight_layout(pad=0.1)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", transparent=True, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        encoded = base64.b64encode(buf.read()).decode("ascii")
        return f"data:image/png;base64,{encoded}"

    @staticmethod
    def chart_legend_colors(count: int) -> List[str]:
        return [CATEGORY_COLORS[i % len(CATEGORY_COLORS)] for i in range(count)]

    # ------------------------------------------------------------------
    # Bar chart -- "Income vs Expense"
    # ------------------------------------------------------------------
    @staticmethod
    def generate_income_expense_chart(
        income: float, expense: float, currency: str = "", labels: Tuple[str, str] = ("ចំណូល", "ចំណាយ")
    ) -> str:
        """
        Simple two-bar Income vs Expense comparison for the report period.

        NOTE: the source payload only provides one aggregate total_income /
        total_expense pair per report (not a per-month time series), so
        this deliberately does NOT fabricate a multi-month trend the way
        the reference screenshot's example chart shows -- that would mean
        inventing data. If Spring Boot starts sending per-period history,
        this can be extended to a grouped multi-bar chart with the same
        styling.
        """
        if income <= 0 and expense <= 0:
            return ""

        fig, ax = plt.subplots(figsize=(3.6, 2.6), dpi=200)
        ax.bar(
            labels,
            [income, expense],
            color=[SLATE_BLUE, GOLD],
            width=0.5,
            zorder=3,
        )

        ax.yaxis.set_major_formatter(_currency_axis_formatter(currency))
        ax.grid(axis="y", color=GRID_GRAY, linestyle="--", linewidth=0.7, zorder=0)
        ax.set_axisbelow(True)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color(GRID_GRAY)
        ax.tick_params(axis="both", labelsize=8, colors=AXIS_GRAY, length=0)

        fig.patch.set_alpha(0.0)
        ax.set_facecolor("none")
        plt.tight_layout(pad=0.3)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", transparent=True, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        encoded = base64.b64encode(buf.read()).decode("ascii")
        return f"data:image/png;base64,{encoded}"

    @staticmethod
    def _format_amount(value: float, currency: str) -> str:
        currency = (currency or "").upper()
        if currency == "USD":
            return f"${value:,.2f}"
        if currency == "KHR":
            return f"{value:,.0f} \u17DB"
        return f"{value:,.2f} {currency}".strip()