from __future__ import annotations

import os
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List

from jinja2 import Environment, FileSystemLoader, select_autoescape
from playwright.async_api import async_playwright

from app.schemas.pdf_schema import ReportRequest
from app.services.chart_service import ChartService


APP_DIR = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = APP_DIR / "templates"
STATIC_DIR = APP_DIR / "static"


_jinja_env = Environment(
    loader=FileSystemLoader(str(TEMPLATES_DIR)),
    autoescape=select_autoescape(["html", "xml"]),
)


KHMER_MONTHS = [
    "មករា",
    "កុម្ភៈ",
    "មីនា",
    "មេសា",
    "ឧសភា",
    "មិថុនា",
    "កក្កដា",
    "សីហា",
    "កញ្ញា",
    "តុលា",
    "វិច្ឆិកា",
    "ធ្នូ",
]


CATEGORY_STYLES = {
    "food": ("#FEF6E4", "#E9A23B", "#FEF6E4", "#B97A1A"),
    "transport": ("#EAF1FB", "#496595", "#EAF1FB", "#3A5580"),
    "rent": ("#EDF1FB", "#123273", "#EDF1FB", "#123273"),
    "housing": ("#EDF1FB", "#123273", "#EDF1FB", "#123273"),
    "bills": ("#EDF1FB", "#123273", "#EDF1FB", "#123273"),
    "entertainment": ("#EFFAF0", "#5EC269", "#EFFAF0", "#3E9E4B"),
    "shopping": ("#FDEEF0", "#DD524C", "#FDEEF0", "#C43C37"),
    "health": ("#FDEEF0", "#DD524C", "#FDEEF0", "#C43C37"),
    "other": ("#F3F4F6", "#6B7280", "#F3F4F6", "#4B5563"),
}


DEFAULT_CATEGORY_STYLE = CATEGORY_STYLES["other"]


LABELS = {
    "prepared_by": "រៀបចំដោយ",
    "date": "ថ្ងៃ",
    "total_income": "ចំណូលសរុប",
    "total_expense": "ចំណាយសរុប",
    "balance": "សមតុល្យ",
    "savings_rate": "សន្សំ",
    "income_vs_expense": "ចំណូល vs ចំណាយ",
    "expense_distribution": "ចំណាយតាមប្រភេទ",
    "transactions": "ប្រតិបត្តិការ",
    "col_title": "ចំណងជើង",
    "col_category": "ប្រភេទ",
    "col_amount": "ចំនួន",
    "col_date": "កាលបរិច្ឆេទ",
    "col_currency": "រូបិយប័ណ្ណ",
    "no_transactions": "មិនមានប្រតិបត្តិការទេ",
}


KHMER_REPORT_TITLE = "របាយការណ៍ប្រតិបត្តិការ"


def _category_style(category: str):
    key = (category or "").lower().strip()
    return CATEGORY_STYLES.get(
        key,
        DEFAULT_CATEGORY_STYLE
    )


def _initials(text: str):
    text = (text or "").strip()

    if not text:
        return "?"

    parts = text.split()

    if len(parts) >= 2:
        return (
            parts[0][0] +
            parts[1][0]
        ).upper()

    return text[0].upper()


def _khmer_date(d: date):
    return f"{d.day} {KHMER_MONTHS[d.month - 1]} {d.year}"


def _format_amount(
    value: float,
    currency: str
):

    currency = currency.upper()

    if currency == "USD":
        return f"${value:,.2f}"

    if currency == "KHR":
        return f"{value:,.0f} ៛"

    return f"{value:,.2f} {currency}"


class PdfService:


    @staticmethod
    async def generate_report(
        report: ReportRequest,
        filepath: str
    ) -> str:

        context = PdfService._build_context(
            report
        )

        html = PdfService._render_template(
            context
        )

        await PdfService._render_pdf(
            html,
            filepath
        )

        return filepath


    @staticmethod
    def _build_context(
        report: ReportRequest
    ) -> dict:

        transactions = report.transactions or []


        by_currency: Dict[str, List] = defaultdict(list)

        for tx in transactions:
            currency = (
                tx.currency or "USD"
            ).upper()

            by_currency[currency].append(tx)



        currency_sections = []


        for currency, txs in by_currency.items():

            expense = sum(
                tx.amount
                for tx in txs
            )


            categories = defaultdict(float)

            for tx in txs:
                categories[tx.category] += tx.amount


            category_list = [
                {
                    "category": key,
                    "amount": value
                }
                for key, value in categories.items()
            ]


            donut = ChartService.generate_donut_chart(
                [
                    (
                        x["category"],
                        x["amount"]
                    )
                    for x in category_list
                ],
                currency
            )


            bar = ChartService.generate_income_expense_chart(
                report.total_income,
                expense,
                currency
            )


            currency_sections.append(
                {
                    "currency": currency,
                    "donut_chart_data_uri": donut,
                    "bar_chart_data_uri": bar,
                    "categories": category_list
                }
            )


        balance = (
            report.total_income -
            report.total_expense
        )


        savings = 0

        if report.total_income:
            savings = (
                balance /
                report.total_income
            ) * 100



        return {

            "labels": LABELS,

            "user_name": report.user_name,

            "report_title":
                report.report_title,

            "khmer_report_title":
                KHMER_REPORT_TITLE,

            "period":
                report.period,


            "generated_date_khmer":
                _khmer_date(
                    datetime.now().date()
                ),


            "total_income_display":
                _format_amount(
                    report.total_income,
                    "USD"
                ),


            "total_expense_display":
                _format_amount(
                    report.total_expense,
                    "USD"
                ),


            "balance_display":
                _format_amount(
                    balance,
                    "USD"
                ),


            "savings_rate_display":
                f"{savings:.1f}%",


            "currency_sections":
                currency_sections,


            "transactions":
                [
                    PdfService._build_transaction_row(tx)
                    for tx in transactions
                ],


            "has_transactions":
                len(transactions) > 0,


            "has_logo":
                (
                    STATIC_DIR /
                    "images" /
                    "istash-logo.png"
                ).exists(),

        }


    @staticmethod
    def _build_transaction_row(tx):

        (
            icon_bg,
            icon_color,
            category_bg,
            category_color
        ) = _category_style(
            tx.category
        )


        return {

            "date":
                tx.date,

            "title":
                tx.title,

            "category":
                tx.category,

            "amount_display":
                _format_amount(
                    tx.amount,
                    tx.currency
                ),

            "currency":
                tx.currency,


            "initials":
                _initials(
                    tx.title
                ),


            "icon_bg":
                icon_bg,

            "icon_color":
                icon_color,

            "category_bg":
                category_bg,

            "category_color":
                category_color,

        }



    @staticmethod
    def _render_template(context):

        try:

            template = _jinja_env.get_template(
                "report.html"
            )

            return template.render(
                **context
            )

        except Exception as e:

            raise RuntimeError(
                f"Template rendering failed: {e}"
            )



    @staticmethod
    async def _render_pdf(
        html: str,
        filepath: str
    ):


        folder = os.path.dirname(filepath)

        if folder:
            os.makedirs(
                folder,
                exist_ok=True
            )


        try:

            async with async_playwright() as pw:


                browser = await pw.chromium.launch()


                page = await browser.new_page()


                temp_html = (
                    APP_DIR /
                    "_temp_report.html"
                )


                temp_html.write_text(
                    html,
                    encoding="utf-8"
                )


                await page.goto(
                    f"file://{temp_html}",
                    wait_until="networkidle"
                )


                await page.evaluate(
                    "document.fonts.ready"
                )


                await page.pdf(
                    path=str(filepath),
                    format="A4",
                    print_background=True
                )


                await browser.close()


            if not os.path.exists(filepath):

                raise RuntimeError(
                    "PDF file was not created"
                )


        except Exception as e:

            raise RuntimeError(
                f"PDF rendering failed: {e}"
            )