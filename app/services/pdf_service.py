from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image,
    Table,
    TableStyle
)

from reportlab.lib.styles import getSampleStyleSheet

from app.services.chart_service import ChartService


class PdfService:


    def __init__(self):

        self.chart_service = ChartService()



    def generate(
        self,
        data,
        output_path
    ):


        chart = (
            self.chart_service
            .create_category_chart(
                data.transactions
            )
        )


        pdf = SimpleDocTemplate(
            output_path
        )


        styles = getSampleStyleSheet()


        elements=[]


        elements.append(
            Paragraph(
                data.report_title,
                styles["Title"]
            )
        )


        elements.append(
            Spacer(1,20)
        )


        elements.append(
            Paragraph(
                f"""
                User: {data.user_name}<br/>
                Period: {data.period}<br/>
                Income: {data.total_income}<br/>
                Expense: {data.total_expense}
                """,
                styles["Normal"]
            )
        )


        elements.append(
            Spacer(1,20)
        )


        elements.append(
            Image(
                chart,
                width=300,
                height=200
            )
        )


        elements.append(
            Spacer(1,20)
        )


        table=[
            [
                "Date",
                "Title",
                "Category",
                "Amount"
            ]
        ]


        for tx in data.transactions:

            table.append(
                [
                    tx.date,
                    tx.title,
                    tx.category,
                    f"{tx.amount} {tx.currency}"
                ]
            )


        t = Table(table)


        t.setStyle(
            TableStyle(
                [
                    (
                     "GRID",
                     (0,0),
                     (-1,-1),
                     0.5,
                     None
                    )
                ]
            )
        )


        elements.append(t)


        pdf.build(elements)