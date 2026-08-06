import matplotlib.pyplot as plt
import os


class ChartService:


    def create_category_chart(
        self,
        transactions
    ):

        os.makedirs(
            "charts",
            exist_ok=True
        )


        category_total = {}


        for tx in transactions:

            category_total[tx.category] = (
                category_total.get(tx.category, 0)
                +
                tx.amount
            )


        path = (
            "charts/category_expense.png"
        )


        plt.figure(
            figsize=(6,4)
        )


        plt.pie(
            category_total.values(),
            labels=category_total.keys(),
            autopct="%1.1f%%"
        )


        plt.title(
            "Expense by Category"
        )


        plt.savefig(
            path,
            bbox_inches="tight"
        )


        plt.close()


        return path