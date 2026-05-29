import os
import re
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ["MPLCONFIGDIR"] = os.path.join(os.getcwd(), ".matplotlib-cache")
os.environ["XDG_CACHE_HOME"] = os.path.join(os.getcwd(), ".cache")


class SalesAnalysis:

    def __init__(self, filename):
        self.filename = filename
        self.df = pd.read_csv(filename, parse_dates=["Date"])
        print("Loaded", len(self.df), "records from", filename)

    def total_sales(self):
        total = self.df["TotalPrice"].sum()
        print(f"Total Sales: ${total:.2f}")
        return total

    def average_sales_per_day(self):
        avg = self.df.groupby("Date")["TotalPrice"].sum().mean()
        print(f"\nAverage Sales Per Day: ${avg:.2f}")
        return avg

    def sales_trends(self):
        trends = self.df.groupby("Date")["TotalPrice"].sum().reset_index()
        print("\nSales Trends:")
        print(trends.to_string(index=False))
        return trends

    def validate_total_prices(self):
        df2 = self.df.copy()
        df2["Expected"] = (df2["QuantitySold"] * df2["UnitPrice"]).round(2)
        df2["Diff"] = (df2["TotalPrice"] - df2["Expected"]).round(2)
        issues = df2[df2["Diff"].abs() > 0.01]

        print("\nTotal Price Validation:")
        if len(issues) == 0:
            print("All rows look fine.")
        else:
            print("These rows have problems:")
            print(issues[["ProductID", "ProductName", "QuantitySold", "UnitPrice", "TotalPrice", "Expected", "Diff"]].to_string(index=False))

        return issues

    def categorize_sales(self):
        def bucket(price):
            if price >= 250:
                return "High"
            elif price >= 100:
                return "Medium"
            return "Low"
        
        self.df["SalesCategory"] = self.df["TotalPrice"].apply(bucket)

        print("\nSales Categories:")
        print(self.df[["ProductName", "TotalPrice", "SalesCategory"]].to_string(index=False))
        return self.df

    def clean_product_names(self):
        def format_name(n):
            n = str(n).strip()
            n = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", n)
            return n.title()
        
        self.df["ProductName"] = self.df["ProductName"].apply(format_name)
        print("\nCleaned Product Names:")
        print(self.df["ProductName"].tolist())
        return self.df

    def summary(self):
        total = self.df["TotalPrice"].sum()
        print("\nSales Summary")
        print(f"File: {self.filename}")
        print(f"Records: {len(self.df)}")
        print(f"Date Range: {self.df['Date'].min().date()} to {self.df['Date'].max().date()}")
        print(f"Total: ${total:.2f}")
        print(f"Categories: {', '.join(self.df['Category'].unique())}")
        
        return f"File: {self.filename}\nRecords: {len(self.df)}\nTotal: ${total:.2f}"

    def export_summary_csv(self, output_path="sales_summary.csv"):
        summary = self.df.groupby("Category").agg(
            qty=("QuantitySold", "sum"),
            revenue=("TotalPrice", "sum"),
            avg_price=("UnitPrice", "mean"),
            products=("ProductID", "nunique")
        ).reset_index()
        summary.to_csv(output_path, index=False)
        print(f"\nSummary saved to {output_path}")
        return output_path


class AdvancedSalesAnalysis(SalesAnalysis):

    def __init__(self, filename):
        super().__init__(filename)
        print("AdvancedSalesAnalysis ready.")

    def best_selling_product(self):
        best = self.df.groupby("ProductName")["QuantitySold"].sum().sort_values(ascending=False).iloc[0]
        product = best.index
        print(f"\nBest Selling Product: {product} with {best} units")
        return {"product": product, "qty": best}

    def total_sales_by_day(self):
        by_day = self.df.groupby("Date").agg(
            items=("QuantitySold", "sum"),
            revenue=("TotalPrice", "sum")
        ).reset_index()
        print("\nSales by Day:")
        print(by_day.to_string(index=False))
        return by_day

    def sales_growth_rate(self):
        by_day = self.total_sales_by_day()
        by_day["growth"] = by_day["revenue"].pct_change() * 100
        print("\nGrowth Rate:")
        print(by_day[["Date", "revenue", "growth"]].to_string(index=False))
        return by_day

    def summary(self):
        base = super().summary()
        
        qty = self.df.groupby("ProductName")["QuantitySold"].sum()
        best_prod = qty.idxmax()
        
        daily = self.df.groupby("Date")["TotalPrice"].sum()
        best_day_rev = daily.max()
        
        cat_rev = self.df.groupby("Category")["TotalPrice"].sum()
        top_cat = cat_rev.idxmax()
        
        print("\nAdvanced Info:")
        print(f"Best Product: {best_prod} ({qty[best_prod]} units)")
        print(f"Best Day Revenue: ${best_day_rev:.2f}")
        print(f"Top Category: {top_cat} (${cat_rev[top_cat]:.2f})")
        print(f"Avg Daily Revenue: ${daily.mean():.2f}")
        
        return base + f"\nTop Product: {best_prod}"

    def category_list_operations(self):
        cats = sorted(self.df["Category"].unique())
        prods = self.df["ProductName"].unique()
        
        by_cat = {}
        for cat in cats:
            by_cat[cat] = self.df[self.df["Category"] == cat]["ProductName"].unique().tolist()
        
        result = {
            "categories": list(cats),
            "products": list(prods),
            "products_by_cat": by_cat,
            "count": len(prods)
        }
        
        print("\nCategory Info:")
        for k, v in result.items():
            print(f"  {k}: {v}")
        
        return result

    def export_detailed_csv(self, output_path="sales_detailed_summary.csv"):
        self.categorize_sales()
        self.clean_product_names()
        self.df.to_csv(output_path, index=False)
        print(f"\nDetailed data saved to {output_path}")
        return output_path

    def export_text_report(self, output_path="sales_report.txt"):
        validation_issues = self.validate_total_prices()

        daily_sales = self.df.groupby("Date").agg(
            ItemsSold=("QuantitySold", "sum"),
            DailyRevenue=("TotalPrice", "sum")
        ).reset_index()
        daily_sales["GrowthRate(%)"] = (daily_sales["DailyRevenue"].pct_change() * 100).round(2)

        category_sales = self.df.groupby("Category").agg(
            TotalQuantity=("QuantitySold", "sum"),
            TotalRevenue=("TotalPrice", "sum")
        ).sort_values("TotalRevenue", ascending=False).reset_index()

        product_qty = self.df.groupby("ProductName")["QuantitySold"].sum()
        best_product = product_qty.idxmax()
        best_quantity = product_qty.max()

        lines = []
        lines.append("Retail Sales Analysis Report")
        lines.append("=" * 28)
        lines.append("Source file: " + self.filename)
        lines.append("Records analyzed: " + str(len(self.df)))
        lines.append("Date range: " + str(self.df["Date"].min().date()) + " to " + str(self.df["Date"].max().date()))
        lines.append("Total sales: $" + str(round(self.df["TotalPrice"].sum(), 2)))
        lines.append("Average daily revenue: $" + str(round(daily_sales["DailyRevenue"].mean(), 2)))
        lines.append("Best-selling product: " + str(best_product) + " (" + str(best_quantity) + " units)")
        lines.append("")
        lines.append("Data Quality Notes")
        lines.append("-" * 18)

        if len(validation_issues) == 0:
            lines.append("All TotalPrice values look correct.")
        else:
            lines.append("Some rows need review:")
            lines.append(validation_issues[["ProductID", "ProductName", "TotalPrice", "Expected", "Diff"]].to_string(index=False))

        lines.append("")
        lines.append("Daily Sales and Growth")
        lines.append("-" * 22)
        lines.append(daily_sales.to_string(index=False))
        lines.append("")
        lines.append("Category Revenue Summary")
        lines.append("-" * 24)
        lines.append(category_sales.to_string(index=False))

        with open(output_path, "w") as f:
            f.write("\n".join(lines))

        print(f"\nReport saved to {output_path}")
        return output_path


class SalesVisualiser:

    def __init__(self, analysis, output_dir="charts"):
        self.analysis = analysis
        self.output_dir = output_dir

        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        plt.rcParams["figure.facecolor"] = "#1e1e2e"
        plt.rcParams["axes.facecolor"] = "#2b2b3d"
        plt.rcParams["axes.edgecolor"] = "#444466"
        plt.rcParams["axes.labelcolor"] = "#ccccdd"
        plt.rcParams["xtick.color"] = "#aaaacc"
        plt.rcParams["ytick.color"] = "#aaaacc"
        plt.rcParams["text.color"] = "#ddddee"
        plt.rcParams["grid.color"] = "#3a3a55"
        plt.rcParams["grid.alpha"] = 0.5
        plt.rcParams["font.size"] = 11

    def save_chart(self, fig, name):
        path = os.path.join(self.output_dir, name)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {path}")
        return path

    def plot_sales_trends(self):
        trends = self.analysis.sales_trends()

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(trends["Date"], trends["TotalPrice"], marker="o", linewidth=2.5, color="#7c7aff",
                markerfacecolor="#ff79c6", markeredgecolor="white", markersize=8)
        ax.fill_between(trends["Date"], trends["TotalPrice"], alpha=0.15, color="#7c7aff")
        ax.set_title("Sales Trends", fontsize=16, fontweight="bold")
        ax.set_xlabel("Date")
        ax.set_ylabel("Revenue ($)")
        ax.grid(True, linestyle="--")
        fig.autofmt_xdate()

        return self.save_chart(fig, "sales_trends.png")

    def plot_total_sales_by_day(self):
        by_day = self.analysis.total_sales_by_day()

        fig, ax = plt.subplots(figsize=(10, 5))
        colors = plt.cm.plasma([i / len(by_day) for i in range(len(by_day))])
        bars = ax.bar(by_day["Date"].dt.strftime("%b %d"), by_day["revenue"],
                      color=colors, edgecolor="#222244", linewidth=0.8)

        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, height + 8,
                    f"${height:.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

        ax.set_title("Total Sales by Day", fontsize=16, fontweight="bold")
        ax.set_xlabel("Date")
        ax.set_ylabel("Revenue ($)")
        ax.grid(axis="y", linestyle="--")

        return self.save_chart(fig, "sales_by_day.png")

    def plot_sales_by_category(self):
        cat_sales = self.analysis.df.groupby("Category")["TotalPrice"].sum().sort_values()

        fig, ax = plt.subplots(figsize=(8, 5))
        colors = ["#50fa7b", "#8be9fd", "#ff79c6"]
        ax.barh(cat_sales.index, cat_sales.values, color=colors[:len(cat_sales)],
                edgecolor="#222244", height=0.5)

        for i in range(len(cat_sales)):
            val = cat_sales.values[i]
            ax.text(val + 10, i, f"${val:.0f}", va="center", fontweight="bold")

        ax.set_title("Total Revenue by Category", fontsize=16, fontweight="bold")
        ax.set_xlabel("Revenue ($)")
        ax.grid(axis="x", linestyle="--")

        return self.save_chart(fig, "sales_by_category.png")

    def plot_growth_rate(self):
        growth = self.analysis.sales_growth_rate()

        fig, ax1 = plt.subplots(figsize=(10, 5))
        ax1.bar(growth["Date"].dt.strftime("%b %d"), growth["revenue"],
                color="#6272a4", alpha=0.6, label="Revenue")
        ax1.set_ylabel("Revenue ($)")
        ax1.set_xlabel("Date")
        ax1.grid(axis="y", linestyle="--")

        ax2 = ax1.twinx()
        ax2.plot(growth["Date"].dt.strftime("%b %d"), growth["growth"],
                 color="#ff5555", marker="D", linewidth=2, label="Growth (%)")
        ax2.set_ylabel("Growth (%)")
        ax2.axhline(0, color="#ff5555", linewidth=0.8, linestyle="--", alpha=0.5)

        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

        ax1.set_title("Growth Rate", fontsize=16, fontweight="bold")
        fig.autofmt_xdate()

        return self.save_chart(fig, "growth_rate.png")

    def plot_category_distribution(self):
        if "SalesCategory" not in self.analysis.df.columns:
            self.analysis.categorize_sales()

        dist = self.analysis.df["SalesCategory"].value_counts()

        colors = []
        for cat in dist.index:
            if cat == "High":
                colors.append("#ff79c6")
            elif cat == "Medium":
                colors.append("#FF0000")
            else:
                colors.append("#50fa7b")

        fig, ax = plt.subplots(figsize=(7, 7))
        ax.pie(dist.values, labels=dist.index, autopct="%1.1f%%", colors=colors,
               startangle=140, textprops={"fontsize": 13, "fontweight": "bold"},
               wedgeprops={"edgecolor": "#1e1e2e", "linewidth": 2})
        ax.set_title("Sales Category Distribution", fontsize=16, fontweight="bold")

        return self.save_chart(fig, "category_distribution.png")

    def generate_all(self):
        print("\nGenerating charts...")
        paths = []
        paths.append(self.plot_sales_trends())
        paths.append(self.plot_total_sales_by_day())
        paths.append(self.plot_sales_by_category())
        paths.append(self.plot_growth_rate())
        paths.append(self.plot_category_distribution())
        print("Done!")
        return paths


def demonstrate_polymorphism(analyses):
    print("\nPolymorphism Demo - calling summary() on each object:")
    for i, obj in enumerate(analyses, 1):
        print(f"\nObject {i} - {type(obj).__name__}")
        obj.summary()


def main():
    csv_file = "sales_data.csv"

    print("\nSTEP 1: Base SalesAnalysis")
    base = SalesAnalysis(csv_file)
    base.validate_total_prices()
    base.total_sales()
    base.average_sales_per_day()
    base.sales_trends()
    base.categorize_sales()
    base.clean_product_names()
    base.export_summary_csv("sales_summary.csv")

    print("\nSTEP 2: AdvancedSalesAnalysis")
    advanced = AdvancedSalesAnalysis(csv_file)
    advanced.best_selling_product()
    advanced.total_sales_by_day()
    advanced.sales_growth_rate()
    advanced.category_list_operations()
    advanced.export_detailed_csv("sales_detailed_summary.csv")
    report_path = advanced.export_text_report("sales_report.txt")

    print("\nSTEP 3: Polymorphism Demo")
    base2 = SalesAnalysis(csv_file)
    advanced2 = AdvancedSalesAnalysis(csv_file)
    demonstrate_polymorphism([base2, advanced2])

    print("\nSTEP 4: Charts")
    viz = SalesVisualiser(advanced, output_dir="charts")
    chart_paths = viz.generate_all()

    print("\nDone!")
    print(f"CSV files: sales_summary.csv, sales_detailed_summary.csv")
    print(f"Report: {report_path}")
    print(f"Charts: {', '.join(chart_paths)}")


if __name__ == "__main__":
    main()