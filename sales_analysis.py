import os

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.getcwd(), ".matplotlib-cache"))
os.environ.setdefault("XDG_CACHE_HOME", os.path.join(os.getcwd(), ".cache"))

import pandas as pd
import matplotlib
matplotlib.use("Agg")                       
import matplotlib.pyplot as plt


class SalesAnalysis:

    def __init__(self, filename: str) -> None:
        """
        Parameters
        ----------
        filename : str
            Path to a CSV file containing sales data with columns:
            ProductID, ProductName, Category, QuantitySold, UnitPrice,
            TotalPrice, Date
        """
        self.filename = filename
        self.df = pd.read_csv(filename, parse_dates=["Date"])
        print(f"[SalesAnalysis] Loaded {len(self.df)} records from '{filename}'.")

    # -- Core metrics -------------------------------------------------------

    def total_sales(self) -> float:
        """Return the grand total of all sales (sum of TotalPrice)."""
        total = self.df["TotalPrice"].sum()
        print(f"Total Sales: ${total:,.2f}")
        return total

    def average_sales_per_day(self) -> float:
        """Return average daily revenue across the date range."""
        daily_totals = self.df.groupby("Date")["TotalPrice"].sum()
        avg = daily_totals.mean()
        print("\n--- Average Sales Per Day ---")
        print(f"${avg:,.2f}")
        return avg

    def sales_trends(self) -> pd.DataFrame:
        """Return daily total sales for trend analysis."""
        trends = (
            self.df.groupby("Date")["TotalPrice"]
            .sum()
            .reset_index()
            .rename(columns={"TotalPrice": "DailyTotal"})
        )
        print("\n--- Sales Trends (Daily Totals) ---")
        print(trends.to_string(index=False))
        return trends

    def validate_total_prices(self, tolerance: float = 0.01) -> pd.DataFrame:
        """
        Check whether TotalPrice matches QuantitySold * UnitPrice.
        Returns rows where the recorded total appears inconsistent.
        """
        checked = self.df.copy()
        checked["ExpectedTotal"] = (checked["QuantitySold"] * checked["UnitPrice"]).round(2)
        checked["Difference"] = (checked["TotalPrice"] - checked["ExpectedTotal"]).round(2)

        issues = checked[checked["Difference"].abs() > tolerance]
        print("\n--- Total Price Validation ---")
        if issues.empty:
            print("All rows have consistent TotalPrice values.")
        else:
            print("Rows where TotalPrice does not match QuantitySold * UnitPrice:")
            print(
                issues[
                    [
                        "ProductID",
                        "ProductName",
                        "QuantitySold",
                        "UnitPrice",
                        "TotalPrice",
                        "ExpectedTotal",
                        "Difference",
                    ]
                ].to_string(index=False)
            )
        return issues

    # -- Categorisation (conditionals) --------------------------------------

    def categorize_sales(self) -> pd.DataFrame:
        conditions = []
        for price in self.df["TotalPrice"]:
            if price >= 250:
                conditions.append("High")
            elif price >= 100:
                conditions.append("Medium")
            else:
                conditions.append("Low")

        self.df["SalesCategory"] = conditions
        print("\n--- Sales Categories ---")
        print(self.df[["ProductName", "TotalPrice", "SalesCategory"]].to_string(index=False))
        return self.df

    # -- String operations --------------------------------------------------

    def clean_product_names(self) -> pd.DataFrame:
        """
        Standardise product names:
        - Strip leading/trailing whitespace
        - Convert to title case
        - Insert a space before the last upper-case letter sequence
          (e.g. 'WidgetA' -> 'Widget A')
        """
        import re

        def _format_name(name: str) -> str:
            name = str(name).strip()
            name = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)
            return name.title()

        self.df["ProductName"] = self.df["ProductName"].apply(_format_name)
        print("\n--- Cleaned Product Names ---")
        print(self.df["ProductName"].tolist())
        return self.df

    # -- Summary (polymorphism target) --------------------------------------

    def summary(self) -> str:
        """Return a plain-text summary of the dataset."""
        lines = [
            "===== Sales Analysis Summary =====",
            f"File         : {self.filename}",
            f"Records      : {len(self.df)}",
            f"Date Range   : {self.df['Date'].min().date()} → {self.df['Date'].max().date()}",
            f"Total Sales  : ${self.df['TotalPrice'].sum():,.2f}",
            f"Categories   : {', '.join(self.df['Category'].unique())}",
        ]
        summary_text = "\n".join(lines)
        print(summary_text)
        return summary_text

    # -- Export to CSV ------------------------------------------------------

    def export_summary_csv(self, output_path: str = "sales_summary.csv") -> str:
        """Write a summarised DataFrame (grouped by Category) to CSV."""
        summary_df = (
            self.df.groupby("Category")
            .agg(
                TotalQuantity=("QuantitySold", "sum"),
                TotalRevenue=("TotalPrice", "sum"),
                AvgUnitPrice=("UnitPrice", "mean"),
                NumProducts=("ProductID", "nunique"),
            )
            .reset_index()
        )
        summary_df.to_csv(output_path, index=False)
        print(f"\n[Export] Summary written to '{output_path}'.")
        return output_path


# ---------------------------------------------------------------------------
# Derived Class (Inheritance + Polymorphism)
# ---------------------------------------------------------------------------
class AdvancedSalesAnalysis(SalesAnalysis):
    """Extends SalesAnalysis with advanced metrics and richer summaries."""

    def __init__(self, filename: str) -> None:
        super().__init__(filename)
        print("[AdvancedSalesAnalysis] Advanced layer initialised.")

    # -- Advanced metrics ---------------------------------------------------

    def best_selling_product(self) -> pd.Series:
        """Return the product with the highest total quantity sold."""
        product_qty = self.df.groupby("ProductName", as_index=False)["QuantitySold"].sum()
        best = product_qty.sort_values("QuantitySold", ascending=False).iloc[0]
        print(f"\nBest-Selling Product: {best['ProductName']} ({best['QuantitySold']} units)")
        return best

    def total_sales_by_day(self) -> pd.DataFrame:
        """Aggregate total sales per day, including item count."""
        by_day = (
            self.df.groupby("Date")
            .agg(
                ItemsSold=("QuantitySold", "sum"),
                DailyRevenue=("TotalPrice", "sum"),
            )
            .reset_index()
        )
        print("\n--- Total Sales by Day ---")
        print(by_day.to_string(index=False))
        return by_day

    def sales_growth_rate(self) -> pd.DataFrame:
        """Calculate day-over-day revenue growth rate (%)."""
        by_day = self.total_sales_by_day()
        by_day["GrowthRate(%)"] = by_day["DailyRevenue"].pct_change() * 100
        by_day["GrowthRate(%)"] = by_day["GrowthRate(%)"].round(2)
        print("\n--- Sales Growth Rate ---")
        print(by_day[["Date", "DailyRevenue", "GrowthRate(%)"]].to_string(index=False))
        return by_day

    # -- Polymorphism: overridden summary -----------------------------------

    def summary(self) -> str:
        """
        Override the parent summary with a richer version that includes
        advanced metrics (demonstrates polymorphism).
        """
        base = super().summary()

        product_qty = self.df.groupby("ProductName")["QuantitySold"].sum()
        best_product = product_qty.idxmax()
        best_qty = product_qty.max()

        by_day = self.df.groupby("Date")["TotalPrice"].sum()
        best_day = by_day.idxmax()
        best_day_rev = by_day.max()

        category_rev = self.df.groupby("Category")["TotalPrice"].sum()
        top_category = category_rev.idxmax()

        extra_lines = [
            "",
            "----- Advanced Insights -----",
            f"Best-Selling Product : {best_product} ({best_qty} units)",
            f"Highest Revenue Day  : {best_day.date()} (${best_day_rev:,.2f})",
            f"Top Category         : {top_category} (${category_rev[top_category]:,.2f})",
            f"Avg Daily Revenue    : ${by_day.mean():,.2f}",
        ]
        advanced_text = base + "\n" + "\n".join(extra_lines)
        print("\n".join(extra_lines))
        return advanced_text

    # -- List operations on categories --------------------------------------

    def category_list_operations(self) -> dict:
        """
        Demonstrate list operations on the categories found in the dataset.
        Returns a dict with various list-derived insights.
        """
        categories: list[str] = sorted(self.df["Category"].unique().tolist())
        product_names: list[str] = self.df["ProductName"].unique().tolist()

        # Filter products per category using list comprehension
        products_per_category = {
            cat: [p for p in product_names if self.df.loc[self.df["ProductName"] == p, "Category"].iloc[0] == cat]
            for cat in categories
        }

        # Uppercase category list
        upper_categories = [c.upper() for c in categories]

        # Reversed product list
        reversed_products = product_names[::-1]

        result = {
            "categories": categories,
            "upper_categories": upper_categories,
            "products_per_category": products_per_category,
            "product_count": len(product_names),
            "reversed_products": reversed_products,
        }

        print("\n--- Category & List Operations ---")
        for key, value in result.items():
            print(f"  {key}: {value}")

        return result

    # -- Comprehensive CSV export -------------------------------------------

    def export_detailed_csv(self, output_path: str = "sales_detailed_summary.csv") -> str:
        """Export the full enriched DataFrame (with categories) to CSV."""
        self.categorize_sales()
        self.clean_product_names()
        self.df.to_csv(output_path, index=False)
        print(f"\n[Export] Detailed data written to '{output_path}'.")
        return output_path

    def export_text_report(self, output_path: str = "sales_report.txt") -> str:
        """Write a readable sales analysis report to a text file."""
        validation_issues = self.validate_total_prices()
        daily_sales = (
            self.df.groupby("Date")
            .agg(ItemsSold=("QuantitySold", "sum"), DailyRevenue=("TotalPrice", "sum"))
            .reset_index()
        )
        daily_sales["GrowthRate(%)"] = (daily_sales["DailyRevenue"].pct_change() * 100).round(2)

        category_sales = (
            self.df.groupby("Category")
            .agg(TotalQuantity=("QuantitySold", "sum"), TotalRevenue=("TotalPrice", "sum"))
            .sort_values("TotalRevenue", ascending=False)
            .reset_index()
        )
        product_qty = self.df.groupby("ProductName")["QuantitySold"].sum()
        best_product = product_qty.idxmax()
        best_quantity = product_qty.max()

        lines = [
            "Retail Sales Analysis Report",
            "=" * 28,
            f"Source file: {self.filename}",
            f"Records analyzed: {len(self.df)}",
            f"Date range: {self.df['Date'].min().date()} to {self.df['Date'].max().date()}",
            f"Total sales: ${self.df['TotalPrice'].sum():,.2f}",
            f"Average daily revenue: ${daily_sales['DailyRevenue'].mean():,.2f}",
            f"Best-selling product: {best_product} ({best_quantity} units)",
            "",
            "Data Quality Notes",
            "-" * 18,
        ]

        if validation_issues.empty:
            lines.append("All TotalPrice values match QuantitySold * UnitPrice.")
        else:
            lines.append("Some TotalPrice values need review:")
            lines.append(
                validation_issues[
                    ["ProductID", "ProductName", "TotalPrice", "ExpectedTotal", "Difference"]
                ].to_string(index=False)
            )

        lines.extend(
            [
                "",
                "Daily Sales and Growth",
                "-" * 22,
                daily_sales.to_string(index=False),
                "",
                "Category Revenue Summary",
                "-" * 24,
                category_sales.to_string(index=False),
            ]
        )

        with open(output_path, "w", encoding="utf-8") as report:
            report.write("\n".join(lines))

        print(f"\n[Export] Text report written to '{output_path}'.")
        return output_path


# ---------------------------------------------------------------------------
# Visualisation Helpers
# ---------------------------------------------------------------------------
class SalesVisualiser:
    """Generate Matplotlib charts from an AdvancedSalesAnalysis instance."""

    def __init__(self, analysis: AdvancedSalesAnalysis, output_dir: str = "charts") -> None:
        self.analysis = analysis
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        # Consistent style
        plt.rcParams.update({
            "figure.facecolor": "#1e1e2e",
            "axes.facecolor": "#2b2b3d",
            "axes.edgecolor": "#444466",
            "axes.labelcolor": "#ccccdd",
            "xtick.color": "#aaaacc",
            "ytick.color": "#aaaacc",
            "text.color": "#ddddee",
            "grid.color": "#3a3a55",
            "grid.alpha": 0.5,
            "font.family": "sans-serif",
            "font.size": 11,
        })

    def _save(self, fig, name: str) -> str:
        path = os.path.join(self.output_dir, name)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  [Chart] Saved → {path}")
        return path

    # 1. Sales Trends Line Chart
    def plot_sales_trends(self) -> str:
        trends = self.analysis.sales_trends()
        fig, ax = plt.subplots(figsize=(10, 5))

        ax.plot(
            trends["Date"], trends["DailyTotal"],
            marker="o", linewidth=2.5, color="#7c7aff",
            markerfacecolor="#ff79c6", markeredgecolor="white", markersize=8,
        )
        ax.fill_between(trends["Date"], trends["DailyTotal"], alpha=0.15, color="#7c7aff")
        ax.set_title("Sales Trends Over Time", fontsize=16, fontweight="bold", pad=15)
        ax.set_xlabel("Date")
        ax.set_ylabel("Total Revenue ($)")
        ax.grid(True, linestyle="--")
        fig.autofmt_xdate()
        return self._save(fig, "sales_trends.png")

    # 2. Total Sales by Day (Bar Chart)
    def plot_total_sales_by_day(self) -> str:
        by_day = self.analysis.total_sales_by_day()
        fig, ax = plt.subplots(figsize=(10, 5))

        colors = plt.cm.plasma([i / len(by_day) for i in range(len(by_day))])
        bars = ax.bar(
            by_day["Date"].dt.strftime("%b %d"), by_day["DailyRevenue"],
            color=colors, edgecolor="#222244", linewidth=0.8,
        )
        # Value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, height + 8,
                f"${height:,.0f}", ha="center", va="bottom",
                fontsize=9, fontweight="bold", color="#ddddee",
            )

        ax.set_title("Total Sales by Day", fontsize=16, fontweight="bold", pad=15)
        ax.set_xlabel("Date")
        ax.set_ylabel("Revenue ($)")
        ax.grid(axis="y", linestyle="--")
        return self._save(fig, "sales_by_day.png")

    # 3. Sales by Product Category (Bar Chart)
    def plot_sales_by_category(self) -> str:
        cat_sales = self.analysis.df.groupby("Category")["TotalPrice"].sum().sort_values()
        fig, ax = plt.subplots(figsize=(8, 5))

        palette = ["#50fa7b", "#8be9fd", "#ff79c6"]
        ax.barh(
            cat_sales.index, cat_sales.values,
            color=palette[: len(cat_sales)], edgecolor="#222244", height=0.5,
        )
        for i, (val, cat) in enumerate(zip(cat_sales.values, cat_sales.index)):
            ax.text(val + 10, i, f"${val:,.0f}", va="center", fontweight="bold")

        ax.set_title("Total Revenue by Category", fontsize=16, fontweight="bold", pad=15)
        ax.set_xlabel("Revenue ($)")
        ax.grid(axis="x", linestyle="--")
        return self._save(fig, "sales_by_category.png")

    # 4. Sales Growth Rate (Line + Bar Combo)
    def plot_growth_rate(self) -> str:
        growth = self.analysis.sales_growth_rate()
        fig, ax1 = plt.subplots(figsize=(10, 5))

        ax1.bar(
            growth["Date"].dt.strftime("%b %d"), growth["DailyRevenue"],
            color="#6272a4", alpha=0.6, label="Daily Revenue",
        )
        ax1.set_ylabel("Revenue ($)")
        ax1.set_xlabel("Date")
        ax1.grid(axis="y", linestyle="--")

        ax2 = ax1.twinx()
        ax2.plot(
            growth["Date"].dt.strftime("%b %d"),
            growth["GrowthRate(%)"],
            color="#ff5555", marker="D", linewidth=2, label="Growth Rate (%)",
        )
        ax2.set_ylabel("Growth Rate (%)")
        ax2.axhline(0, color="#ff5555", linewidth=0.8, linestyle="--", alpha=0.5)

        # Combined legend
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", framealpha=0.7)

        ax1.set_title("Daily Revenue & Growth Rate", fontsize=16, fontweight="bold", pad=15)
        fig.autofmt_xdate()
        return self._save(fig, "growth_rate.png")

    # 5. Sales Category Distribution (Pie Chart)
    def plot_category_distribution(self) -> str:
        if "SalesCategory" not in self.analysis.df.columns:
            self.analysis.categorize_sales()

        dist = self.analysis.df["SalesCategory"].value_counts()
        fig, ax = plt.subplots(figsize=(7, 7))

        colors_map = {"High": "#ff79c6", "Medium": "#FF0000", "Low": "#50fa7b"}
        colors = [colors_map.get(cat, "#ccc") for cat in dist.index]

        wedges, texts, autotexts = ax.pie(
            dist.values, labels=dist.index, autopct="%1.1f%%",
            colors=colors, startangle=140,
            textprops={"fontsize": 13, "fontweight": "bold"},
            wedgeprops={"edgecolor": "#1e1e2e", "linewidth": 2},
        )
        ax.set_title("Sales Category Distribution", fontsize=16, fontweight="bold", pad=20)
        return self._save(fig, "category_distribution.png")

    def generate_all(self) -> list[str]:
        """Generate all charts and return their file paths."""
        print("\n========== Generating Charts ==========")
        paths = [
            self.plot_sales_trends(),
            self.plot_total_sales_by_day(),
            self.plot_sales_by_category(),
            self.plot_growth_rate(),
            self.plot_category_distribution(),
        ]
        print("========================================\n")
        return paths


# ---------------------------------------------------------------------------
# Polymorphism Demonstration
# ---------------------------------------------------------------------------
def demonstrate_polymorphism(analyses: list[SalesAnalysis]) -> None:
    """
    Call .summary() on a list of SalesAnalysis objects.
    The correct overridden version is dispatched at runtime.
    """
    print("\n" + "=" * 55)
    print("  POLYMORPHISM DEMO: calling .summary() on each object")
    print("=" * 55)
    for i, obj in enumerate(analyses, 1):
        print(f"\n--- Object {i} ({type(obj).__name__}) ---")
        obj.summary()


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------
def main() -> None:
    csv_file = "sales_data.csv"

    # --- 1. Base analysis ---
    print("\n" + "━" * 60)
    print("  STEP 1 : Base SalesAnalysis")
    print("━" * 60)
    base = SalesAnalysis(csv_file)
    base.validate_total_prices()
    base.total_sales()
    base.average_sales_per_day()
    base.sales_trends()
    base.categorize_sales()
    base.clean_product_names()
    base.export_summary_csv("sales_summary.csv")

    # --- 2. Advanced analysis ---
    print("\n" + "━" * 60)
    print("  STEP 2 : AdvancedSalesAnalysis")
    print("━" * 60)
    advanced = AdvancedSalesAnalysis(csv_file)
    advanced.best_selling_product()
    advanced.total_sales_by_day()
    advanced.sales_growth_rate()
    advanced.category_list_operations()
    advanced.export_detailed_csv("sales_detailed_summary.csv")
    report_path = advanced.export_text_report("sales_report.txt")

    # --- 3. Polymorphism demo ---
    print("\n" + "━" * 60)
    print("  STEP 3 : Polymorphism Demonstration")
    print("━" * 60)
    # Re-load fresh copies so product names are in original form
    base2 = SalesAnalysis(csv_file)
    advanced2 = AdvancedSalesAnalysis(csv_file)
    demonstrate_polymorphism([base2, advanced2])

    # --- 4. Charts ---
    print("\n" + "━" * 60)
    print("  STEP 4 : Generating Matplotlib Charts")
    print("━" * 60)
    viz = SalesVisualiser(advanced, output_dir="charts")
    chart_paths = viz.generate_all()

    # --- Done ---
    print("\n" + "━" * 60)
    print("  ALL DONE ✓")
    print("━" * 60)
    print(f"  CSV outputs  : sales_summary.csv, sales_detailed_summary.csv")
    print(f"  Report       : {report_path}")
    print(f"  Charts ({len(chart_paths)})   : {', '.join(chart_paths)}")
    print("━" * 60 + "\n")


if __name__ == "__main__":
    main()
