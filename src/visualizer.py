"""
可视化报表模块 - 生成费用分布直方图、箱线图、异常诊断组标注图表和HTML报告
"""

import pandas as pd
import matplotlib

matplotlib.use("Agg")  # 非交互式后端
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import Optional
from datetime import datetime


class VisualizationError(Exception):
    """可视化错误"""

    pass


class FeeVisualizer:
    """
    费用可视化器

    生成费用分布直方图、箱线图、异常诊断组标注图表和HTML报告。
    支持：
    - 费用分布直方图
    - 按诊断分组的箱线图
    - 异常诊断组高亮标注
    - HTML综合报告
    """

    # 中文字体配置
    FONT_SIMHEI = ["SimHei", "Microsoft YaHei", "WenQuanYi Micro Hei", "sans-serif"]

    def __init__(self, data: Optional[pd.DataFrame] = None):
        """
        初始化可视化器

        Args:
            data: 费用数据DataFrame
        """
        self.data = data
        self._setup_matplotlib()

    def _setup_matplotlib(self) -> None:
        """配置matplotlib中文支持"""
        plt.rcParams["font.sans-serif"] = self.FONT_SIMHEI
        plt.rcParams["axes.unicode_minus"] = False

    def set_data(self, data: pd.DataFrame) -> None:
        """
        设置数据

        Args:
            data: 费用数据DataFrame
        """
        self.data = data

    def plot_fee_distribution(
        self,
        output_path: str,
        fee_col: str = "total_fee",
        bins: int = 30,
        figsize: tuple = (10, 6),
    ) -> None:
        """
        生成费用分布直方图

        Args:
            output_path: 输出文件路径
            fee_col: 费用列名
            bins: 直方图bin数量
            figsize: 图表大小

        Raises:
            VisualizationError: 可视化失败
        """
        if self.data is None:
            raise VisualizationError("没有可可视化的数据")

        if fee_col not in self.data.columns:
            raise VisualizationError(f"数据中缺少费用列: {fee_col}")

        fig, ax = plt.subplots(figsize=figsize)

        # 绘制直方图
        fees = self.data[fee_col].dropna()
        ax.hist(fees, bins=bins, color="steelblue", edgecolor="white", alpha=0.8)

        # 添加均值和中位数线
        mean_val = fees.mean()
        median_val = fees.median()
        ax.axvline(
            mean_val,
            color="red",
            linestyle="--",
            linewidth=2,
            label=f"均值: {mean_val:.2f}",
        )
        ax.axvline(
            median_val,
            color="orange",
            linestyle="--",
            linewidth=2,
            label=f"中位数: {median_val:.2f}",
        )

        # 设置标题和标签
        ax.set_title("费用分布直方图", fontsize=14, fontweight="bold")
        ax.set_xlabel("费用金额 (元)", fontsize=12)
        ax.set_ylabel("频数", fontsize=12)
        ax.legend(loc="upper right")

        # 添加统计信息文本框
        stats_text = (
            f"样本数: {len(fees)}\n最小值: {fees.min():.2f}\n最大值: {fees.max():.2f}\n标准差: {fees.std():.2f}"
        )
        ax.text(
            0.02,
            0.98,
            stats_text,
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        )

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()

    def plot_boxplot_by_diagnosis(
        self,
        output_path: str,
        drg_col: str = "drg_code",
        fee_col: str = "total_fee",
        top_n: int = 15,
        figsize: tuple = (14, 8),
    ) -> None:
        """
        生成按诊断分组的费用箱线图

        Args:
            output_path: 输出文件路径
            drg_col: 诊断组列名
            fee_col: 费用列名
            top_n: 显示Top N诊断组
            figsize: 图表大小

        Raises:
            VisualizationError: 可视化失败
        """
        if self.data is None:
            raise VisualizationError("没有可可视化的数据")

        if drg_col not in self.data.columns or fee_col not in self.data.columns:
            raise VisualizationError("数据中缺少必需列")

        # 按诊断组计算中位费用并排序，取Top N
        median_by_drg = self.data.groupby(drg_col)[fee_col].median().sort_values(ascending=False)
        top_drgs = median_by_drg.head(top_n).index.tolist()

        # 筛选Top N数据
        plot_data = self.data[self.data[drg_col].isin(top_drgs)]

        if plot_data.empty:
            raise VisualizationError("没有足够的数据用于可视化")

        # 准备箱线图数据
        boxplot_data = []
        labels = []
        for drg in top_drgs:
            drg_fees = plot_data[plot_data[drg_col] == drg][fee_col].dropna()
            if len(drg_fees) > 0:
                boxplot_data.append(drg_fees.values)
                labels.append(drg)

        fig, ax = plt.subplots(figsize=figsize)

        # 绘制箱线图
        bp = ax.boxplot(boxplot_data, tick_labels=labels, patch_artist=True)

        # 设置颜色
        colors = ["steelblue"] * len(boxplot_data)
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        # 设置标题和标签
        ax.set_title(f"Top {len(labels)} 诊断组费用箱线图", fontsize=14, fontweight="bold")
        ax.set_xlabel("诊断组编码", fontsize=12)
        ax.set_ylabel("费用金额 (元)", fontsize=12)
        ax.tick_params(axis="x", rotation=45)

        # 添加网格线
        ax.yaxis.grid(True, linestyle="--", alpha=0.7)

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()

    def plot_anomaly_highlight(
        self,
        output_path: str,
        anomalies: Optional[pd.DataFrame] = None,
        fee_col: str = "total_fee",
        drg_col: str = "drg_code",
        dept_col: str = "dept_code",
        figsize: tuple = (12, 8),
    ) -> None:
        """
        生成异常诊断组高亮标注图表

        Args:
            output_path: 输出文件路径
            anomalies: 异常检测结果DataFrame
            fee_col: 费用列名
            drg_col: 诊断组列名
            dept_col: 科室列名
            figsize: 图表大小

        Raises:
            VisualizationError: 可视化失败
        """
        if self.data is None:
            raise VisualizationError("没有可可视化的数据")

        if anomalies is not None and not anomalies.empty:
            # 使用传入的异常数据
            anomaly_drgs = anomalies[drg_col].unique().tolist()
        else:
            # 自动检测异常（使用均值+2倍标准差）
            drg_stats = self.data.groupby(drg_col)[fee_col].agg(["mean", "std"]).reset_index()
            drg_stats["upper_bound"] = drg_stats["mean"] + 2 * drg_stats["std"]
            merged = self.data.merge(drg_stats, on=drg_col, how="left")
            anomaly_mask = merged[fee_col] > merged["upper_bound"]
            anomaly_drgs = merged[anomaly_mask][drg_col].unique().tolist()

        if not anomaly_drgs:
            raise VisualizationError("没有检测到异常诊断组")

        # 计算各诊断组费用统计
        drg_summary = self.data.groupby(drg_col)[fee_col].agg(["mean", "median", "count"]).reset_index()
        drg_summary = drg_summary.sort_values("mean", ascending=False).head(20)

        fig, ax = plt.subplots(figsize=figsize)

        # 绘制柱状图
        colors = ["crimson" if drg in anomaly_drgs else "steelblue" for drg in drg_summary[drg_col]]
        ax.bar(range(len(drg_summary)), drg_summary["mean"], color=colors, alpha=0.8)

        # 添加误差线（标准差）
        ax.errorbar(
            range(len(drg_summary)),
            drg_summary["mean"],
            yerr=drg_summary.get("std", 0),
            fmt="none",
            color="black",
            capsize=3,
        )

        # 设置标签
        ax.set_xticks(range(len(drg_summary)))
        ax.set_xticklabels(drg_summary[drg_col], rotation=45, ha="right")
        ax.set_title("诊断组平均费用（含异常标注）", fontsize=14, fontweight="bold")
        ax.set_xlabel("诊断组编码", fontsize=12)
        ax.set_ylabel("平均费用 (元)", fontsize=12)

        # 添加图例
        normal_patch = mpatches.Patch(color="steelblue", alpha=0.8, label="正常")
        anomaly_patch = mpatches.Patch(color="crimson", alpha=0.8, label="异常")
        ax.legend(handles=[normal_patch, anomaly_patch], loc="upper right")

        # 添加网格线
        ax.yaxis.grid(True, linestyle="--", alpha=0.5)

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()

    def plot_department_comparison(
        self,
        output_path: str,
        fee_col: str = "total_fee",
        drg_col: str = "drg_code",
        dept_col: str = "dept_code",
        top_n: int = 10,
        figsize: tuple = (12, 6),
    ) -> None:
        """
        生成科室费用对比图

        Args:
            output_path: 输出文件路径
            fee_col: 费用列名
            drg_col: 诊断组列名
            dept_col: 科室列名
            top_n: 显示Top N科室
            figsize: 图表大小

        Raises:
            VisualizationError: 可视化失败
        """
        if self.data is None:
            raise VisualizationError("没有可可视化的数据")

        # 计算各科室的平均费用
        dept_summary = self.data.groupby(dept_col)[fee_col].agg(["mean", "median", "count"]).reset_index()
        dept_summary = dept_summary.sort_values("mean", ascending=False).head(top_n)

        fig, ax = plt.subplots(figsize=figsize)

        # 绘制水平柱状图
        y_pos = range(len(dept_summary))
        bars = ax.barh(y_pos, dept_summary["mean"], color="steelblue", alpha=0.8)

        # 添加中位数标记
        ax.scatter(dept_summary["median"], y_pos, color="red", s=50, zorder=5, label="中位数")

        # 设置标签
        ax.set_yticks(y_pos)
        ax.set_yticklabels(dept_summary[dept_col])
        ax.invert_yaxis()  # 最高的在上面
        ax.set_title(f"Top {top_n} 科室平均费用对比", fontsize=14, fontweight="bold")
        ax.set_xlabel("平均费用 (元)", fontsize=12)
        ax.set_ylabel("科室", fontsize=12)
        ax.legend(loc="lower right")

        # 添加数值标签
        for i, (bar, mean_val) in enumerate(zip(bars, dept_summary["mean"])):
            ax.text(
                bar.get_width() + 50,
                bar.get_y() + bar.get_height() / 2,
                f"{mean_val:.0f}",
                va="center",
                fontsize=9,
            )

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()

    def plot_trend_by_month(
        self,
        output_path: str,
        fee_col: str = "total_fee",
        date_col: str = "order_date",
        drg_col: str = "drg_code",
        figsize: tuple = (12, 6),
    ) -> None:
        """
        生成月度费用趋势图

        Args:
            output_path: 输出文件路径
            fee_col: 费用列名
            date_col: 日期列名
            drg_col: 诊断组列名
            figsize: 图表大小

        Raises:
            VisualizationError: 可视化失败
        """
        if self.data is None:
            raise VisualizationError("没有可可视化的数据")

        if date_col not in self.data.columns:
            raise VisualizationError(f"数据中缺少日期列: {date_col}")

        df = self.data.copy()
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df["month"] = df[date_col].dt.to_period("M")

        # 按月统计总费用
        monthly_fee = df.groupby("month")[fee_col].sum().reset_index()
        monthly_fee["month_str"] = monthly_fee["month"].astype(str)

        fig, ax = plt.subplots(figsize=figsize)

        ax.plot(
            monthly_fee["month_str"],
            monthly_fee[fee_col],
            marker="o",
            linewidth=2,
            color="steelblue",
            markersize=8,
        )

        # 填充区域
        ax.fill_between(monthly_fee["month_str"], monthly_fee[fee_col], alpha=0.3, color="steelblue")

        ax.set_title("月度费用趋势", fontsize=14, fontweight="bold")
        ax.set_xlabel("月份", fontsize=12)
        ax.set_ylabel("总费用 (元)", fontsize=12)
        ax.tick_params(axis="x", rotation=45)

        # 添加网格线
        ax.yaxis.grid(True, linestyle="--", alpha=0.5)

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()

    def generate_report_html(
        self,
        output_path: str,
        anomalies: Optional[pd.DataFrame] = None,
        fee_col: str = "total_fee",
        drg_col: str = "drg_code",
        dept_col: str = "dept_code",
    ) -> None:
        """
        生成HTML综合报告

        Args:
            output_path: 输出文件路径
            anomalies: 异常检测结果DataFrame
            fee_col: 费用列名
            drg_col: 诊断组列名
            dept_col: 科室列名

        Raises:
            VisualizationError: 报告生成失败
        """
        if self.data is None:
            raise VisualizationError("没有可生成报告的数据")

        # 计算统计数据
        fees = self.data[fee_col]
        stats = {
            "total_records": len(self.data),
            "total_fee": fees.sum(),
            "mean_fee": fees.mean(),
            "median_fee": fees.median(),
            "std_fee": fees.std(),
            "min_fee": fees.min(),
            "max_fee": fees.max(),
            "unique_drg": self.data[drg_col].nunique(),
            "unique_dept": self.data[dept_col].nunique(),
        }

        # 计算诊断组排名（Top 10）
        drg_ranking = self.data.groupby(drg_col)[fee_col].agg(["sum", "mean", "count"]).reset_index()
        drg_ranking = drg_ranking.sort_values("sum", ascending=False).head(10)
        drg_ranking_html = self._dataframe_to_html(drg_ranking)

        # 计算科室排名（Top 10）
        dept_ranking = self.data.groupby(dept_col)[fee_col].agg(["sum", "mean", "count"]).reset_index()
        dept_ranking = dept_ranking.sort_values("sum", ascending=False).head(10)
        dept_ranking_html = self._dataframe_to_html(dept_ranking)

        # 异常诊断组
        if anomalies is not None and not anomalies.empty:
            anomalies_html = self._dataframe_to_html(anomalies.head(20))
        else:
            # 自动检测异常
            drg_stats = self.data.groupby(drg_col)[fee_col].agg(["mean", "std"]).reset_index()
            drg_stats["upper_bound"] = drg_stats["mean"] + 2 * drg_stats["std"]
            merged = self.data.merge(drg_stats, on=drg_col, how="left")
            anomaly_mask = merged[fee_col] > merged["upper_bound"]
            detected_anomalies = self.data[anomaly_mask].copy()
            detected_anomalies["anomaly_type"] = "zscore_outlier"
            anomalies_html = (
                self._dataframe_to_html(detected_anomalies.head(20))
                if not detected_anomalies.empty
                else "<p>未检测到异常</p>"
            )

        # 生成HTML
        html_content = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>诊断费用画像分析报告</title>
    <style>
        body {{
            font-family: 'Microsoft YaHei', Arial, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #2c3e50;
            text-align: center;
            border-bottom: 3px solid #3498db;
            padding-bottom: 15px;
        }}
        h2 {{
            color: #34495e;
            margin-top: 30px;
            border-left: 4px solid #3498db;
            padding-left: 10px;
        }}
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin: 20px 0;
        }}
        .stat-card {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            border-radius: 8px;
            text-align: center;
        }}
        .stat-card.green {{
            background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        }}
        .stat-card.orange {{
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        }}
        .stat-value {{
            font-size: 24px;
            font-weight: bold;
            margin: 10px 0;
        }}
        .stat-label {{
            font-size: 14px;
            opacity: 0.9;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 15px 0;
        }}
        th {{
            background-color: #3498db;
            color: white;
            padding: 12px;
            text-align: left;
        }}
        td {{
            padding: 10px 12px;
            border-bottom: 1px solid #ddd;
        }}
        tr:hover {{
            background-color: #f5f5f5;
        }}
        .footer {{
            text-align: center;
            margin-top: 40px;
            color: #7f8c8d;
            font-size: 12px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>诊断费用画像分析报告</h1>
        <p style="text-align:center; color:#7f8c8d;">生成时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>

        <h2>一、费用统计概览</h2>
        <div class="stats-grid">
            <div class="stat-card">
                <div class="stat-label">总记录数</div>
                <div class="stat-value">{stats["total_records"]:,}</div>
            </div>
            <div class="stat-card green">
                <div class="stat-label">总费用</div>
                <div class="stat-value">{stats["total_fee"]:,.2f}</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">平均费用</div>
                <div class="stat-value">{stats["mean_fee"]:,.2f}</div>
            </div>
            <div class="stat-card orange">
                <div class="stat-label">中位数费用</div>
                <div class="stat-value">{stats["median_fee"]:,.2f}</div>
            </div>
            <div class="stat-card green">
                <div class="stat-label">标准差</div>
                <div class="stat-value">{stats["std_fee"]:,.2f}</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">诊断组数量</div>
                <div class="stat-value">{stats["unique_drg"]}</div>
            </div>
            <div class="stat-card green">
                <div class="stat-label">科室数量</div>
                <div class="stat-value">{stats["unique_dept"]}</div>
            </div>
            <div class="stat-card orange">
                <div class="stat-label">费用范围</div>
                <div class="stat-value">{stats["min_fee"]:,.0f} - {stats["max_fee"]:,.0f}</div>
            </div>
        </div>

        <h2>二、诊断组费用排名（Top 10）</h2>
        {drg_ranking_html}

        <h2>三、科室费用排名（Top 10）</h2>
        {dept_ranking_html}

        <h2>四、异常诊断组清单</h2>
        <p style="color:#e74c3c;">以下记录被检测为费用异常偏高，建议重点核查：</p>
        {anomalies_html}

        <div class="footer">
            <p>诊断费用画像比对器 | Diagnosis Fee Profiler</p>
            <p>本报告由系统自动生成，仅供内部管理参考</p>
        </div>
    </div>
</body>
</html>"""

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html_content)

    def _dataframe_to_html(self, df: pd.DataFrame) -> str:
        """
        将DataFrame转换为HTML表格

        Args:
            df: 要转换的DataFrame

        Returns:
            HTML表格字符串
        """
        if df.empty:
            return "<p>无数据</p>"

        # 格式化数值列
        df_display = df.copy()
        for col in df_display.columns:
            if df_display[col].dtype in [float, "float64"]:
                df_display[col] = df_display[col].apply(lambda x: f"{x:,.2f}" if pd.notna(x) else "")

        return df_display.to_html(index=False, classes="data-table")


def create_visualizer(data: Optional[pd.DataFrame] = None) -> FeeVisualizer:
    """
    工厂函数：创建费用可视化器

    Args:
        data: 初始数据DataFrame

    Returns:
        配置好的可视化器实例
    """
    return FeeVisualizer(data)
