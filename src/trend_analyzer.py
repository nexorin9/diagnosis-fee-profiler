"""
趋势分析器 - 按月度/季度分析费用变化趋势，发现持续异常科室
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, Any
from dataclasses import dataclass


@dataclass
class TrendResult:
    """趋势分析结果"""

    period: str  # 月份或季度
    drg_code: str
    dept_code: Optional[str]
    avg_fee: float
    case_count: int
    trend_direction: str  # 'up', 'down', 'stable'
    trend_ratio: float  # 相比上期的变化比例
    is_sustained_anomaly: bool
    severity: str  # 'normal', 'warning', 'critical'


class TrendAnalyzerError(Exception):
    """趋势分析错误"""

    pass


class TrendAnalyzer:
    """
    趋势分析器

    支持按月度/季度分析费用变化趋势，发现持续异常科室：
    - 计算月度/季度趋势
    - 检测持续异常的科室
    - 识别费用异常波动的诊断组
    """

    def __init__(self, data: Optional[pd.DataFrame] = None):
        """
        初始化趋势分析器

        Args:
            data: 费用数据DataFrame，需要包含 order_date 和 total_fee 列
        """
        self.data = data

    def set_data(self, data: pd.DataFrame) -> None:
        """
        设置数据

        Args:
            data: 费用数据DataFrame
        """
        self.data = data

    def _parse_date(self, df: pd.DataFrame, date_col: str = "order_date") -> pd.DataFrame:
        """
        解析日期列，添加年-月和年-季度列

        Args:
            df: 输入数据
            date_col: 日期列名

        Returns:
            添加了 year_month 和 year_quarter 列的数据
        """
        df = df.copy()

        # 解析日期
        if df[date_col].dtype == "object":
            df["parsed_date"] = pd.to_datetime(df[date_col])
        else:
            df["parsed_date"] = df[date_col]

        # 年-月
        df["year_month"] = df["parsed_date"].dt.to_period("M").astype(str)

        # 年-季度
        df["year_quarter"] = df["parsed_date"].dt.to_period("Q").astype(str)

        return df

    def calculate_monthly_trend(
        self,
        data: Optional[pd.DataFrame] = None,
        drg_col: str = "drg_code",
        dept_col: str = "dept_code",
        fee_col: str = "total_fee",
        date_col: str = "order_date",
        min_cases: int = 3,
    ) -> pd.DataFrame:
        """
        计算月度费用趋势

        Args:
            data: 要分析的数据
            drg_col: 诊断组列名
            dept_col: 科室列名
            fee_col: 费用列名
            date_col: 日期列名
            min_cases: 每月最小病例数

        Returns:
            月度趋势DataFrame
        """
        df = data if data is not None else self.data
        if df is None:
            raise TrendAnalyzerError("没有可分析的数据")

        # 空DataFrame直接返回空结果
        if df.empty:
            return pd.DataFrame(
                columns=[
                    "year_month",
                    drg_col,
                    dept_col,
                    "avg_fee",
                    "case_count",
                    "trend_direction",
                    "trend_ratio",
                    "is_sustained_anomaly",
                    "severity",
                ]
            )

        required_cols = [drg_col, fee_col, date_col]
        for col in required_cols:
            if col not in df.columns:
                raise TrendAnalyzerError(f"数据中缺少必需列: {col}")

        # 解析日期并添加时间维度
        df = self._parse_date(df, date_col)

        # 按月、诊断组、科室分组统计
        monthly_stats = (
            df.groupby(["year_month", drg_col, dept_col])
            .agg(
                avg_fee=(fee_col, "mean"),
                case_count=(fee_col, "count"),
                total_fee=(fee_col, "sum"),
            )
            .reset_index()
        )

        # 过滤病例数过少的月份
        monthly_stats = monthly_stats[monthly_stats["case_count"] >= min_cases]

        # 计算环比趋势
        monthly_stats = monthly_stats.sort_values([drg_col, dept_col, "year_month"])
        monthly_stats["prev_avg_fee"] = monthly_stats.groupby([drg_col, dept_col])["avg_fee"].shift(1)

        # 计算趋势方向和变化比例
        monthly_stats["trend_ratio"] = (monthly_stats["avg_fee"] - monthly_stats["prev_avg_fee"]) / monthly_stats[
            "prev_avg_fee"
        ]
        monthly_stats["trend_direction"] = monthly_stats["trend_ratio"].apply(
            lambda x: "up" if x > 0.1 else ("down" if x < -0.1 else "stable")
        )

        # 标记持续异常（连续3个月以上趋势上升且超过阈值）
        monthly_stats["consecutive_up"] = (
            (monthly_stats["trend_direction"] == "up")
            & (monthly_stats.groupby([drg_col, dept_col])["trend_direction"].shift(1) == "up")
            & (monthly_stats.groupby([drg_col, dept_col])["trend_direction"].shift(2) == "up")
        )
        monthly_stats["is_sustained_anomaly"] = (monthly_stats["consecutive_up"]) & (
            monthly_stats["trend_ratio"] > 0.15
        )

        # 计算严重程度
        monthly_stats["severity"] = monthly_stats.apply(
            lambda row: "critical"
            if (row["is_sustained_anomaly"] and row["trend_ratio"] > 0.25)
            else ("warning" if row["is_sustained_anomaly"] else "normal"),
            axis=1,
        )

        return monthly_stats

    def calculate_quarterly_trend(
        self,
        data: Optional[pd.DataFrame] = None,
        drg_col: str = "drg_code",
        dept_col: str = "dept_code",
        fee_col: str = "total_fee",
        date_col: str = "order_date",
        min_cases: int = 5,
    ) -> pd.DataFrame:
        """
        计算季度费用趋势

        Args:
            data: 要分析的数据
            drg_col: 诊断组列名
            dept_col: 科室列名
            fee_col: 费用列名
            date_col: 日期列名
            min_cases: 每季度最小病例数

        Returns:
            季度趋势DataFrame
        """
        df = data if data is not None else self.data
        if df is None:
            raise TrendAnalyzerError("没有可分析的数据")

        # 空DataFrame直接返回空结果
        if df.empty:
            return pd.DataFrame(
                columns=[
                    "year_quarter",
                    drg_col,
                    dept_col,
                    "avg_fee",
                    "case_count",
                    "trend_direction",
                    "trend_ratio",
                    "is_sustained_anomaly",
                    "severity",
                ]
            )

        required_cols = [drg_col, fee_col, date_col]
        for col in required_cols:
            if col not in df.columns:
                raise TrendAnalyzerError(f"数据中缺少必需列: {col}")

        # 解析日期并添加时间维度
        df = self._parse_date(df, date_col)

        # 按季度、诊断组、科室分组统计
        quarterly_stats = (
            df.groupby(["year_quarter", drg_col, dept_col])
            .agg(
                avg_fee=(fee_col, "mean"),
                case_count=(fee_col, "count"),
                total_fee=(fee_col, "sum"),
            )
            .reset_index()
        )

        # 过滤病例数过少的季度
        quarterly_stats = quarterly_stats[quarterly_stats["case_count"] >= min_cases]

        # 计算环比趋势
        quarterly_stats = quarterly_stats.sort_values([drg_col, dept_col, "year_quarter"])
        quarterly_stats["prev_avg_fee"] = quarterly_stats.groupby([drg_col, dept_col])["avg_fee"].shift(1)

        # 计算趋势方向和变化比例
        quarterly_stats["trend_ratio"] = (
            quarterly_stats["avg_fee"] - quarterly_stats["prev_avg_fee"]
        ) / quarterly_stats["prev_avg_fee"].replace(0, np.nan)
        quarterly_stats["trend_direction"] = quarterly_stats["trend_ratio"].apply(
            lambda x: "up" if x > 0.08 else ("down" if x < -0.08 else "stable")
        )

        # 标记持续异常（连续2个季度以上趋势上升且超过阈值）
        quarterly_stats["consecutive_up"] = (quarterly_stats["trend_direction"] == "up") & (
            quarterly_stats.groupby([drg_col, dept_col])["trend_direction"].shift(1) == "up"
        )
        quarterly_stats["is_sustained_anomaly"] = (quarterly_stats["consecutive_up"]) & (
            quarterly_stats["trend_ratio"] > 0.12
        )

        # 计算严重程度
        quarterly_stats["severity"] = quarterly_stats.apply(
            lambda row: "critical"
            if (row["is_sustained_anomaly"] and row["trend_ratio"] > 0.20)
            else ("warning" if row["is_sustained_anomaly"] else "normal"),
            axis=1,
        )

        return quarterly_stats

    def detect_sustained_anomaly(
        self,
        data: Optional[pd.DataFrame] = None,
        trend_df: Optional[pd.DataFrame] = None,
        min_consecutive: int = 2,
        min_trend_ratio: float = 0.1,
        drg_col: str = "drg_code",
        dept_col: str = "dept_code",
    ) -> pd.DataFrame:
        """
        检测持续异常的科室

        持续异常定义：连续N个月/季度费用趋势上升，且累计上升幅度超过阈值

        Args:
            data: 要分析的数据（如果未提供trend_df需要先计算）
            trend_df: 已计算的月度/季度趋势数据
            min_consecutive: 最少连续异常月/季度数
            min_trend_ratio: 最小趋势变化比例
            drg_col: 诊断组列名
            dept_col: 科室列名

        Returns:
            持续异常诊断组/科室列表
        """
        if trend_df is None:
            if data is None:
                raise TrendAnalyzerError("需要提供 data 或 trend_df")
            trend_df = self.calculate_monthly_trend(data, drg_col=drg_col, dept_col=dept_col)

        if trend_df.empty:
            return pd.DataFrame(
                columns=[
                    drg_col,
                    dept_col,
                    "consecutive_periods",
                    "total_trend_ratio",
                    "start_fee",
                    "end_fee",
                    "severity",
                ]
            )

        # 筛选持续上升的记录
        sustained = trend_df[
            (trend_df["trend_direction"] == "up") & (trend_df["trend_ratio"] >= min_trend_ratio)
        ].copy()

        if sustained.empty:
            return pd.DataFrame(
                columns=[
                    drg_col,
                    dept_col,
                    "consecutive_periods",
                    "total_trend_ratio",
                    "start_fee",
                    "end_fee",
                    "severity",
                ]
            )

        # 计算每个科室-诊断组的持续异常次数
        sustained_count = (
            sustained.groupby([drg_col, dept_col])
            .agg(
                consecutive_periods=("trend_direction", "count"),
                total_trend_ratio=("trend_ratio", "sum"),
                avg_case_count=("case_count", "mean"),
                start_fee=("avg_fee", "first"),
                end_fee=("avg_fee", "last"),
                max_trend_ratio=("trend_ratio", "max"),
                periods=("year_month", lambda x: ", ".join(x.astype(str).tail(3))),
            )
            .reset_index()
        )

        # 筛选超过阈值的
        sustained_count = sustained_count[sustained_count["consecutive_periods"] >= min_consecutive]

        if sustained_count.empty:
            return pd.DataFrame(
                columns=[
                    drg_col,
                    dept_col,
                    "consecutive_periods",
                    "total_trend_ratio",
                    "start_fee",
                    "end_fee",
                    "severity",
                ]
            )

        # 计算严重程度
        sustained_count["severity"] = sustained_count.apply(
            lambda row: "critical"
            if (row["consecutive_periods"] >= 3 and row["total_trend_ratio"] > 0.3)
            else ("warning" if row["total_trend_ratio"] > 0.2 else "normal"),
            axis=1,
        )

        return sustained_count

    def get_trend_summary(
        self,
        data: Optional[pd.DataFrame] = None,
        period: str = "monthly",
        drg_col: str = "drg_code",
        fee_col: str = "total_fee",
        date_col: str = "order_date",
    ) -> Dict[str, Any]:
        """
        获取趋势摘要

        Args:
            data: 要分析的数据
            period: 周期类型 ('monthly' 或 'quarterly')
            drg_col: 诊断组列名
            fee_col: 费用列名
            date_col: 日期列名

        Returns:
            趋势摘要字典
        """
        if period == "quarterly":
            trend_df = self.calculate_quarterly_trend(data, drg_col=drg_col, date_col=date_col)
        else:
            trend_df = self.calculate_monthly_trend(data, drg_col=drg_col, date_col=date_col)

        if trend_df.empty:
            return {
                "total_periods": 0,
                "total_drg_dept_combinations": 0,
                "anomaly_count": 0,
                "anomaly_rate": 0.0,
                "up_trend_count": 0,
                "down_trend_count": 0,
                "stable_count": 0,
            }

        summary = {
            "total_periods": len(trend_df["year_month" if period == "monthly" else "year_quarter"].unique()),
            "total_drg_dept_combinations": len(trend_df.groupby([drg_col, "dept_code"])),
            "anomaly_count": trend_df["is_sustained_anomaly"].sum(),
            "anomaly_rate": trend_df["is_sustained_anomaly"].mean(),
            "up_trend_count": (trend_df["trend_direction"] == "up").sum(),
            "down_trend_count": (trend_df["trend_direction"] == "down").sum(),
            "stable_count": (trend_df["trend_direction"] == "stable").sum(),
            "critical_count": (trend_df["severity"] == "critical").sum(),
            "warning_count": (trend_df["severity"] == "warning").sum(),
        }

        return summary


def create_trend_analyzer(data: pd.DataFrame = None) -> TrendAnalyzer:
    """
    工厂函数：创建趋势分析器

    Args:
        data: 初始数据DataFrame

    Returns:
        配置好的趋势分析器实例
    """
    return TrendAnalyzer(data)
