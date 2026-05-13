"""
费用计算引擎 - 计算各诊断组的检查检验费用统计量
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict
from dataclasses import dataclass


@dataclass
class FeeStats:
    """费用统计结果"""

    count: int
    mean: float
    std: float
    median: float
    total: float
    min_val: float
    max_val: float
    p25: float
    p75: float


class FeeCalculatorError(Exception):
    """费用计算错误"""

    pass


class FeeCalculator:
    """
    费用计算器

    计算各诊断组的检查检验费用统计量，支持：
    - 均值、标准差、中位数计算
    - 按类别（检查费、检验费）分类统计
    - CMI值校正
    """

    def __init__(self, data: Optional[pd.DataFrame] = None):
        """
        初始化计算器

        Args:
            data: 可选的费用数据DataFrame
        """
        self.data = data
        self._cached_stats: Optional[Dict[str, FeeStats]] = None

    def set_data(self, data: pd.DataFrame) -> None:
        """
        设置数据

        Args:
            data: 费用数据DataFrame
        """
        self.data = data
        self._cached_stats = None

    def calculate_fee_stats(
        self,
        data: Optional[pd.DataFrame] = None,
        group_by: str = "drg_code",
        fee_col: str = "total_fee",
    ) -> pd.DataFrame:
        """
        计算费用统计量（均值、标准差、中位数）

        Args:
            data: 要统计的数据，默认使用已设置的数据
            group_by: 分组列，默认为 drg_code
            fee_col: 费用列名，默认为 total_fee

        Returns:
            分组统计DataFrame
        """
        df = data if data is not None else self.data
        if df is None:
            raise FeeCalculatorError("没有可统计的数据")

        if fee_col not in df.columns:
            raise FeeCalculatorError(f"数据中缺少费用列: {fee_col}")

        if group_by not in df.columns:
            raise FeeCalculatorError(f"数据中缺少分组列: {group_by}")

        # 空DataFrame直接返回空结果
        if df.empty:
            return pd.DataFrame(
                columns=[
                    group_by,
                    "count",
                    "mean",
                    "std",
                    "median",
                    "total",
                    "min",
                    "max",
                    "p25",
                    "p75",
                ]
            )

        # 按诊断组计算统计量
        stats = (
            df.groupby(group_by)[fee_col]
            .agg(
                [
                    ("count", "count"),
                    ("mean", "mean"),
                    ("std", "std"),
                    ("median", "median"),
                    ("total", "sum"),
                    ("min", "min"),
                    ("max", "max"),
                ]
            )
            .reset_index()
        )

        # 添加百分位数
        percentiles = df.groupby(group_by)[fee_col].quantile([0.25, 0.75]).unstack()
        percentiles.columns = ["p25", "p75"]
        percentiles = percentiles.reset_index()

        stats = stats.merge(percentiles, on=group_by, how="left")

        return stats

    def calculate_fee_by_category(
        self,
        data: Optional[pd.DataFrame] = None,
        category_col: str = "exam_category",
        fee_col: str = "total_fee",
    ) -> pd.DataFrame:
        """
        按类别（检查费、检验费）分类统计费用

        Args:
            data: 要统计的数据
            category_col: 类别列名
            fee_col: 费用列名

        Returns:
            分类统计DataFrame
        """
        df = data if data is not None else self.data
        if df is None:
            raise FeeCalculatorError("没有可统计的数据")

        required_cols = [category_col, fee_col]
        for col in required_cols:
            if col not in df.columns:
                raise FeeCalculatorError(f"数据中缺少必需列: {col}")

        # 按诊断组和类别分组统计
        category_stats = df.pivot_table(
            values=fee_col,
            index="drg_code",
            columns=category_col,
            aggfunc=["sum", "mean", "count"],
            fill_value=0,
        )

        return category_stats

    def calculate_cmi_adjustment(
        self,
        data: Optional[pd.DataFrame] = None,
        weight_col: str = "drg_weight",
        fee_col: str = "total_fee",
    ) -> pd.DataFrame:
        """
        支持CMI值校正，计算加权费用

        CMI（Case Mix Index）是病例组合指数，反映医院收治病例的复杂程度
        CMI校正后的费用 = 实际费用 / DRG权重

        Args:
            data: 要统计的数据
            weight_col: 权重列名
            fee_col: 费用列名

        Returns:
            包含CMI校正费用的DataFrame
        """
        df = data if data is not None else self.data
        if df is None:
            raise FeeCalculatorError("没有可统计的数据")

        if weight_col not in df.columns:
            raise FeeCalculatorError(f"数据中缺少权重列: {weight_col}")

        if fee_col not in df.columns:
            raise FeeCalculatorError(f"数据中缺少费用列: {fee_col}")

        result = df.copy()

        # 避免除以零 - 向量化操作
        result["cmi_adjusted_fee"] = np.where(result[weight_col] > 0, result[fee_col] / result[weight_col], 0)

        return result

    def calculate_dept_fee_profile(
        self,
        data: Optional[pd.DataFrame] = None,
        dept_col: str = "dept_code",
        drg_col: str = "drg_code",
        fee_col: str = "total_fee",
    ) -> pd.DataFrame:
        """
        计算各科室的费用画像

        Args:
            data: 要统计的数据
            dept_col: 科室列名
            drg_col: 诊断组列名
            fee_col: 费用列名

        Returns:
            科室费用画像DataFrame
        """
        df = data if data is not None else self.data
        if df is None:
            raise FeeCalculatorError("没有可统计的数据")

        for col in [dept_col, drg_col, fee_col]:
            if col not in df.columns:
                raise FeeCalculatorError(f"数据中缺少必需列: {col}")

        # 按科室和诊断组统计
        profile = (
            df.groupby([dept_col, drg_col])
            .agg(
                patient_count=(fee_col, "count"),
                total_fee=(fee_col, "sum"),
                avg_fee=(fee_col, "mean"),
                median_fee=(fee_col, "median"),
            )
            .reset_index()
        )

        # 计算各科室内的诊断组费用占比
        dept_totals = profile.groupby(dept_col)["total_fee"].transform("sum")
        profile["fee_ratio"] = profile["total_fee"] / dept_totals

        return profile

    def calculate_doctor_fee_profile(
        self,
        data: Optional[pd.DataFrame] = None,
        doctor_col: str = "doctor_id",
        drg_col: str = "drg_code",
        fee_col: str = "total_fee",
    ) -> pd.DataFrame:
        """
        计算各医生的费用画像

        Args:
            data: 要统计的数据
            doctor_col: 医生列名
            drg_col: 诊断组列名
            fee_col: 费用列名

        Returns:
            医生费用画像DataFrame
        """
        df = data if data is not None else self.data
        if df is None:
            raise FeeCalculatorError("没有可统计的数据")

        for col in [doctor_col, drg_col, fee_col]:
            if col not in df.columns:
                raise FeeCalculatorError(f"数据中缺少必需列: {col}")

        # 按医生和诊断组统计
        profile = (
            df.groupby([doctor_col, drg_col])
            .agg(
                case_count=(fee_col, "count"),
                total_fee=(fee_col, "sum"),
                avg_fee=(fee_col, "mean"),
                median_fee=(fee_col, "median"),
            )
            .reset_index()
        )

        # 计算各医生内的诊断组费用占比
        doctor_totals = profile.groupby(doctor_col)["total_fee"].transform("sum")
        profile["fee_ratio"] = profile["total_fee"] / doctor_totals

        return profile

    def get_fee_summary_by_drg(
        self,
        data: Optional[pd.DataFrame] = None,
        drg_col: str = "drg_code",
        fee_col: str = "total_fee",
    ) -> Dict[str, FeeStats]:
        """
        获取各诊断组的费用统计摘要

        Args:
            data: 要统计的数据
            drg_col: 诊断组列名
            fee_col: 费用列名

        Returns:
            诊断组编码 -> FeeStats 的字典
        """
        df = data if data is not None else self.data
        if df is None:
            raise FeeCalculatorError("没有可统计的数据")

        if drg_col not in df.columns or fee_col not in df.columns:
            raise FeeCalculatorError("数据中缺少必需列")

        result = {}
        for drg_code, group in df.groupby(drg_col):
            fees = group[fee_col]
            result[drg_code] = FeeStats(
                count=len(fees),
                mean=fees.mean(),
                std=fees.std() if len(fees) > 1 else 0,
                median=fees.median(),
                total=fees.sum(),
                min_val=fees.min(),
                max_val=fees.max(),
                p25=fees.quantile(0.25),
                p75=fees.quantile(0.75),
            )

        return result

    def compare_fee_between_depts(
        self,
        data: Optional[pd.DataFrame] = None,
        drg_code: str = None,
        dept_col: str = "dept_code",
        fee_col: str = "total_fee",
    ) -> pd.DataFrame:
        """
        比较同一诊断下不同科室的费用

        Args:
            data: 要分析的数据
            drg_code: 可选的诊断组编码，筛选特定诊断
            dept_col: 科室列名
            fee_col: 费用列名

        Returns:
            科室费用对比表
        """
        df = data if data is not None else self.data
        if df is None:
            raise FeeCalculatorError("没有可统计的数据")

        if drg_code is not None:
            df = df[df["drg_code"] == drg_code]

        comparison = (
            df.groupby(dept_col)
            .agg(
                case_count=(fee_col, "count"),
                total_fee=(fee_col, "sum"),
                avg_fee=(fee_col, "mean"),
                median_fee=(fee_col, "median"),
                std_fee=(fee_col, "std"),
            )
            .reset_index()
        )

        # 计算全院均值用于对比
        hospital_avg = comparison["avg_fee"].mean()
        comparison["vs_hospital_avg"] = comparison["avg_fee"] / hospital_avg

        return comparison.sort_values("avg_fee", ascending=False)


def create_fee_calculator(data: pd.DataFrame) -> FeeCalculator:
    """
    工厂函数：创建费用计算器

    Args:
        data: 初始数据DataFrame

    Returns:
        配置好的费用计算器实例
    """
    return FeeCalculator(data)
