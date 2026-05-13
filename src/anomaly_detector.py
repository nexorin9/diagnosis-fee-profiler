"""
异常检测器 - 使用Z-score和IQR方法检测费用异常偏高的诊断组
"""

import pandas as pd
import numpy as np
from typing import Optional
from dataclasses import dataclass


@dataclass
class AnomalyResult:
    """异常检测结果"""

    drg_code: str
    dept_code: Optional[str]
    doctor_id: Optional[str]
    actual_value: float
    threshold: float
    anomaly_type: str  # 'zscore', 'iqr', 'percentile'
    severity: str  # 'normal', 'warning', 'critical'


class AnomalyDetectorError(Exception):
    """异常检测错误"""

    pass


class AnomalyDetector:
    """
    异常检测器

    使用多种统计方法检测费用异常偏高的诊断组：
    - Z-score：基于标准差的异常检测
    - IQR：基于四分位距的异常检测
    - Percentile：基于百分位数的异常检测
    """

    def __init__(
        self,
        data: Optional[pd.DataFrame] = None,
        zscore_threshold: float = 2.0,
        iqr_multiplier: float = 1.5,
        percentile_threshold: float = 90.0,
    ):
        """
        初始化异常检测器

        Args:
            data: 费用数据DataFrame
            zscore_threshold: Z-score阈值，默认为2.0
            iqr_multiplier: IQR倍数，默认为1.5
            percentile_threshold: 百分位阈值，默认为90.0
        """
        self.data = data
        self.zscore_threshold = zscore_threshold
        self.iqr_multiplier = iqr_multiplier
        self.percentile_threshold = percentile_threshold
        self._cached_anomalies: Optional[pd.DataFrame] = None

    def set_data(self, data: pd.DataFrame) -> None:
        """
        设置数据

        Args:
            data: 费用数据DataFrame
        """
        self.data = data
        self._cached_anomalies = None

    def detect_zscore_outliers(
        self,
        data: Optional[pd.DataFrame] = None,
        group_by: str = "drg_code",
        fee_col: str = "total_fee",
        min_samples: int = 5,
    ) -> pd.DataFrame:
        """
        使用Z-score方法检测费用异常

        Z-score = (x - mean) / std
        异常判定：|Z-score| > threshold

        Args:
            data: 要检测的数据
            group_by: 分组列
            fee_col: 费用列
            min_samples: 最小样本数，少于此值不进行检测

        Returns:
            异常检测结果DataFrame
        """
        df = data if data is not None else self.data
        if df is None:
            raise AnomalyDetectorError("没有可检测的数据")

        if group_by not in df.columns:
            raise AnomalyDetectorError(f"数据中缺少分组列: {group_by}")

        if fee_col not in df.columns:
            raise AnomalyDetectorError(f"数据中缺少费用列: {fee_col}")

        if df.empty:
            return pd.DataFrame(
                columns=[
                    "drg_code",
                    "dept_code",
                    "doctor_id",
                    "actual_value",
                    "threshold",
                    "zscore",
                    "anomaly_type",
                    "severity",
                ]
            )

        # 按诊断组计算Z-score，使用transform
        def calc_zscore(x):
            if len(x) < min_samples:
                return pd.Series([np.nan] * len(x), index=x.index)
            mean_val = x.mean()
            std_val = x.std()
            if std_val == 0:
                return pd.Series([0.0] * len(x), index=x.index)
            return (x - mean_val) / std_val

        df = df.copy()
        df["zscore"] = df.groupby(group_by)[fee_col].transform(calc_zscore)

        # 筛选异常记录
        anomalies = df[np.abs(df["zscore"]) > self.zscore_threshold].copy()

        if anomalies.empty:
            return pd.DataFrame(
                columns=[
                    "drg_code",
                    "dept_code",
                    "doctor_id",
                    "actual_value",
                    "threshold",
                    "zscore",
                    "anomaly_type",
                    "severity",
                ]
            )

        # 构建结果
        result = anomalies.rename(columns={fee_col: "actual_value"})
        result["threshold"] = self.zscore_threshold
        result["anomaly_type"] = "zscore"
        result["severity"] = np.where(np.abs(result["zscore"]) > 3, "critical", "warning")

        return result[
            [
                group_by,
                "dept_code",
                "doctor_id",
                "actual_value",
                "threshold",
                "zscore",
                "anomaly_type",
                "severity",
            ]
        ]

    def detect_iqr_outliers(
        self,
        data: Optional[pd.DataFrame] = None,
        group_by: str = "drg_code",
        fee_col: str = "total_fee",
        min_samples: int = 5,
    ) -> pd.DataFrame:
        """
        使用IQR方法检测费用异常

        IQR = Q3 - Q1
        异常判定：value > Q3 + multiplier * IQR 或 value < Q1 - multiplier * IQR

        Args:
            data: 要检测的数据
            group_by: 分组列
            fee_col: 费用列
            min_samples: 最小样本数

        Returns:
            异常检测结果DataFrame
        """
        df = data if data is not None else self.data
        if df is None:
            raise AnomalyDetectorError("没有可检测的数据")

        if group_by not in df.columns:
            raise AnomalyDetectorError(f"数据中缺少分组列: {group_by}")

        if fee_col not in df.columns:
            raise AnomalyDetectorError(f"数据中缺少费用列: {fee_col}")

        if df.empty:
            return pd.DataFrame(
                columns=[
                    "drg_code",
                    "dept_code",
                    "doctor_id",
                    "actual_value",
                    "q1",
                    "q3",
                    "iqr",
                    "upper_bound",
                    "lower_bound",
                    "anomaly_type",
                    "severity",
                ]
            )

        df = df.copy()

        # 按组计算IQR边界 - 使用向量化方法
        def calc_iqr_bounds(group):
            if len(group) < min_samples:
                return pd.Series(
                    {
                        "q1": np.nan,
                        "q3": np.nan,
                        "iqr": np.nan,
                        "upper_bound": np.nan,
                        "lower_bound": np.nan,
                    }
                )

            q1 = group[fee_col].quantile(0.25)
            q3 = group[fee_col].quantile(0.75)
            iqr = q3 - q1
            upper_bound = q3 + self.iqr_multiplier * iqr
            lower_bound = q1 - self.iqr_multiplier * iqr
            return pd.Series(
                {
                    "q1": q1,
                    "q3": q3,
                    "iqr": iqr,
                    "upper_bound": upper_bound,
                    "lower_bound": lower_bound,
                }
            )

        # 使用 groupby().apply() 代替循环 - 更高效的向量化
        iqr_stats = df.groupby(group_by).apply(lambda g: calc_iqr_bounds(g)).reset_index()

        # 合并到原始数据
        df = df.merge(iqr_stats, on=group_by, how="left")

        # 筛选异常记录
        anomalies = df[(df[fee_col] > df["upper_bound"]) | (df[fee_col] < df["lower_bound"])].copy()

        if anomalies.empty:
            return pd.DataFrame(
                columns=[
                    "drg_code",
                    "dept_code",
                    "doctor_id",
                    "actual_value",
                    "q1",
                    "q3",
                    "iqr",
                    "upper_bound",
                    "lower_bound",
                    "anomaly_type",
                    "severity",
                ]
            )

        # 构建结果
        result = anomalies.rename(columns={fee_col: "actual_value"})
        result["anomaly_type"] = "iqr"
        result["severity"] = "critical"  # IQR异常通常是明显异常

        return result[
            [
                group_by,
                "dept_code",
                "doctor_id",
                "actual_value",
                "q1",
                "q3",
                "iqr",
                "upper_bound",
                "lower_bound",
                "anomaly_type",
                "severity",
            ]
        ]

    def detect_by_percentile(
        self,
        data: Optional[pd.DataFrame] = None,
        group_by: str = "drg_code",
        fee_col: str = "total_fee",
        min_samples: int = 5,
    ) -> pd.DataFrame:
        """
        使用百分位数方法检测费用异常

        异常判定：value > percentile_threshold

        Args:
            data: 要检测的数据
            group_by: 分组列
            fee_col: 费用列
            min_samples: 最小样本数

        Returns:
            异常检测结果DataFrame
        """
        df = data if data is not None else self.data
        if df is None:
            raise AnomalyDetectorError("没有可检测的数据")

        if group_by not in df.columns:
            raise AnomalyDetectorError(f"数据中缺少分组列: {group_by}")

        if fee_col not in df.columns:
            raise AnomalyDetectorError(f"数据中缺少费用列: {fee_col}")

        if df.empty:
            return pd.DataFrame(
                columns=[
                    "drg_code",
                    "dept_code",
                    "doctor_id",
                    "actual_value",
                    "threshold",
                    "threshold_value",
                    "anomaly_type",
                    "severity",
                ]
            )

        df = df.copy()

        # 按组计算百分位阈值
        def calc_percentile_threshold(group):
            if len(group) < min_samples:
                return pd.Series({"threshold_value": np.nan, "threshold": self.percentile_threshold})

            threshold_value = group[fee_col].quantile(self.percentile_threshold / 100.0)
            return pd.Series(
                {
                    "threshold_value": threshold_value,
                    "threshold": self.percentile_threshold,
                }
            )

        # 计算每个诊断组的百分位统计量 - 使用 groupby().apply() 代替循环
        percentile_stats = df.groupby(group_by).apply(lambda g: calc_percentile_threshold(g)).reset_index()

        # 合并到原始数据
        df = df.merge(percentile_stats, on=group_by, how="left")

        # 筛选异常记录
        anomalies = df[df[fee_col] > df["threshold_value"]].copy()

        if anomalies.empty:
            return pd.DataFrame(
                columns=[
                    "drg_code",
                    "dept_code",
                    "doctor_id",
                    "actual_value",
                    "threshold",
                    "threshold_value",
                    "anomaly_type",
                    "severity",
                ]
            )

        # 构建结果
        result = anomalies.rename(columns={fee_col: "actual_value"})
        result["anomaly_type"] = "percentile"
        # 计算严重程度：超过阈值20%以上为critical，否则为warning
        result["severity"] = np.where(
            result["actual_value"] > result["threshold_value"] * 1.2,
            "critical",
            "warning",
        )

        return result[
            [
                group_by,
                "dept_code",
                "doctor_id",
                "actual_value",
                "threshold",
                "threshold_value",
                "anomaly_type",
                "severity",
            ]
        ]

    def detect_all(
        self,
        data: Optional[pd.DataFrame] = None,
        group_by: str = "drg_code",
        fee_col: str = "total_fee",
        min_samples: int = 5,
    ) -> pd.DataFrame:
        """
        综合使用多种方法进行异常检测

        Args:
            data: 要检测的数据
            group_by: 分组列
            fee_col: 费用列
            min_samples: 最小样本数

        Returns:
            合并后的异常检测结果
        """
        df = data if data is not None else self.data
        if df is None:
            raise AnomalyDetectorError("没有可检测的数据")

        # 获取各方法异常结果
        zscore_anomalies = self.detect_zscore_outliers(df, group_by, fee_col, min_samples)
        iqr_anomalies = self.detect_iqr_outliers(df, group_by, fee_col, min_samples)
        percentile_anomalies = self.detect_by_percentile(df, group_by, fee_col, min_samples)

        # 合并结果（去重，保留最严重的结果）
        all_anomalies = pd.concat([zscore_anomalies, iqr_anomalies, percentile_anomalies])

        if all_anomalies.empty:
            return pd.DataFrame(
                columns=[
                    "drg_code",
                    "dept_code",
                    "doctor_id",
                    "actual_value",
                    "anomaly_type",
                    "severity",
                    "detection_methods",
                ]
            )

        # 按记录聚合
        key_cols = [group_by, "dept_code", "doctor_id"]
        if "actual_value" not in all_anomalies.columns:
            all_anomalies["actual_value"] = all_anomalies.get(fee_col, np.nan)

        aggregated = (
            all_anomalies.groupby(key_cols)
            .agg(
                {
                    "actual_value": "first",
                    "severity": lambda s: "critical" if "critical" in s.values else "warning",
                    "anomaly_type": lambda s: ", ".join(s.unique()),
                }
            )
            .reset_index()
        )

        aggregated = aggregated.rename(columns={"anomaly_type": "detection_methods"})

        return aggregated

    def get_anomaly_summary(
        self,
        data: Optional[pd.DataFrame] = None,
        group_by: str = "drg_code",
        fee_col: str = "total_fee",
        min_samples: int = 5,
    ) -> pd.DataFrame:
        """
        获取异常检测摘要

        按诊断组统计异常数量和比例

        Args:
            data: 要检测的数据
            group_by: 分组列
            fee_col: 费用列
            min_samples: 最小样本数

        Returns:
            异常摘要DataFrame
        """
        df = data if data is not None else self.data
        if df is None:
            raise AnomalyDetectorError("没有可检测的数据")

        # 获取所有异常
        anomalies = self.detect_all(df, group_by, fee_col, min_samples)

        if anomalies.empty:
            return pd.DataFrame(
                columns=[
                    "drg_code",
                    "total_cases",
                    "anomaly_count",
                    "anomaly_rate",
                    "severity",
                ]
            )

        # 统计每个诊断组的异常
        group_col = group_by if group_by in anomalies.columns else "drg_code"
        summary = (
            anomalies.groupby(group_col)
            .agg(
                {
                    "actual_value": "count",
                    "severity": lambda s: "critical" if "critical" in s.values else "warning",
                }
            )
            .reset_index()
        )
        summary.columns = [group_col, "anomaly_count", "severity"]

        # 计算总病例数
        total_counts = df.groupby(group_by).size().reset_index(name="total_cases")
        summary = summary.merge(total_counts, on=group_by, how="right")
        summary["anomaly_count"] = summary["anomaly_count"].fillna(0).astype(int)
        summary["anomaly_rate"] = summary["anomaly_count"] / summary["total_cases"]
        summary["severity"] = summary["severity"].fillna("normal")

        return summary[[group_by, "total_cases", "anomaly_count", "anomaly_rate", "severity"]]


def create_anomaly_detector(
    data: pd.DataFrame,
    zscore_threshold: float = 2.0,
    iqr_multiplier: float = 1.5,
    percentile_threshold: float = 90.0,
) -> AnomalyDetector:
    """
    工厂函数：创建异常检测器

    Args:
        data: 初始数据DataFrame
        zscore_threshold: Z-score阈值
        iqr_multiplier: IQR倍数
        percentile_threshold: 百分位阈值

    Returns:
        配置好的异常检测器实例
    """
    return AnomalyDetector(
        data,
        zscore_threshold=zscore_threshold,
        iqr_multiplier=iqr_multiplier,
        percentile_threshold=percentile_threshold,
    )
