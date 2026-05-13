"""
科室费用画像模块 - 对比同诊断下不同科室的费用发现系统性差异
"""

import pandas as pd
from typing import Optional, Dict, List, Any
from dataclasses import dataclass


@dataclass
class DeptProfile:
    """科室画像数据类"""

    dept_code: str
    dept_name: str
    patient_count: int
    case_count: int
    total_fee: float
    avg_fee: float
    median_fee: float
    std_fee: float
    exam_fee: float
    lab_fee: float
    drug_fee: float
    material_fee: float
    fee_ratio: float  # 科室费用占全院比例
    cmi: float  # 科室平均病例组合指数


@dataclass
class DeptComparisonResult:
    """科室对比结果"""

    drg_code: str
    drg_name: str
    dept_code: str
    dept_name: str
    case_count: int
    avg_fee: float
    median_fee: float
    std_fee: float
    hospital_avg: float
    dept_vs_hospital: float  # 科室 vs 全院均值比率
    dept_vs_drg_avg: float  # 科室 vs 同诊断均值比率
    is_high_cost: bool  # 是否为高费用科室
    is_low_cost: bool  # 是否为低费用科室
    z_score: float  # Z-score


class DeptProfilerError(Exception):
    """科室画像错误"""

    pass


class DeptProfiler:
    """
    科室画像分析器

    对比同诊断下不同科室的费用水平，发现：
    - 系统性高费用科室
    - 系统性低费用科室
    - 异常费用模式
    """

    def __init__(self, data: Optional[pd.DataFrame] = None):
        """
        初始化科室画像分析器

        Args:
            data: 费用数据DataFrame
        """
        self.data = data
        self._dept_profiles: Optional[Dict[str, DeptProfile]] = None
        self._comparison_cache: Optional[pd.DataFrame] = None

    def set_data(self, data: pd.DataFrame) -> None:
        """
        设置数据

        Args:
            data: 费用数据DataFrame
        """
        self.data = data
        self._dept_profiles = None
        self._comparison_cache = None

    def build_dept_profile(self, data: Optional[pd.DataFrame] = None) -> Dict[str, DeptProfile]:
        """
        构建各科室的费用画像

        Args:
            data: 要分析的数据，默认使用已设置的数据

        Returns:
            科室代码 -> DeptProfile 的字典
        """
        df = data if data is not None else self.data
        if df is None:
            raise DeptProfilerError("没有可分析的数据")

        required_cols = ["dept_code", "dept_name", "total_fee"]
        for col in required_cols:
            if col not in df.columns:
                raise DeptProfilerError(f"数据中缺少必需列: {col}")

        profiles = {}

        for dept_code, group in df.groupby("dept_code"):
            dept_name = group["dept_name"].iloc[0] if "dept_name" in group.columns else dept_code

            # 基本统计
            patient_ids = group["patient_id"].unique() if "patient_id" in group.columns else [dept_code]
            patient_count = len(patient_ids)
            case_count = len(group)
            total_fee = group["total_fee"].sum()
            avg_fee = group["total_fee"].mean()
            median_fee = group["total_fee"].median()
            std_fee = group["total_fee"].std() if case_count > 1 else 0

            # 分类费用
            exam_fee = group["exam_fee"].sum() if "exam_fee" in group.columns else 0.0
            lab_fee = group["lab_fee"].sum() if "lab_fee" in group.columns else 0.0
            drug_fee = group["drug_fee"].sum() if "drug_fee" in group.columns else 0.0
            material_fee = group["material_fee"].sum() if "material_fee" in group.columns else 0.0

            # CMI
            cmi = group["drg_weight"].mean() if "drg_weight" in group.columns else 1.0

            # 科室费用占全院比例
            hospital_total = df["total_fee"].sum()
            fee_ratio = total_fee / hospital_total if hospital_total > 0 else 0

            profiles[dept_code] = DeptProfile(
                dept_code=dept_code,
                dept_name=dept_name,
                patient_count=patient_count,
                case_count=case_count,
                total_fee=total_fee,
                avg_fee=avg_fee,
                median_fee=median_fee,
                std_fee=std_fee,
                exam_fee=exam_fee,
                lab_fee=lab_fee,
                drug_fee=drug_fee,
                material_fee=material_fee,
                fee_ratio=fee_ratio,
                cmi=cmi,
            )

        self._dept_profiles = profiles
        return profiles

    def compare_dept_fees(
        self,
        data: Optional[pd.DataFrame] = None,
        drg_code: Optional[str] = None,
        z_threshold: float = 1.5,
    ) -> pd.DataFrame:
        """
        对比不同科室的费用，发现异常科室

        Args:
            data: 要分析的数据
            drg_code: 可选的诊断组编码，筛选特定诊断
            z_threshold: Z-score阈值，超过此值视为异常

        Returns:
            科室费用对比表
        """
        df = data if data is not None else self.data
        if df is None:
            raise DeptProfilerError("没有可分析的数据")

        if drg_code is not None:
            df = df[df["drg_code"] == drg_code]

        # 计算全院各科室统计
        dept_stats = (
            df.groupby(["dept_code", "dept_name"])
            .agg(
                case_count=("total_fee", "count"),
                total_fee=("total_fee", "sum"),
                avg_fee=("total_fee", "mean"),
                median_fee=("total_fee", "median"),
                std_fee=("total_fee", "std"),
            )
            .reset_index()
        )

        # 计算全院均值
        hospital_avg = dept_stats["avg_fee"].mean()

        # 计算各科室的均值用于对比
        drg_avg = dept_stats["avg_fee"].mean()
        drg_std = dept_stats["avg_fee"].std() if len(dept_stats) > 1 else 0

        results = []
        for _, row in dept_stats.iterrows():
            dept_code = row["dept_code"]
            dept_name = row["dept_name"]
            avg_fee = row["avg_fee"]
            median_fee = row["median_fee"]
            std_fee = row["std_fee"] if pd.notna(row["std_fee"]) else 0
            case_count = row["case_count"]

            # 计算比率
            dept_vs_hospital = avg_fee / hospital_avg if hospital_avg > 0 else 0
            dept_vs_drg_avg = avg_fee / drg_avg if drg_avg > 0 else 0

            # 计算Z-score
            z_score = (avg_fee - drg_avg) / drg_std if drg_std > 0 else 0

            # 判断是否异常
            is_high_cost = z_score > z_threshold
            is_low_cost = z_score < -z_threshold

            results.append(
                DeptComparisonResult(
                    drg_code=drg_code or "ALL",
                    drg_name="全院" if drg_code is None else drg_code,
                    dept_code=dept_code,
                    dept_name=dept_name,
                    case_count=case_count,
                    avg_fee=avg_fee,
                    median_fee=median_fee,
                    std_fee=std_fee,
                    hospital_avg=hospital_avg,
                    dept_vs_hospital=dept_vs_hospital,
                    dept_vs_drg_avg=dept_vs_drg_avg,
                    is_high_cost=is_high_cost,
                    is_low_cost=is_low_cost,
                    z_score=z_score,
                )
            )

        result_df = pd.DataFrame(
            [
                {
                    "drg_code": r.drg_code,
                    "drg_name": r.drg_name,
                    "dept_code": r.dept_code,
                    "dept_name": r.dept_name,
                    "case_count": r.case_count,
                    "avg_fee": r.avg_fee,
                    "median_fee": r.median_fee,
                    "std_fee": r.std_fee,
                    "hospital_avg": r.hospital_avg,
                    "dept_vs_hospital": r.dept_vs_hospital,
                    "dept_vs_drg_avg": r.dept_vs_drg_avg,
                    "is_high_cost": r.is_high_cost,
                    "is_low_cost": r.is_low_cost,
                    "z_score": r.z_score,
                }
                for r in results
            ]
        )

        self._comparison_cache = result_df
        return result_df.sort_values("z_score", ascending=False)

    def generate_dept_comparison_table(
        self,
        data: Optional[pd.DataFrame] = None,
        top_n: int = 20,
        sort_by: str = "z_score",
        ascending: bool = False,
    ) -> pd.DataFrame:
        """
        生成科室对比表格，用于输出

        Args:
            data: 要分析的数据
            top_n: 返回前N个科室
            sort_by: 排序字段
            ascending: 是否升序

        Returns:
            科室对比表格
        """
        df = self.compare_dept_fees(data)

        if df.empty:
            return pd.DataFrame()

        # 排序
        if sort_by in df.columns:
            df = df.sort_values(sort_by, ascending=ascending)

        # 取前N个
        df = df.head(top_n)

        # 格式化输出
        output = df.copy()
        output["avg_fee"] = output["avg_fee"].apply(lambda x: f"{x:.2f}")
        output["median_fee"] = output["median_fee"].apply(lambda x: f"{x:.2f}")
        output["std_fee"] = output["std_fee"].apply(lambda x: f"{x:.2f}")
        output["hospital_avg"] = output["hospital_avg"].apply(lambda x: f"{x:.2f}")
        output["dept_vs_hospital"] = output["dept_vs_hospital"].apply(lambda x: f"{x:.2f}")
        output["dept_vs_drg_avg"] = output["dept_vs_drg_avg"].apply(lambda x: f"{x:.2f}")
        output["z_score"] = output["z_score"].apply(lambda x: f"{x:.2f}")
        output["is_high_cost"] = output["is_high_cost"].apply(lambda x: "是" if x else "")
        output["is_low_cost"] = output["is_low_cost"].apply(lambda x: "是" if x else "")

        return output

    def get_high_cost_depts(
        self,
        data: Optional[pd.DataFrame] = None,
        drg_code: Optional[str] = None,
        threshold: float = 1.5,
    ) -> List[Dict[str, Any]]:
        """
        获取高费用科室列表

        Args:
            data: 要分析的数据
            drg_code: 可选的诊断组编码
            threshold: Z-score阈值

        Returns:
            高费用科室列表
        """
        df = self.compare_dept_fees(data, drg_code, threshold)
        high_cost = df[df["is_high_cost"]]

        return high_cost.to_dict("records")

    def get_low_cost_depts(
        self,
        data: Optional[pd.DataFrame] = None,
        drg_code: Optional[str] = None,
        threshold: float = 1.5,
    ) -> List[Dict[str, Any]]:
        """
        获取低费用科室列表

        Args:
            data: 要分析的数据
            drg_code: 可选的诊断组编码
            threshold: Z-score阈值

        Returns:
            低费用科室列表
        """
        df = self.compare_dept_fees(data, drg_code, threshold)
        low_cost = df[df["is_low_cost"]]

        return low_cost.to_dict("records")

    def analyze_dept_by_drg(self, data: Optional[pd.DataFrame] = None, dept_code: str = None) -> pd.DataFrame:
        """
        分析特定科室在各诊断组中的费用表现

        Args:
            data: 要分析的数据
            dept_code: 科室代码

        Returns:
            该科室在各诊断组中的费用对比表
        """
        df = data if data is not None else self.data
        if df is None:
            raise DeptProfilerError("没有可分析的数据")

        if dept_code is not None:
            df = df[df["dept_code"] == dept_code]

        if df.empty:
            return pd.DataFrame()

        # 按诊断组和科室分组
        result = (
            df.groupby(["drg_code", "drg_name", "dept_code", "dept_name"])
            .agg(
                case_count=("total_fee", "count"),
                total_fee=("total_fee", "sum"),
                avg_fee=("total_fee", "mean"),
                median_fee=("total_fee", "median"),
            )
            .reset_index()
        )

        # 计算全院该诊断组的平均费用
        drg_avg = df.groupby("drg_code")["total_fee"].mean().reset_index()
        drg_avg.columns = ["drg_code", "drg_avg_fee"]

        result = result.merge(drg_avg, on="drg_code", how="left")
        result["dept_vs_drg"] = result["avg_fee"] / result["drg_avg_fee"]

        return result.sort_values("avg_fee", ascending=False)


def create_dept_profiler(data: pd.DataFrame = None) -> DeptProfiler:
    """
    工厂函数：创建科室画像分析器

    Args:
        data: 初始数据DataFrame

    Returns:
        配置好的科室画像分析器实例
    """
    return DeptProfiler(data)
