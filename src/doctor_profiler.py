"""
医生费用画像模块 - 按医生维度聚合费用数据，发现同诊断下医生间费用差异
"""

import pandas as pd
from typing import Optional, Dict, List, Any
from dataclasses import dataclass


@dataclass
class DoctorProfile:
    """医生画像数据类"""

    doctor_id: str
    doctor_name: Optional[str]
    dept_code: str
    dept_name: Optional[str]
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
    cmi: float  # 医生平均病例组合指数
    dominant_drg: str  # 主诊诊断组


@dataclass
class DoctorComparisonResult:
    """医生费用对比结果"""

    doctor_id: str
    doctor_name: Optional[str]
    dept_code: str
    dept_name: Optional[str]
    drg_code: str
    drg_name: str
    case_count: int
    avg_fee: float
    median_fee: float
    std_fee: float
    hospital_avg: float
    dept_avg: float
    doctor_vs_hospital: float  # 医生 vs 全院均值比率
    doctor_vs_dept: float  # 医生 vs 科室均值比率
    is_high_cost: bool  # 是否为高费用医生
    is_low_cost: bool  # 是否为低费用医生
    z_score: float  # Z-score


class DoctorProfilerError(Exception):
    """医生画像错误"""

    pass


class DoctorProfiler:
    """
    医生费用画像分析器

    按医生维度聚合费用数据，发现：
    - 同诊断下医生间费用差异
    - 系统性高费用医生
    - 系统性低费用医生
    - 异常费用模式
    """

    def __init__(self, data: Optional[pd.DataFrame] = None):
        """
        初始化医生画像分析器

        Args:
            data: 费用数据DataFrame
        """
        self.data = data
        self._doctor_profiles: Optional[Dict[str, DoctorProfile]] = None
        self._comparison_cache: Optional[pd.DataFrame] = None

    def set_data(self, data: pd.DataFrame) -> None:
        """
        设置数据

        Args:
            data: 费用数据DataFrame
        """
        self.data = data
        self._doctor_profiles = None
        self._comparison_cache = None

    def build_doctor_profile(self, data: Optional[pd.DataFrame] = None) -> Dict[str, DoctorProfile]:
        """
        构建各医生的费用画像

        Args:
            data: 要分析的数据，默认使用已设置的数据

        Returns:
            医生ID -> DoctorProfile 的字典
        """
        df = data if data is not None else self.data
        if df is None:
            raise DoctorProfilerError("没有可分析的数据")

        required_cols = ["doctor_id", "total_fee"]
        for col in required_cols:
            if col not in df.columns:
                raise DoctorProfilerError(f"数据中缺少必需列: {col}")

        profiles = {}

        for doctor_id, group in df.groupby("doctor_id"):
            doctor_name = (
                group["doctor_name"].iloc[0]
                if "doctor_name" in group.columns
                else None
                if "doctor_name" in group.columns
                else doctor_id
            )
            dept_code = group["dept_code"].iloc[0] if "dept_code" in group.columns else "UNKNOWN"
            dept_name = group["dept_name"].iloc[0] if "dept_name" in group.columns else None

            # 基本统计
            patient_ids = group["patient_id"].unique() if "patient_id" in group.columns else [doctor_id]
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

            # 主诊诊断组
            if "drg_code" in group.columns:
                dominant_drg = group["drg_code"].mode().iloc[0] if len(group) > 0 else "UNKNOWN"
            else:
                dominant_drg = "UNKNOWN"

            profiles[doctor_id] = DoctorProfile(
                doctor_id=doctor_id,
                doctor_name=doctor_name,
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
                cmi=cmi,
                dominant_drg=dominant_drg,
            )

        self._doctor_profiles = profiles
        return profiles

    def compare_doctor_fees(
        self,
        data: Optional[pd.DataFrame] = None,
        drg_code: Optional[str] = None,
        dept_code: Optional[str] = None,
        z_threshold: float = 1.5,
    ) -> pd.DataFrame:
        """
        对比不同医生的费用，发现异常医生

        Args:
            data: 要分析的数据
            drg_code: 可选的诊断组编码，筛选特定诊断
            dept_code: 可选的科室编码，筛选特定科室
            z_threshold: Z-score阈值，超过此值视为异常

        Returns:
            医生费用对比表
        """
        df = data if data is not None else self.data
        if df is None:
            raise DoctorProfilerError("没有可分析的数据")

        if drg_code is not None:
            df = df[df["drg_code"] == drg_code]

        if dept_code is not None:
            df = df[df["dept_code"] == dept_code]

        if df.empty:
            return pd.DataFrame()

        # 计算全院各医生统计
        doctor_stats = (
            df.groupby(["doctor_id", "dept_code", "dept_name"])
            .agg(
                case_count=("total_fee", "count"),
                total_fee=("total_fee", "sum"),
                avg_fee=("total_fee", "mean"),
                median_fee=("total_fee", "median"),
                std_fee=("total_fee", "std"),
            )
            .reset_index()
        )

        # 添加医生名称（如果有）
        if "doctor_name" in df.columns:
            doctor_names = df.groupby("doctor_id")["doctor_name"].first().reset_index()
            doctor_stats = doctor_stats.merge(doctor_names, on="doctor_id", how="left")
        else:
            doctor_stats["doctor_name"] = doctor_stats["doctor_id"]

        # 计算全院均值
        hospital_avg = doctor_stats["avg_fee"].mean()

        # 计算科室均值（用于对比）
        dept_avg_map = doctor_stats.groupby("dept_code")["avg_fee"].mean().to_dict()

        results = []
        for _, row in doctor_stats.iterrows():
            doctor_id = row["doctor_id"]
            doctor_name = row.get("doctor_name", doctor_id)
            dept_code_row = row["dept_code"]
            dept_name = row.get("dept_name", dept_code_row)
            avg_fee = row["avg_fee"]
            median_fee = row["median_fee"]
            std_fee = row["std_fee"] if pd.notna(row["std_fee"]) else 0
            case_count = row["case_count"]

            # 计算比率
            doctor_vs_hospital = avg_fee / hospital_avg if hospital_avg > 0 else 0

            # 科室均值
            dept_avg = dept_avg_map.get(dept_code_row, hospital_avg)
            doctor_vs_dept = avg_fee / dept_avg if dept_avg > 0 else 0

            # 计算Z-score（基于全院）
            drg_avg = doctor_stats["avg_fee"].mean()
            drg_std = doctor_stats["avg_fee"].std() if len(doctor_stats) > 1 else 0
            z_score = (avg_fee - drg_avg) / drg_std if drg_std > 0 else 0

            # 判断是否异常
            is_high_cost = z_score > z_threshold
            is_low_cost = z_score < -z_threshold

            results.append(
                DoctorComparisonResult(
                    doctor_id=doctor_id,
                    doctor_name=doctor_name if doctor_name != doctor_id else None,
                    dept_code=dept_code_row,
                    dept_name=dept_name,
                    drg_code=drg_code or "ALL",
                    drg_name="全院" if drg_code is None else drg_code,
                    case_count=case_count,
                    avg_fee=avg_fee,
                    median_fee=median_fee,
                    std_fee=std_fee,
                    hospital_avg=hospital_avg,
                    dept_avg=dept_avg,
                    doctor_vs_hospital=doctor_vs_hospital,
                    doctor_vs_dept=doctor_vs_dept,
                    is_high_cost=is_high_cost,
                    is_low_cost=is_low_cost,
                    z_score=z_score,
                )
            )

        result_df = pd.DataFrame(
            [
                {
                    "doctor_id": r.doctor_id,
                    "doctor_name": r.doctor_name,
                    "dept_code": r.dept_code,
                    "dept_name": r.dept_name,
                    "drg_code": r.drg_code,
                    "drg_name": r.drg_name,
                    "case_count": r.case_count,
                    "avg_fee": r.avg_fee,
                    "median_fee": r.median_fee,
                    "std_fee": r.std_fee,
                    "hospital_avg": r.hospital_avg,
                    "dept_avg": r.dept_avg,
                    "doctor_vs_hospital": r.doctor_vs_hospital,
                    "doctor_vs_dept": r.doctor_vs_dept,
                    "is_high_cost": r.is_high_cost,
                    "is_low_cost": r.is_low_cost,
                    "z_score": r.z_score,
                }
                for r in results
            ]
        )

        self._comparison_cache = result_df
        return result_df.sort_values("z_score", ascending=False)

    def generate_doctor_comparison_table(
        self,
        data: Optional[pd.DataFrame] = None,
        top_n: int = 20,
        sort_by: str = "z_score",
        ascending: bool = False,
    ) -> pd.DataFrame:
        """
        生成医生对比表格，用于输出

        Args:
            data: 要分析的数据
            top_n: 返回前N个医生
            sort_by: 排序字段
            ascending: 是否升序

        Returns:
            医生对比表格
        """
        df = self.compare_doctor_fees(data)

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
        output["dept_avg"] = output["dept_avg"].apply(lambda x: f"{x:.2f}")
        output["doctor_vs_hospital"] = output["doctor_vs_hospital"].apply(lambda x: f"{x:.2f}")
        output["doctor_vs_dept"] = output["doctor_vs_dept"].apply(lambda x: f"{x:.2f}")
        output["z_score"] = output["z_score"].apply(lambda x: f"{x:.2f}")
        output["is_high_cost"] = output["is_high_cost"].apply(lambda x: "是" if x else "")
        output["is_low_cost"] = output["is_low_cost"].apply(lambda x: "是" if x else "")

        return output

    def get_high_cost_doctors(
        self,
        data: Optional[pd.DataFrame] = None,
        drg_code: Optional[str] = None,
        dept_code: Optional[str] = None,
        threshold: float = 1.5,
    ) -> List[Dict[str, Any]]:
        """
        获取高费用医生列表

        Args:
            data: 要分析的数据
            drg_code: 可选的诊断组编码
            dept_code: 可选的科室编码
            threshold: Z-score阈值

        Returns:
            高费用医生列表
        """
        df = self.compare_doctor_fees(data, drg_code, dept_code, threshold)
        high_cost = df[df["is_high_cost"]]

        return high_cost.to_dict("records")

    def get_low_cost_doctors(
        self,
        data: Optional[pd.DataFrame] = None,
        drg_code: Optional[str] = None,
        dept_code: Optional[str] = None,
        threshold: float = 1.5,
    ) -> List[Dict[str, Any]]:
        """
        获取低费用医生列表

        Args:
            data: 要分析的数据
            drg_code: 可选的诊断组编码
            dept_code: 可选的科室编码
            threshold: Z-score阈值

        Returns:
            低费用医生列表
        """
        df = self.compare_doctor_fees(data, drg_code, dept_code, threshold)
        low_cost = df[df["is_low_cost"]]

        return low_cost.to_dict("records")

    def analyze_doctor_by_drg(self, data: Optional[pd.DataFrame] = None, doctor_id: str = None) -> pd.DataFrame:
        """
        分析特定医生在各诊断组中的费用表现

        Args:
            data: 要分析的数据
            doctor_id: 医生ID

        Returns:
            该医生在各诊断组中的费用对比表
        """
        df = data if data is not None else self.data
        if df is None:
            raise DoctorProfilerError("没有可分析的数据")

        if doctor_id is not None:
            df = df[df["doctor_id"] == doctor_id]

        if df.empty:
            return pd.DataFrame()

        # 按诊断组和医生分组
        result = (
            df.groupby(["doctor_id", "drg_code", "drg_name", "dept_code", "dept_name"])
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
        result["doctor_vs_drg"] = result["avg_fee"] / result["drg_avg_fee"]

        return result.sort_values("avg_fee", ascending=False)

    def get_doctor_ranking(
        self,
        data: Optional[pd.DataFrame] = None,
        drg_code: Optional[str] = None,
        dept_code: Optional[str] = None,
        limit: int = 50,
    ) -> pd.DataFrame:
        """
        获取医生费用排名

        Args:
            data: 要分析的数据
            drg_code: 可选的诊断组编码
            dept_code: 可选的科室编码
            limit: 返回数量限制

        Returns:
            医生费用排名表
        """
        df = self.compare_doctor_fees(data, drg_code, dept_code)

        if df.empty:
            return pd.DataFrame()

        # 按Z-score排序
        ranking = df.sort_values("z_score", ascending=False).head(limit)

        # 添加排名列
        ranking.insert(0, "rank", range(1, len(ranking) + 1))

        return ranking


def create_doctor_profiler(data: pd.DataFrame = None) -> DoctorProfiler:
    """
    工厂函数：创建医生画像分析器

    Args:
        data: 初始数据DataFrame

    Returns:
        配置好的医生画像分析器实例
    """
    return DoctorProfiler(data)
