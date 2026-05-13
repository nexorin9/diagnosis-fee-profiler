"""
诊断分组引擎 - 按DRG/DIP主诊断对医嘱数据进行分组，支持ICD编码归一化
"""

import pandas as pd
import re
from typing import Optional, List, Dict, Any


class ICDNormalizerError(Exception):
    """ICD编码归一化错误"""

    pass


class DiagnosisGroupingError(Exception):
    """诊断分组错误"""

    pass


# ICD-10 章节映射（用于归一化）
ICD10_CHAPTER_MAP = {
    "A": "某些传染病和寄生虫病",
    "B": "某些传染病和寄生虫病",
    "C": "肿瘤",
    "D": "血液及造血器官疾病和涉及免疫机制的某些疾患",
    "E": "内分泌、营养和代谢疾病",
    "F": "精神和行为障碍",
    "G": "神经系统疾病",
    "H": "眼和附器疾病",
    "I": "循环系统疾病",
    "J": "呼吸系统疾病",
    "K": "消化系统疾病",
    "L": "皮肤和皮下组织疾病",
    "M": "肌肉骨骼系统和结缔组织疾病",
    "N": "泌尿生殖系统疾病",
    "O": "妊娠、分娩和产褥期",
    "P": "围产期疾病",
    "Q": "先天性畸形、变形和染色体异常",
    "R": "症状、体征和临床与实验室异常所见",
    "S": "损伤、中毒和外因的某些其他后果",
    "T": "损伤、中毒和外因的某些其他后果",
    "V": "疾病和死亡的外因",
    "Z": "影响健康状态和接触卫生服务因素",
}

# DRG权重参考值（中国DRG权重）
DRG_WEIGHT_REFERENCE = {
    "A01": 0.8,
    "A02": 1.0,
    "A03": 1.2,
    "A04": 0.6,
    "A05": 1.1,
    "B01": 1.5,
    "B02": 0.9,
    "B03": 1.8,
    "C01": 2.0,
    "C02": 2.0,
    "C03": 1.5,
    "D01": 0.7,
    "D02": 0.8,
    "E01": 1.0,
    "E02": 0.9,
    "F01": 1.2,
    "F02": 0.8,
    "G01": 1.3,
    "G02": 1.0,
    "H01": 0.6,
    "H02": 0.7,
    "I01": 1.4,
    "I02": 1.0,
    "I03": 1.2,
    "J01": 0.9,
    "J02": 1.0,
    "J03": 0.8,
    "K01": 1.0,
    "K02": 0.9,
    "K03": 1.1,
    "L01": 0.5,
    "L02": 0.6,
    "M01": 1.0,
    "M02": 1.2,
    "N01": 1.0,
    "N02": 0.9,
}


def normalize_icd_code(code: str) -> str:
    """
    归一化ICD编码格式

    支持格式：
    - ICD-10: A00, A01.1, A01.11
    - DRG: A01, B02 等
    - 混合格式自动识别

    Args:
        code: 原始编码

    Returns:
        归一化后的编码（大写，去除空白）

    Raises:
        ICDNormalizerError: 编码格式无法识别
    """
    if not code or not isinstance(code, str):
        raise ICDNormalizerError(f"无效的ICD编码: {code}")

    # 去除空白，转大写
    normalized = code.strip().upper()

    # 检查是否为空
    if not normalized:
        raise ICDNormalizerError("ICD编码为空")

    # DRG格式: 单字母+2位数字 (如 A01, B02)
    drg_pattern = r"^[A-Z]\d{2}$"
    if re.match(drg_pattern, normalized):
        return normalized

    # ICD-10格式: 字母+2位数字 + 可选 .+数字
    # 需要归一化为DRG格式（去除小数部分）
    icd10_pattern = r"^[A-Z]\d{2}(\.\d+)?$"
    if re.match(icd10_pattern, normalized):
        # 提取基础代码（去除小数部分）
        base_code = normalized.split(".")[0]
        return base_code

    # 尝试处理无点号的长格式编码 C001 -> C00, A0011 -> A01
    code_without_dot = re.sub(r"\.", "", normalized)
    if re.match(r"^[A-Z]\d{3,}$", code_without_dot):
        # C001 -> C00 (取前3位)
        base_code = code_without_dot[:3]
        return base_code

    raise ICDNormalizerError(f"无法识别的ICD编码格式: {code}")


def extract_icd_chapter(code: str) -> Optional[str]:
    """
    提取ICD编码的章节信息

    Args:
        code: ICD或DRG编码

    Returns:
        章节名称，如无法识别返回None
    """
    try:
        normalized = normalize_icd_code(code)
        first_char = normalized[0]
        return ICD10_CHAPTER_MAP.get(first_char)
    except ICDNormalizerError:
        return None


def get_drg_weight(drg_code: str, default_weight: float = 1.0) -> float:
    """
    获取DRG权重值

    Args:
        drg_code: DRG编码
        default_weight: 未找到时的默认值

    Returns:
        DRG权重值
    """
    try:
        normalized = normalize_icd_code(drg_code)
        return DRG_WEIGHT_REFERENCE.get(normalized, default_weight)
    except ICDNormalizerError:
        return default_weight


class DiagnosisGrouper:
    """
    诊断分组器

    按DRG/DIP主诊断对医嘱数据进行分组，支持：
    - ICD/DRG编码归一化
    - 多维度分组（诊断、科室、医生）
    - 分组统计
    """

    def __init__(self, data: Optional[pd.DataFrame] = None):
        """
        初始化分组器

        Args:
            data: 可选的数据DataFrame
        """
        self.data = data
        self._grouped_data: Optional[pd.DataFrame] = None
        self._diagnosis_stats: Optional[Dict[str, Dict[str, Any]]] = None

    def set_data(self, data: pd.DataFrame) -> None:
        """
        设置数据

        Args:
            data: 医嘱或诊断数据DataFrame
        """
        self.data = data
        self._grouped_data = None
        self._diagnosis_stats = None

    def group_by_diagnosis(self, data: Optional[pd.DataFrame] = None, normalize: bool = True) -> pd.DataFrame:
        """
        按诊断分组数据

        Args:
            data: 要分组的数据，默认使用已设置的数据
            normalize: 是否归一化编码

        Returns:
            分组后的DataFrame，新增 normalized_code 列

        Raises:
            DiagnosisGroupingError: 分组失败
        """
        df = data if data is not None else self.data
        if df is None:
            raise DiagnosisGroupingError("没有可分组的数据")

        if "drg_code" not in df.columns:
            raise DiagnosisGroupingError("数据中缺少 drg_code 列")

        result = df.copy()

        if normalize:
            # 归一化编码
            normalized_codes = []
            for code in result["drg_code"]:
                try:
                    normalized_codes.append(normalize_icd_code(code))
                except ICDNormalizerError:
                    normalized_codes.append(None)
            result["normalized_code"] = normalized_codes
        else:
            result["normalized_code"] = result["drg_code"]

        self._grouped_data = result
        return result

    def get_diagnosis_summary(
        self, data: Optional[pd.DataFrame] = None, group_col: str = "normalized_code"
    ) -> pd.DataFrame:
        """
        获取诊断分组汇总统计

        Args:
            data: 要统计的数据，默认使用已分组的数据
            group_col: 分组列名

        Returns:
            分组统计DataFrame
        """
        if data is not None:
            df = data
        elif self._grouped_data is not None:
            df = self._grouped_data
        else:
            raise DiagnosisGroupingError("没有可统计的数据，请先调用 group_by_diagnosis")

        if group_col not in df.columns:
            raise DiagnosisGroupingError(f"数据中缺少 {group_col} 列")

        # 按诊断分组统计
        summary = (
            df.groupby(group_col)
            .agg(
                patient_count=("patient_id", "nunique"),
                order_count=("order_id", "count") if "order_id" in df.columns else ("patient_id", "count"),
                total_fee=("total_fee", "sum"),
                avg_fee=("total_fee", "mean"),
                dept_count=("dept_code", "nunique"),
            )
            .reset_index()
        )

        summary["avg_fee_per_patient"] = summary["total_fee"] / summary["patient_count"]

        return summary

    def get_department_diagnosis_matrix(self, data: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        获取科室-诊断矩阵（各科室在各诊断上的费用）

        Args:
            data: 要分析的数据

        Returns:
            透视表：行=科室，列=诊断编码，值=总费用
        """
        if data is not None:
            df = data
        elif self._grouped_data is not None:
            df = self._grouped_data
        else:
            raise DiagnosisGroupingError("没有可分析的数据")

        matrix = pd.pivot_table(
            df,
            values="total_fee",
            index="dept_code",
            columns="normalized_code",
            aggfunc="sum",
            fill_value=0,
        )

        return matrix

    def get_top_diagnoses(
        self, n: int = 10, by: str = "total_fee", data: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        获取Top N诊断

        Args:
            n: 返回数量
            by: 排序依据（total_fee/patient_count/order_count）
            data: 要分析的数据

        Returns:
            Top N诊断DataFrame
        """
        summary = self.get_diagnosis_summary(data)

        if by not in summary.columns:
            raise DiagnosisGroupingError(f"无效的排序字段: {by}")

        return summary.nlargest(n, by)

    def filter_by_diagnosis_group(
        self,
        diagnosis_codes: List[str],
        data: Optional[pd.DataFrame] = None,
        normalize: bool = True,
    ) -> pd.DataFrame:
        """
        按诊断编码列表筛选数据

        Args:
            diagnosis_codes: 诊断编码列表
            data: 要筛选的数据
            normalize: 是否归一化编码

        Returns:
            筛选后的数据
        """
        if data is not None:
            df = data
        elif self._grouped_data is not None:
            df = self._grouped_data
        else:
            raise DiagnosisGroupingError("没有可筛选的数据")

        if normalize:
            normalized = []
            for code in diagnosis_codes:
                try:
                    normalized.append(normalize_icd_code(code))
                except ICDNormalizerError:
                    pass
            diagnosis_codes = normalized

        return df[df["normalized_code"].isin(diagnosis_codes)]

    def get_diagnosis_distribution(self) -> Dict[str, int]:
        """
        获取诊断分布（各诊断编码的记录数）

        Returns:
            诊断编码->记录数字典
        """
        if self._grouped_data is None:
            raise DiagnosisGroupingError("没有可统计的数据")

        return self._grouped_data["normalized_code"].value_counts().to_dict()

    def merge_with_reference_weight(self, data: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        将DRG参考权重合并到数据中

        Args:
            data: 要处理的数据

        Returns:
            包含权重的DataFrame，新增 reference_weight 列
        """
        if data is not None:
            df = data.copy()
        elif self._grouped_data is not None:
            df = self._grouped_data.copy()
        else:
            raise DiagnosisGroupingError("没有可处理的数据")

        df["reference_weight"] = df["normalized_code"].apply(get_drg_weight)

        return df


def create_diagnosis_grouper(data: pd.DataFrame) -> DiagnosisGrouper:
    """
    工厂函数：创建诊断分组器

    Args:
        data: 初始数据DataFrame

    Returns:
        配置好的诊断分组器实例
    """
    grouper = DiagnosisGrouper(data)
    grouper.group_by_diagnosis()
    return grouper
