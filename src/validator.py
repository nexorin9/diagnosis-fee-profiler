"""
数据验证模块 - 实现数据质量验证规则，检查异常数据（负费用、缺失诊断等）
"""

import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass


@dataclass
class ValidationIssue:
    """验证问题记录"""
    issue_type: str  # 问题类型：negative_fee, missing_diagnosis, invalid_date, etc.
    severity: str  # severity: error, warning, info
    count: int  # 问题数量
    description: str  # 问题描述
    affected_rows: Optional[List[int]] = None  # 受影响行索引
    details: Optional[Dict[str, Any]] = None  # 额外详情


class DataValidator:
    """
    数据验证器

    提供数据质量验证功能，包括负费用检测、缺失诊断检查、日期范围验证等。
    """

    def __init__(self, df: Optional[pd.DataFrame] = None):
        """
        初始化验证器

        Args:
            df: 要验证的 DataFrame
        """
        self.df = df
        self.issues: List[ValidationIssue] = []

    def set_data(self, df: pd.DataFrame) -> None:
        """设置要验证的数据"""
        self.df = df
        self.issues = []

    def validate_negative_fee(self, fee_col: str = "total_fee") -> List[ValidationIssue]:
        """
        检查负数费用

        Args:
            fee_col: 费用列名

        Returns:
            验证问题列表
        """
        if self.df is None:
            return []

        if fee_col not in self.df.columns:
            issue = ValidationIssue(
                issue_type="missing_column",
                severity="error",
                count=0,
                description=f"费用列 '{fee_col}' 不存在于数据中"
            )
            self.issues.append(issue)
            return [issue]

        negative_mask = self.df[fee_col] < 0
        negative_count = negative_mask.sum()

        if negative_count > 0:
            issue = ValidationIssue(
                issue_type="negative_fee",
                severity="error",
                count=int(negative_count),
                description=f"发现 {negative_count} 条负数费用记录",
                affected_rows=self.df[negative_mask].index.tolist()[:100],  # 最多记录100行
                details={
                    "column": fee_col,
                    "min_value": float(self.df[fee_col].min()),
                    "affected_values": self.df.loc[negative_mask, fee_col].head(10).tolist()
                }
            )
            self.issues.append(issue)
            return [issue]

        return []

    def validate_missing_diagnosis(self, diagnosis_col: str = "drg_code") -> List[ValidationIssue]:
        """
        检查缺失诊断

        Args:
            diagnosis_col: 诊断列名

        Returns:
            验证问题列表
        """
        if self.df is None:
            return []

        issues = []

        if diagnosis_col not in self.df.columns:
            issue = ValidationIssue(
                issue_type="missing_column",
                severity="error",
                count=0,
                description=f"诊断列 '{diagnosis_col}' 不存在于数据中"
            )
            self.issues.append(issue)
            issues.append(issue)
            return issues

        # 检查空值
        null_mask = self.df[diagnosis_col].isna()
        null_count = null_mask.sum()

        if null_count > 0:
            issue = ValidationIssue(
                issue_type="missing_diagnosis",
                severity="error",
                count=int(null_count),
                description=f"发现 {null_count} 条缺失诊断的记录",
                affected_rows=self.df[null_mask].index.tolist()[:100]
            )
            self.issues.append(issue)
            issues.append(issue)

        # 检查空字符串
        empty_mask = (self.df[diagnosis_col].astype(str).str.strip() == "")
        empty_count = empty_mask.sum()

        if empty_count > 0:
            issue = ValidationIssue(
                issue_type="empty_diagnosis",
                severity="warning",
                count=int(empty_count),
                description=f"发现 {empty_count} 条空字符串诊断的记录",
                affected_rows=self.df[empty_mask].index.tolist()[:100]
            )
            self.issues.append(issue)
            issues.append(issue)

        return issues

    def validate_date_range(
        self,
        date_col: str = "order_date",
        min_date: Optional[str] = None,
        max_date: Optional[str] = None
    ) -> List[ValidationIssue]:
        """
        检查日期范围

        Args:
            date_col: 日期列名
            min_date: 最小日期（YYYY-MM-DD格式）
            max_date: 最大日期（YYYY-MM-DD格式）

        Returns:
            验证问题列表
        """
        if self.df is None:
            return []

        issues = []

        if date_col not in self.df.columns:
            issue = ValidationIssue(
                issue_type="missing_column",
                severity="error",
                count=0,
                description=f"日期列 '{date_col}' 不存在于数据中"
            )
            self.issues.append(issue)
            issues.append(issue)
            return issues

        # 尝试转换日期
        try:
            dates = pd.to_datetime(self.df[date_col], errors='coerce')
            invalid_mask = dates.isna() & ~self.df[date_col].isna()
            invalid_count = invalid_mask.sum()

            if invalid_count > 0:
                issue = ValidationIssue(
                    issue_type="invalid_date_format",
                    severity="error",
                    count=int(invalid_count),
                    description=f"发现 {invalid_count} 条无效日期格式的记录",
                    affected_rows=self.df[invalid_mask].index.tolist()[:100]
                )
                self.issues.append(issue)
                issues.append(issue)
        except Exception:
            pass

        # 检查最小日期
        if min_date:
            min_dt = pd.to_datetime(min_date)
            before_mask = dates < min_dt
            before_count = before_mask.sum()

            if before_count > 0:
                issue = ValidationIssue(
                    issue_type="date_before_min",
                    severity="warning",
                    count=int(before_count),
                    description=f"发现 {before_count} 条日期早于最小日期 ({min_date}) 的记录",
                    affected_rows=self.df[before_mask].index.tolist()[:100],
                    details={"min_date": min_date}
                )
                self.issues.append(issue)
                issues.append(issue)

        # 检查最大日期
        if max_date:
            max_dt = pd.to_datetime(max_date)
            after_mask = dates > max_dt
            after_count = after_mask.sum()

            if after_count > 0:
                issue = ValidationIssue(
                    issue_type="date_after_max",
                    severity="warning",
                    count=int(after_count),
                    description=f"发现 {after_count} 条日期晚于最大日期 ({max_date}) 的记录",
                    affected_rows=self.df[after_mask].index.tolist()[:100],
                    details={"max_date": max_date}
                )
                self.issues.append(issue)
                issues.append(issue)

        return issues

    def validate_duplicate_records(
        self,
        key_cols: List[str],
        keep: str = "first"
    ) -> List[ValidationIssue]:
        """
        检查重复记录

        Args:
            key_cols: 用作键的列名列表
            keep: 保留策略：'first', 'last', False（标记所有重复）

        Returns:
            验证问题列表
        """
        if self.df is None:
            return []

        issues = []

        missing_cols = [col for col in key_cols if col not in self.df.columns]
        if missing_cols:
            issue = ValidationIssue(
                issue_type="missing_column",
                severity="error",
                count=0,
                description=f"键列 {missing_cols} 不存在于数据中"
            )
            self.issues.append(issue)
            issues.append(issue)
            return issues

        # 检查重复
        dup_mask = self.df.duplicated(subset=key_cols, keep=keep)
        dup_count = dup_mask.sum()

        if dup_count > 0:
            issue = ValidationIssue(
                issue_type="duplicate_records",
                severity="warning",
                count=int(dup_count),
                description=f"发现 {dup_count} 条重复记录（键：{key_cols}）",
                affected_rows=self.df[dup_mask].index.tolist()[:100],
                details={"key_columns": key_cols, "keep": keep}
            )
            self.issues.append(issue)
            issues.append(issue)

        return issues

    def validate_numeric_range(
        self,
        col: str,
        min_val: Optional[float] = None,
        max_val: Optional[float] = None
    ) -> List[ValidationIssue]:
        """
        检查数值范围

        Args:
            col: 列名
            min_val: 最小值
            max_val: 最大值

        Returns:
            验证问题列表
        """
        if self.df is None:
            return []

        issues = []

        if col not in self.df.columns:
            issue = ValidationIssue(
                issue_type="missing_column",
                severity="error",
                count=0,
                description=f"列 '{col}' 不存在于数据中"
            )
            self.issues.append(issue)
            issues.append(issue)
            return issues

        # 检查是否数值类型
        if not pd.api.types.is_numeric_dtype(self.df[col]):
            issue = ValidationIssue(
                issue_type="non_numeric_column",
                severity="error",
                count=0,
                description=f"列 '{col}' 不是数值类型"
            )
            self.issues.append(issue)
            issues.append(issue)
            return issues

        # 检查最小值
        if min_val is not None:
            below_mask = self.df[col] < min_val
            below_count = below_mask.sum()

            if below_count > 0:
                issue = ValidationIssue(
                    issue_type="value_below_min",
                    severity="warning",
                    count=int(below_count),
                    description=f"发现 {below_count} 条低于最小值 ({min_val}) 的记录",
                    affected_rows=self.df[below_mask].index.tolist()[:100],
                    details={"min_value": min_val, "column": col}
                )
                self.issues.append(issue)
                issues.append(issue)

        # 检查最大值
        if max_val is not None:
            above_mask = self.df[col] > max_val
            above_count = above_mask.sum()

            if above_count > 0:
                issue = ValidationIssue(
                    issue_type="value_above_max",
                    severity="warning",
                    count=int(above_count),
                    description=f"发现 {above_count} 条超过最大值 ({max_val}) 的记录",
                    affected_rows=self.df[above_mask].index.tolist()[:100],
                    details={"max_value": max_val, "column": col}
                )
                self.issues.append(issue)
                issues.append(issue)

        return issues

    def validate_all(self) -> List[ValidationIssue]:
        """
        运行所有验证检查

        Returns:
            所有验证问题列表
        """
        self.issues = []

        self.validate_negative_fee()
        self.validate_missing_diagnosis()
        self.validate_date_range()

        return self.issues

    def get_issue_summary(self) -> Dict[str, Any]:
        """
        获取验证问题摘要

        Returns:
            包含问题统计的字典
        """
        error_count = sum(1 for i in self.issues if i.severity == "error")
        warning_count = sum(1 for i in self.issues if i.severity == "warning")
        info_count = sum(1 for i in self.issues if i.severity == "info")

        total_affected = sum(i.count for i in self.issues)

        return {
            "total_issues": len(self.issues),
            "errors": error_count,
            "warnings": warning_count,
            "info": info_count,
            "total_affected_records": total_affected,
            "issues": [
                {
                    "type": i.issue_type,
                    "severity": i.severity,
                    "count": i.count,
                    "description": i.description
                }
                for i in self.issues
            ]
        }

    def generate_report(self) -> str:
        """
        生成数据质量报告

        Returns:
            格式化的报告字符串
        """
        summary = self.get_issue_summary()

        lines = [
            "=" * 60,
            "数据质量验证报告",
            "=" * 60,
            "",
            f"总问题数: {summary['total_issues']}",
            f"  - 错误: {summary['errors']}",
            f"  - 警告: {summary['warnings']}",
            f"  - 提示: {summary['info']}",
            f"受影响记录总数: {summary['total_affected_records']}",
            "",
            "-" * 60,
            "问题详情:",
            "-" * 60,
        ]

        for i, issue in enumerate(self.issues, 1):
            lines.append("")
            lines.append(f"[{i}] {issue.issue_type} ({issue.severity})")
            lines.append(f"    描述: {issue.description}")
            lines.append(f"    影响记录数: {issue.count}")

        lines.append("")
        lines.append("=" * 60)

        return "\n".join(lines)


def validate_negative_fee(df: pd.DataFrame, fee_col: str = "total_fee") -> Tuple[bool, List[int]]:
    """
    快捷函数：检查负数费用

    Args:
        df: DataFrame
        fee_col: 费用列名

    Returns:
        (是否有问题, 受影响行索引列表)
    """
    validator = DataValidator(df)
    issues = validator.validate_negative_fee(fee_col)
    if issues:
        return True, issues[0].affected_rows or []
    return False, []


def validate_missing_diagnosis(df: pd.DataFrame, diagnosis_col: str = "drg_code") -> Tuple[bool, List[int]]:
    """
    快捷函数：检查缺失诊断

    Args:
        df: DataFrame
        diagnosis_col: 诊断列名

    Returns:
        (是否有问题, 受影响行索引列表)
    """
    validator = DataValidator(df)
    issues = validator.validate_missing_diagnosis(diagnosis_col)
    if issues:
        return True, issues[0].affected_rows or []
    return False, []


def validate_date_range(
    df: pd.DataFrame,
    date_col: str = "order_date",
    min_date: Optional[str] = None,
    max_date: Optional[str] = None
) -> Tuple[bool, List[int]]:
    """
    快捷函数：检查日期范围

    Args:
        df: DataFrame
        date_col: 日期列名
        min_date: 最小日期
        max_date: 最大日期

    Returns:
        (是否有问题, 受影响行索引列表)
    """
    validator = DataValidator(df)
    issues = validator.validate_date_range(date_col, min_date, max_date)
    if issues:
        return True, issues[0].affected_rows or []
    return False, []


# 导出所有公开类和函数
__all__ = [
    "DataValidator",
    "ValidationIssue",
    "validate_negative_fee",
    "validate_missing_diagnosis",
    "validate_date_range",
]