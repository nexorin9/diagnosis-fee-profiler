"""
报告导出模块 - 支持导出Excel、CSV格式的异常诊断组清单和科室对比表
"""

import pandas as pd
import os
from typing import Optional, Dict
from datetime import datetime


class ReportExporterError(Exception):
    """报告导出错误"""

    pass


class ReportExporter:
    """
    报告导出器

    支持导出：
    - 异常诊断组清单（Excel）
    - 科室对比表（Excel）
    - 医生对比表（Excel）
    - 汇总数据（CSV）
    """

    def __init__(self, output_dir: str = "output"):
        """
        初始化报告导出器

        Args:
            output_dir: 输出目录路径
        """
        self.output_dir = output_dir
        self._ensure_output_dir()

    def _ensure_output_dir(self) -> None:
        """确保输出目录存在"""
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

    def _get_timestamp(self) -> str:
        """获取当前时间戳字符串"""
        return datetime.now().strftime("%Y%m%d_%H%M%S")

    def export_anomaly_list(self, anomaly_data: pd.DataFrame, filename: Optional[str] = None) -> str:
        """
        导出异常诊断组清单为Excel

        Args:
            anomaly_data: 异常诊断组数据
            filename: 可选的文件名，默认自动生成

        Returns:
            导出文件的完整路径
        """
        if anomaly_data is None or anomaly_data.empty:
            raise ReportExporterError("没有可导出的异常数据")

        if filename is None:
            timestamp = self._get_timestamp()
            filename = f"anomaly_list_{timestamp}.xlsx"

        filepath = os.path.join(self.output_dir, filename)

        try:
            with pd.ExcelWriter(filepath, engine="openpyxl") as writer:
                # 主异常清单
                anomaly_data.to_excel(writer, sheet_name="异常诊断组清单", index=False)

                # 统计摘要
                summary_data = self._create_anomaly_summary(anomaly_data)
                summary_data.to_excel(writer, sheet_name="统计摘要", index=False)

            return filepath
        except Exception as e:
            raise ReportExporterError(f"导出Excel失败: {str(e)}")

    def _create_anomaly_summary(self, anomaly_data: pd.DataFrame) -> pd.DataFrame:
        """创建异常数据统计摘要"""
        if anomaly_data.empty:
            return pd.DataFrame()

        # 检查是否有高费用/低费用标记
        has_high_cost = "is_high_cost" in anomaly_data.columns
        has_low_cost = "is_low_cost" in anomaly_data.columns
        has_direction = "direction" in anomaly_data.columns

        high_count = 0
        low_count = 0
        if has_high_cost:
            high_count = len(anomaly_data[anomaly_data["is_high_cost"]])
        elif has_direction:
            high_count = len(anomaly_data[anomaly_data["direction"] == "high"])

        if has_low_cost:
            low_count = len(anomaly_data[anomaly_data["is_low_cost"]])
        elif has_direction:
            low_count = len(anomaly_data[anomaly_data["direction"] == "low"])

        # 检查是否有费用列用于计算
        has_avg_fee = "avg_fee" in anomaly_data.columns
        has_actual_value = "actual_value" in anomaly_data.columns

        # 确定诊断组列名
        drg_col = None
        for col in ["drg_code", "normalized_code"]:
            if col in anomaly_data.columns:
                drg_col = col
                break

        avg_fee_str = "N/A"
        if has_avg_fee and len(anomaly_data) > 0:
            avg_fee_str = f"{anomaly_data['avg_fee'].mean():.2f}"
        elif has_actual_value and len(anomaly_data) > 0:
            avg_fee_str = f"{anomaly_data['actual_value'].mean():.2f}"

        max_fee_code = "N/A"
        min_fee_code = "N/A"
        if drg_col:
            if has_avg_fee and len(anomaly_data) > 0:
                max_fee_code = anomaly_data.loc[anomaly_data["avg_fee"].idxmax()][drg_col]
                min_fee_code = anomaly_data.loc[anomaly_data["avg_fee"].idxmin()][drg_col]
            elif has_actual_value and len(anomaly_data) > 0:
                max_fee_code = anomaly_data.loc[anomaly_data["actual_value"].idxmax()][drg_col]
                min_fee_code = anomaly_data.loc[anomaly_data["actual_value"].idxmin()][drg_col]

        summary = {
            "指标": [
                "异常诊断组总数",
                "高费用异常数",
                "低费用异常数",
                "平均费用",
                "费用最高诊断组",
                "费用最低诊断组",
            ],
            "值": [
                len(anomaly_data),
                high_count,
                low_count,
                avg_fee_str,
                max_fee_code,
                min_fee_code,
            ],
        }
        return pd.DataFrame(summary)

    def export_dept_comparison(self, dept_data: pd.DataFrame, filename: Optional[str] = None) -> str:
        """
        导出科室对比表为Excel

        Args:
            dept_data: 科室对比数据
            filename: 可选的文件名

        Returns:
            导出文件的完整路径
        """
        if dept_data is None or dept_data.empty:
            raise ReportExporterError("没有可导出的科室数据")

        if filename is None:
            timestamp = self._get_timestamp()
            filename = f"dept_comparison_{timestamp}.xlsx"

        filepath = os.path.join(self.output_dir, filename)

        try:
            with pd.ExcelWriter(filepath, engine="openpyxl") as writer:
                # 科室对比明细
                dept_data.to_excel(writer, sheet_name="科室对比明细", index=False)

                # 按费用排序
                if "avg_fee" in dept_data.columns:
                    sorted_data = dept_data.sort_values("avg_fee", ascending=False)
                    sorted_data.to_excel(writer, sheet_name="按费用排序", index=False)

                # 高费用科室
                if "is_high_cost" in dept_data.columns:
                    high_cost_depts = dept_data[dept_data["is_high_cost"]]
                    if not high_cost_depts.empty:
                        high_cost_depts.to_excel(writer, sheet_name="高费用科室", index=False)

            return filepath
        except Exception as e:
            raise ReportExporterError(f"导出科室对比Excel失败: {str(e)}")

    def export_doctor_comparison(self, doctor_data: pd.DataFrame, filename: Optional[str] = None) -> str:
        """
        导出医生对比表为Excel

        Args:
            doctor_data: 医生对比数据
            filename: 可选的文件名

        Returns:
            导出文件的完整路径
        """
        if doctor_data is None or doctor_data.empty:
            raise ReportExporterError("没有可导出的医生数据")

        if filename is None:
            timestamp = self._get_timestamp()
            filename = f"doctor_comparison_{timestamp}.xlsx"

        filepath = os.path.join(self.output_dir, filename)

        try:
            with pd.ExcelWriter(filepath, engine="openpyxl") as writer:
                # 医生对比明细
                doctor_data.to_excel(writer, sheet_name="医生对比明细", index=False)

                # 高费用医生
                if "is_high_cost" in doctor_data.columns:
                    high_cost_doctors = doctor_data[doctor_data["is_high_cost"]]
                    if not high_cost_doctors.empty:
                        high_cost_doctors.to_excel(writer, sheet_name="高费用医生", index=False)

                # 低费用医生
                if "is_low_cost" in doctor_data.columns:
                    low_cost_doctors = doctor_data[doctor_data["is_low_cost"]]
                    if not low_cost_doctors.empty:
                        low_cost_doctors.to_excel(writer, sheet_name="低费用医生", index=False)

            return filepath
        except Exception as e:
            raise ReportExporterError(f"导出医生对比Excel失败: {str(e)}")

    def export_summary_csv(self, data: pd.DataFrame, filename: Optional[str] = None) -> str:
        """
        导出汇总数据为CSV

        Args:
            data: 要导出的数据
            filename: 可选的文件名

        Returns:
            导出文件的完整路径
        """
        if data is None or data.empty:
            raise ReportExporterError("没有可导出的数据")

        if filename is None:
            timestamp = self._get_timestamp()
            filename = f"summary_{timestamp}.csv"

        filepath = os.path.join(self.output_dir, filename)

        try:
            data.to_csv(filepath, index=False, encoding="utf-8-sig")
            return filepath
        except Exception as e:
            raise ReportExporterError(f"导出CSV失败: {str(e)}")

    def export_full_report(
        self,
        anomaly_data: Optional[pd.DataFrame] = None,
        dept_data: Optional[pd.DataFrame] = None,
        doctor_data: Optional[pd.DataFrame] = None,
        base_filename: Optional[str] = None,
    ) -> Dict[str, str]:
        """
        导出完整分析报告（多个Sheet的Excel）

        Args:
            anomaly_data: 异常诊断组数据
            dept_data: 科室对比数据
            doctor_data: 医生对比数据
            base_filename: 基础文件名

        Returns:
            导出文件路径字典
        """
        if base_filename is None:
            base_filename = f"full_report_{self._get_timestamp()}"

        result = {}

        if anomaly_data is not None and not anomaly_data.empty:
            try:
                filepath = self.export_anomaly_list(anomaly_data)
                result["anomaly"] = filepath
            except ReportExporterError:
                pass

        if dept_data is not None and not dept_data.empty:
            try:
                filepath = self.export_dept_comparison(dept_data)
                result["dept"] = filepath
            except ReportExporterError:
                pass

        if doctor_data is not None and not doctor_data.empty:
            try:
                filepath = self.export_doctor_comparison(doctor_data)
                result["doctor"] = filepath
            except ReportExporterError:
                pass

        return result

    def export_comparison_matrix(
        self,
        data: pd.DataFrame,
        row_key: str,
        col_key: str,
        value_key: str,
        filename: Optional[str] = None,
    ) -> str:
        """
        导出对比矩阵（透视表）

        Args:
            data: 源数据
            row_key: 行分组键
            col_key: 列分组键
            value_key: 值键
            filename: 可选的文件名

        Returns:
            导出文件路径
        """
        if data is None or data.empty:
            raise ReportExporterError("没有可导出的数据")

        if row_key not in data.columns or col_key not in data.columns or value_key not in data.columns:
            raise ReportExporterError(f"数据中缺少必需的列: {row_key}, {col_key}, {value_key}")

        # 创建透视表
        pivot = data.pivot_table(index=row_key, columns=col_key, values=value_key, aggfunc="mean")

        if filename is None:
            timestamp = self._get_timestamp()
            filename = f"matrix_{timestamp}.xlsx"

        filepath = os.path.join(self.output_dir, filename)

        try:
            pivot.to_excel(filepath)
            return filepath
        except Exception as e:
            raise ReportExporterError(f"导出矩阵失败: {str(e)}")


def create_reporter(output_dir: str = "output") -> ReportExporter:
    """
    工厂函数：创建报告导出器

    Args:
        output_dir: 输出目录

    Returns:
        配置好的报告导出器实例
    """
    return ReportExporter(output_dir)
