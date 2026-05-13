"""
Web服务API - 使用FastAPI提供REST API接口，支持远程调用分析
"""

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional
from pathlib import Path
from datetime import datetime
import pandas as pd

# 导入核心模块
from .data_loader import MedicalOrderLoader, DataLoadError
from .diagnosis_grouper import DiagnosisGrouper, DiagnosisGroupingError
from .fee_calculator import FeeCalculator, FeeCalculatorError
from .anomaly_detector import AnomalyDetector, AnomalyDetectorError

# 初始化FastAPI应用
app = FastAPI(
    title="诊断费用画像比对器 API",
    description="按DRG/DIP主诊断分组，对比同诊断下不同科室/医生的检查检验费用，发现系统性偏高案例",
    version="1.0.0",
)

# 配置CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class APIError(Exception):
    """API操作错误"""

    pass


def init_logging():
    """初始化API日志"""
    import logging

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    return logging.getLogger(__name__)


logger = init_logging()


class AnalysisRequest:
    """分析请求数据模型"""

    def __init__(
        self,
        data_file: str,
        zscore_threshold: float = 2.0,
        iqr_multiplier: float = 1.5,
        percentile_threshold: float = 90.0,
        min_samples: int = 5,
        output_dir: str = "output",
    ):
        self.data_file = data_file
        self.zscore_threshold = zscore_threshold
        self.iqr_multiplier = iqr_multiplier
        self.percentile_threshold = percentile_threshold
        self.min_samples = min_samples
        self.output_dir = output_dir


class AnalysisResponse:
    """分析响应数据模型"""

    def __init__(
        self,
        success: bool,
        message: str,
        anomaly_count: int = 0,
        summary_file: Optional[str] = None,
        anomaly_file: Optional[str] = None,
        error: Optional[str] = None,
    ):
        self.success = success
        self.message = message
        self.anomaly_count = anomaly_count
        self.summary_file = summary_file
        self.anomaly_file = anomaly_file
        self.error = error

    def to_dict(self):
        return {
            "success": self.success,
            "message": self.message,
            "anomaly_count": self.anomaly_count,
            "summary_file": self.summary_file,
            "anomaly_file": self.anomaly_file,
            "error": self.error,
        }


@app.get("/")
async def root():
    """API根路径，返回服务状态"""
    return {
        "service": "诊断费用画像比对器 API",
        "version": "1.0.0",
        "status": "running",
        "timestamp": datetime.now().isoformat(),
    }


@app.get("/health")
async def health_check():
    """健康检查端点"""
    return {"status": "healthy"}


@app.post("/analyze")
async def analyze(
    data_file: str = Query(..., description="医嘱数据文件路径"),
    zscore_threshold: float = Query(2.0, description="Z-score阈值", ge=0.1, le=5.0),
    iqr_multiplier: float = Query(1.5, description="IQR倍数", ge=0.1, le=5.0),
    percentile_threshold: float = Query(90.0, description="百分位阈值", ge=50.0, le=99.9),
    min_samples: int = Query(5, description="每个诊断组最小样本数", ge=1, le=100),
):
    """
    执行费用异常分析

    Args:
        data_file: 医嘱数据文件路径（CSV/Excel）
        zscore_threshold: Z-score阈值，检测费用偏离均值的标准差倍数
        iqr_multiplier: IQR倍数，检测费用超过Q3+N*IQR的程度
        percentile_threshold: 百分位阈值，检测费用超过N百分位
        min_samples: 每个诊断组最小样本数，少于此数量则跳过

    Returns:
        JSON响应，包含分析结果文件路径
    """
    logger.info(f"收到分析请求: data_file={data_file}")

    try:
        # 参数校验
        if not Path(data_file).exists():
            raise APIError(f"数据文件不存在: {data_file}")

        # 加载数据
        logger.debug("加载数据...")
        loader = MedicalOrderLoader(data_file)
        df = loader.load()
        logger.info(f"数据加载成功: {len(df)} 条记录")

        # 诊断分组
        logger.debug("执行诊断分组...")
        grouper = DiagnosisGrouper(df)
        grouped_df = grouper.group_by_diagnosis()
        logger.info("诊断分组完成")

        # 费用计算
        logger.debug("计算费用统计...")
        calculator = FeeCalculator(df)
        fee_stats = calculator.calculate_fee_stats(grouped_df)
        logger.info(f"费用统计完成: {len(fee_stats)} 个诊断组")

        # 异常检测
        logger.debug("执行异常检测...")
        detector = AnomalyDetector(
            df,
            zscore_threshold=zscore_threshold,
            iqr_multiplier=iqr_multiplier,
            percentile_threshold=percentile_threshold,
        )
        anomalies = detector.detect_all(df, group_by="drg_code", fee_col="total_fee", min_samples=min_samples)
        logger.info(f"异常检测完成: 发现 {len(anomalies)} 个异常案例")

        # 生成摘要
        summary = detector.get_anomaly_summary(df, group_by="drg_code", fee_col="total_fee", min_samples=min_samples)

        # 保存结果
        output_dir = Path("output")
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        anomaly_file = str(output_dir / f"anomaly_list_{timestamp}.csv")
        summary_file = str(output_dir / f"anomaly_summary_{timestamp}.csv")

        anomalies.to_csv(anomaly_file, index=False, encoding="utf-8-sig")
        summary.to_csv(summary_file, index=False, encoding="utf-8-sig")

        logger.info(f"分析结果已保存: {summary_file}")

        return JSONResponse(
            content={
                "success": True,
                "message": "分析完成",
                "anomaly_count": len(anomalies),
                "summary_file": summary_file,
                "anomaly_file": anomaly_file,
                "total_records": len(df),
                "total_drg_groups": len(fee_stats),
            }
        )

    except DataLoadError as e:
        logger.error(f"数据加载失败: {e}")
        raise HTTPException(status_code=400, detail=f"数据加载失败: {str(e)}")
    except DiagnosisGroupingError as e:
        logger.error(f"诊断分组失败: {e}")
        raise HTTPException(status_code=400, detail=f"诊断分组失败: {str(e)}")
    except FeeCalculatorError as e:
        logger.error(f"费用计算失败: {e}")
        raise HTTPException(status_code=400, detail=f"费用计算失败: {str(e)}")
    except AnomalyDetectorError as e:
        logger.error(f"异常检测失败: {e}")
        raise HTTPException(status_code=400, detail=f"异常检测失败: {str(e)}")
    except APIError as e:
        logger.error(f"API错误: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"未知错误: {e}")
        raise HTTPException(status_code=500, detail=f"服务器内部错误: {str(e)}")


@app.post("/report")
async def generate_report(
    summary_file: str = Query(..., description="异常摘要文件路径"),
    format: str = Query("json", description="输出格式: json, csv, excel"),
):
    """
    生成分析报告

    Args:
        summary_file: 异常摘要文件路径
        format: 输出格式

    Returns:
        报告数据或文件下载链接
    """
    logger.info(f"收到报告生成请求: summary_file={summary_file}")

    try:
        if not Path(summary_file).exists():
            raise APIError(f"摘要文件不存在: {summary_file}")

        df = pd.read_csv(summary_file)

        if format == "json":
            return JSONResponse(
                content={
                    "success": True,
                    "report_data": df.to_dict(orient="records"),
                    "total_count": len(df),
                }
            )
        elif format == "csv":
            return FileResponse(
                path=summary_file,
                filename=f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                media_type="text/csv",
            )
        else:
            raise APIError(f"不支持的格式: {format}")

    except Exception as e:
        logger.error(f"报告生成失败: {e}")
        raise HTTPException(status_code=500, detail=f"报告生成失败: {str(e)}")


@app.get("/stats")
async def get_statistics(data_file: str = Query(..., description="医嘱数据文件路径")):
    """
    获取数据统计信息

    Args:
        data_file: 医嘱数据文件路径

    Returns:
        数据统计信息
    """
    logger.info(f"收到统计请求: data_file={data_file}")

    try:
        if not Path(data_file).exists():
            raise APIError(f"数据文件不存在: {data_file}")

        loader = MedicalOrderLoader(data_file)
        df = loader.load()

        grouper = DiagnosisGrouper(df)
        grouped_df = grouper.group_by_diagnosis()

        calculator = FeeCalculator(df)
        fee_stats = calculator.calculate_fee_stats(grouped_df)

        return JSONResponse(
            content={
                "success": True,
                "total_records": len(df),
                "total_depts": df["dept_code"].nunique() if "dept_code" in df.columns else 0,
                "total_doctors": df["doctor_id"].nunique() if "doctor_id" in df.columns else 0,
                "total_drg_groups": len(fee_stats),
                "total_fee": float(df["total_fee"].sum()) if "total_fee" in df.columns else 0.0,
                "avg_fee": float(df["total_fee"].mean()) if "total_fee" in df.columns else 0.0,
            }
        )

    except Exception as e:
        logger.error(f"统计请求失败: {e}")
        raise HTTPException(status_code=500, detail=f"统计请求失败: {str(e)}")


@app.get("/drg-list")
async def get_drg_list(data_file: str = Query(..., description="医嘱数据文件路径")):
    """
    获取DRG分组列表

    Args:
        data_file: 医嘱数据文件路径

    Returns:
        DRG分组列表
    """
    logger.info(f"收到DRG列表请求: data_file={data_file}")

    try:
        if not Path(data_file).exists():
            raise APIError(f"数据文件不存在: {data_file}")

        loader = MedicalOrderLoader(data_file)
        df = loader.load()

        drg_list = (
            df.groupby(["drg_code", "drg_name"])
            .agg({"patient_id": "count", "total_fee": ["sum", "mean"]})
            .reset_index()
        )

        drg_list.columns = [
            "drg_code",
            "drg_name",
            "patient_count",
            "total_fee",
            "avg_fee",
        ]

        return JSONResponse(
            content={
                "success": True,
                "drg_list": drg_list.to_dict(orient="records"),
                "total_count": len(drg_list),
            }
        )

    except Exception as e:
        logger.error(f"DRG列表请求失败: {e}")
        raise HTTPException(status_code=500, detail=f"DRG列表请求失败: {str(e)}")


@app.get("/dept-comparison")
async def get_dept_comparison(
    data_file: str = Query(..., description="医嘱数据文件路径"),
    drg_code: Optional[str] = Query(None, description="DRG编码，筛选特定诊断组"),
):
    """
    获取科室费用对比数据

    Args:
        data_file: 医嘱数据文件路径
        drg_code: 可选的DRG编码，用于筛选特定诊断组

    Returns:
        科室费用对比数据
    """
    logger.info(f"收到科室对比请求: data_file={data_file}, drg_code={drg_code}")

    try:
        if not Path(data_file).exists():
            raise APIError(f"数据文件不存在: {data_file}")

        loader = MedicalOrderLoader(data_file)
        df = loader.load()

        if drg_code:
            df = df[df["drg_code"] == drg_code]

        dept_stats = (
            df.groupby(["dept_code", "dept_name"])
            .agg({"patient_id": "count", "total_fee": ["sum", "mean", "std"]})
            .reset_index()
        )

        dept_stats.columns = [
            "dept_code",
            "dept_name",
            "patient_count",
            "total_fee",
            "avg_fee",
            "fee_std",
        ]

        return JSONResponse(
            content={
                "success": True,
                "dept_comparison": dept_stats.to_dict(orient="records"),
                "total_count": len(dept_stats),
            }
        )

    except Exception as e:
        logger.error(f"科室对比请求失败: {e}")
        raise HTTPException(status_code=500, detail=f"科室对比请求失败: {str(e)}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
