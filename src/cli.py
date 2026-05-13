"""
CLI工具核心 - 使用rich库实现交互式CLI工具，支持数据加载、分析、结果展示
"""

import argparse
import sys
from pathlib import Path
import pandas as pd

# rich库导入用于彩色输出
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn

# 导入核心模块
from .data_loader import (
    MedicalOrderLoader,
    DiagnosisLoader,
    DataLoadError,
    DataSchemaError,
)
from .diagnosis_grouper import DiagnosisGrouper, DiagnosisGroupingError
from .fee_calculator import FeeCalculator, FeeCalculatorError
from .anomaly_detector import AnomalyDetector, AnomalyDetectorError
from .logging_config import setup_logging, get_logger, load_logging_config

# 初始化日志
_config = load_logging_config()
_logger = setup_logging(
    level=_config.get("level", "INFO"),
    log_file=_config.get("log_file") if _config.get("file_enabled") else None,
)

# 初始化Rich Console用于彩色输出
console = Console()


class CLIError(Exception):
    """CLI操作错误"""

    pass


class ParameterValidationError(CLIError):
    """参数校验错误"""

    pass


def validate_threshold_value(name: str, value: float, min_val: float, max_val: float) -> None:
    """
    校验阈值参数是否在有效范围内

    Args:
        name: 参数名称
        value: 参数值
        min_val: 最小值
        max_val: 最大值

    Raises:
        ParameterValidationError: 参数值无效
    """
    if value < min_val or value > max_val:
        raise ParameterValidationError(f"{name} 值必须介于 {min_val} 和 {max_val} 之间，当前值: {value}")


def validate_file_path(path: str, must_exist: bool = True, for_writing: bool = False) -> None:
    """
    校验文件路径是否有效

    Args:
        path: 文件路径
        must_exist: 文件是否必须存在
        for_writing: 是否为写入操作

    Raises:
        ParameterValidationError: 路径无效
    """
    if not path:
        raise ParameterValidationError("文件路径不能为空")

    p = Path(path)

    if must_exist and not p.exists():
        raise CLIError(f"文件不存在: {path}")

    if for_writing:
        parent = p.parent
        if not parent.exists():
            raise CLIError(f"输出目录不存在: {parent}")
        if p.exists() and not p.is_file():
            raise CLIError(f"路径不是文件: {path}")


def setup_cli_parser() -> argparse.ArgumentParser:
    """
    创建CLI参数解析器

    Returns:
        配置好的ArgumentParser
    """
    parser = argparse.ArgumentParser(
        prog="diagnosis-fee-profiler",
        description="""诊断费用画像比对器 - 按DRG/DIP主诊断分组，
        对比同诊断下不同科室/医生的检查检验费用，
        发现系统性偏高案例，输出异常诊断组清单供科主任核查。

        示例用法:
          %(prog)s load --orders data/orders.csv --diagnosis data/diagnosis.csv
          %(prog)s analyze --input data/orders.csv --output-dir output
          %(prog)s visualize --input output/anomaly_summary.csv --format html
          %(prog)s export --input output/anomaly_summary.csv --output report.xlsx --type anomaly""",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
问题排查:
  - 数据加载失败: 请确认文件路径正确且格式为CSV/Excel
  - 异常检测无结果: 请确认数据量足够（建议至少10条记录/诊断组）
  - 可视化失败: 请确认输出目录存在且有写入权限
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="可用命令（必需）")

    # load 命令
    load_parser = subparsers.add_parser(
        "load",
        help="加载医嘱和诊断数据到内存",
        description="加载医嘱和诊断数据文件，进行基本的数据验证",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s --orders data/sample_orders.csv --diagnosis data/sample_diagnosis.csv

返回:
  加载成功后会显示各数据集的记录数
        """,
    )
    load_parser.add_argument("--orders", "-o", required=True, help="医嘱数据文件路径 (CSV/Excel)，必需字段")
    load_parser.add_argument(
        "--diagnosis",
        "-d",
        required=True,
        help="诊断数据文件路径 (CSV/Excel)，必需字段",
    )
    load_parser.add_argument("--fee-summary", "-f", help="费用汇总数据文件路径 (CSV/Excel)，可选")

    # analyze 命令
    analyze_parser = subparsers.add_parser(
        "analyze",
        help="执行费用异常分析",
        description="对医嘱数据进行诊断分组，计算费用统计量，检测异常案例",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s --input data/sample_orders.csv --output-dir output --zscore-threshold 2.0

异常检测方法:
  - Z-score: 费用偏离均值超过 N 个标准差 (默认 2.0)
  - IQR: 费用超过 Q3 + N*IQR (默认 1.5 倍)
  - 百分位: 费用超过 N 百分位 (默认 90)

输出文件:
  - anomaly_list_YYYYMMDD_HHMMSS.csv: 异常明细清单
  - anomaly_summary_YYYYMMDD_HHMMSS.csv: 按诊断组汇总的异常统计
        """,
    )
    analyze_parser.add_argument("--input", "-i", required=True, help="医嘱数据文件路径 (CSV/Excel)")
    analyze_parser.add_argument("--output-dir", "-o", default="output", help="输出目录 (默认: output)")
    analyze_parser.add_argument(
        "--zscore-threshold",
        "-z",
        type=float,
        default=2.0,
        help="Z-score阈值，检测费用偏离均值的标准差倍数 (默认: 2.0，范围: 0.1-5.0)",
    )
    analyze_parser.add_argument(
        "--iqr-multiplier",
        "-q",
        type=float,
        default=1.5,
        help="IQR倍数，检测费用超过Q3+N*IQR的程度 (默认: 1.5，范围: 0.1-5.0)",
    )
    analyze_parser.add_argument(
        "--percentile-threshold",
        "-p",
        type=float,
        default=90.0,
        help="百分位阈值，检测费用超过N百分位 (默认: 90.0，范围: 50.0-99.9)",
    )
    analyze_parser.add_argument(
        "--min-samples",
        "-m",
        type=int,
        default=5,
        help="每个诊断组最小样本数，少于此数量则跳过 (默认: 5，范围: 1-100)",
    )

    # visualize 命令
    viz_parser = subparsers.add_parser(
        "visualize",
        help="生成可视化报表",
        description="根据分析结果生成HTML或PNG格式的可视化报表",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s --input output/anomaly_summary.csv --format html
  %(prog)s --input output/anomaly_summary.csv --format both

输出文件:
  - report_YYYYMMDD_HHMMSS.html: HTML交互式报表
  - fee_distribution_YYYYMMDD_HHMMSS.png: 费用分布直方图
  - boxplot_YYYYMMDD_HHMMSS.png: 按诊断组分组的箱线图
        """,
    )
    viz_parser.add_argument("--input", "-i", required=True, help="分析结果文件路径 (CSV)")
    viz_parser.add_argument("--output-dir", "-o", default="output", help="输出目录 (默认: output)")
    viz_parser.add_argument(
        "--format",
        "-f",
        choices=["html", "png", "both"],
        default="html",
        help="输出格式: html(默认), png, both",
    )

    # export 命令
    export_parser = subparsers.add_parser(
        "export",
        help="导出分析结果为Excel或CSV",
        description="将分析结果导出为指定格式，便于进一步查看或分享",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s --input output/anomaly_summary.csv --output report.xlsx --type anomaly
  %(prog)s --input output/anomaly_summary.csv --output dept_report.csv --type dept --format csv

导出类型:
  - anomaly: 异常诊断组清单
  - dept: 科室费用对比表
  - doctor: 医生费用对比表
  - all: 导出所有类型（生成三个文件）
        """,
    )
    export_parser.add_argument("--input", "-i", required=True, help="分析结果文件路径 (CSV)")
    export_parser.add_argument("--output", "-o", required=True, help="输出文件路径")
    export_parser.add_argument(
        "--format",
        "-f",
        choices=["excel", "csv"],
        default="excel",
        help="输出格式: excel(默认), csv",
    )
    export_parser.add_argument(
        "--type",
        "-t",
        choices=["anomaly", "dept", "doctor", "all"],
        default="all",
        help="导出类型: anomaly(异常清单), dept(科室对比), doctor(医生对比), all(全部)",
    )

    # trend 命令
    trend_parser = subparsers.add_parser(
        "trend",
        help="执行费用趋势分析",
        description="按月度/季度分析费用变化趋势，发现持续异常科室",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s --input data/sample_orders.csv --output-dir output --period monthly
  %(prog)s --input data/sample_orders.csv --output-dir output --period quarterly --min-cases 5

周期选项:
  - monthly: 按月分析（默认）
  - quarterly: 按季度分析

输出文件:
  - trend_summary_YYYYMMDD_HHMMSS.csv: 趋势统计摘要
  - sustained_anomalies_YYYYMMDD_HHMMSS.csv: 持续异常清单
        """,
    )
    trend_parser.add_argument("--input", "-i", required=True, help="医嘱数据文件路径 (CSV/Excel)")
    trend_parser.add_argument("--output-dir", "-o", default="output", help="输出目录 (默认: output)")
    trend_parser.add_argument(
        "--period",
        "-p",
        choices=["monthly", "quarterly"],
        default="monthly",
        help="分析周期: monthly(默认) 或 quarterly",
    )
    trend_parser.add_argument("--min-cases", "-m", type=int, default=3, help="每月/每季度最小样本数 (默认: 3)")

    # interactive 命令
    subparsers.add_parser(
        "interactive",
        help="进入交互式查询模式",
        description="启动交互式命令行界面，支持动态筛选和查询数据",
        epilog="""
可用查询命令:
  dept <科室代码>   - 按科室筛选记录
  drg <诊断组代码>   - 按诊断组筛选记录
  date <开始> <结束> - 按日期范围筛选
  stats              - 显示诊断组统计摘要
  q / quit           - 退出交互模式
        """,
    )

    return parser


def load_data_command(args) -> dict:
    """
    执行数据加载命令

    Args:
        args: 解析后的命令行参数

    Returns:
        加载结果字典

    Raises:
        CLIError: 文件不存在或数据加载失败
    """
    logger = get_logger()
    logger.info("开始加载数据...")
    logger.debug(f"  医嘱数据: {args.orders}")
    logger.debug(f"  诊断数据: {args.diagnosis}")

    # 参数校验
    try:
        validate_file_path(args.orders, must_exist=True)
        validate_file_path(args.diagnosis, must_exist=True)
        if hasattr(args, "fee_summary") and args.fee_summary:
            validate_file_path(args.fee_summary, must_exist=True)
    except (CLIError, ParameterValidationError) as e:
        logger.error(f"参数校验失败: {e}")
        console.print(f"[bold red][ERROR][/bold red] 参数校验失败: {e}")
        sys.exit(1)

    result = {}

    try:
        # 加载医嘱数据
        logger.debug("加载医嘱数据...")
        order_loader = MedicalOrderLoader(args.orders)
        orders_df = order_loader.load()
        result["orders"] = orders_df
        logger.info(f"医嘱数据加载成功: {len(orders_df)} 条记录")
        print(f"  医嘱数据加载成功: {len(orders_df)} 条记录")

        # 加载诊断数据
        logger.debug("加载诊断数据...")
        diag_loader = DiagnosisLoader(args.diagnosis)
        diagnosis_df = diag_loader.load()
        result["diagnosis"] = diagnosis_df
        logger.info(f"诊断数据加载成功: {len(diagnosis_df)} 条记录")
        print(f"  诊断数据加载成功: {len(diagnosis_df)} 条记录")

        # 加载费用汇总（可选）
        if hasattr(args, "fee_summary") and args.fee_summary:
            logger.debug("加载费用汇总数据...")
            from .data_loader import FeeSummaryLoader

            fee_loader = FeeSummaryLoader(args.fee_summary)
            fee_df = fee_loader.load()
            result["fee_summary"] = fee_df
            logger.info(f"费用汇总数据加载成功: {len(fee_df)} 条记录")
            print(f"  费用汇总数据加载成功: {len(fee_df)} 条记录")

        logger.info("数据加载完成!")
        print("[LOAD] 数据加载完成!")
        return result

    except DataLoadError as e:
        logger.error(f"数据加载失败: {e}")
        print(f"[ERROR] 数据加载失败: {e}")
        sys.exit(1)
    except DataSchemaError as e:
        logger.error(f"数据格式验证失败: {e}")
        print(f"[ERROR] 数据格式验证失败: {e}")
        sys.exit(1)


def analyze_command(args) -> pd.DataFrame:
    """
    执行费用异常分析命令

    Args:
        args: 解析后的命令行参数

    Returns:
        异常检测结果DataFrame

    Raises:
        CLIError: 参数校验失败或文件不存在
    """
    from datetime import datetime

    logger = get_logger()
    logger.info("开始执行费用异常分析...")
    logger.debug(f"  输入文件: {args.input}")
    logger.debug(f"  Z-score阈值: {args.zscore_threshold}")
    logger.debug(f"  IQR倍数: {args.iqr_multiplier}")
    logger.debug(f"  百分位阈值: {args.percentile_threshold}")

    # 使用Rich输出彩色信息
    console.print(Panel.fit("[bold cyan]开始执行费用异常分析[/bold cyan]", border_style="cyan"))
    console.print(f"[dim]输入文件:[/dim] [yellow]{args.input}[/yellow]")
    console.print(f"[dim]Z-score阈值:[/dim] [cyan]{args.zscore_threshold}[/cyan]")
    console.print(f"[dim]IQR倍数:[/dim] [cyan]{args.iqr_multiplier}[/cyan]")
    console.print(f"[dim]百分位阈值:[/dim] [cyan]{args.percentile_threshold}[/cyan]")

    # 参数校验
    try:
        validate_file_path(args.input, must_exist=True)
        validate_threshold_value("Z-score阈值", args.zscore_threshold, 0.1, 5.0)
        validate_threshold_value("IQR倍数", args.iqr_multiplier, 0.1, 5.0)
        validate_threshold_value("百分位阈值", args.percentile_threshold, 50.0, 99.9)
        if args.min_samples < 1 or args.min_samples > 100:
            raise ParameterValidationError(f"最小样本数必须介于 1 和 100 之间，当前值: {args.min_samples}")
    except (CLIError, ParameterValidationError) as e:
        logger.error(f"参数校验失败: {e}")
        console.print(f"[bold red][ERROR][/bold red] 参数校验失败: {e}")
        sys.exit(1)

    # 验证输出目录
    output_dir = Path(args.output_dir)
    if output_dir.exists() and not output_dir.is_dir():
        logger.error(f"输出路径不是目录: {args.output_dir}")
        print(f"[ERROR] 输出路径不是目录: {args.output_dir}")
        sys.exit(1)

    try:
        # 加载数据
        logger.debug("加载数据...")
        loader = MedicalOrderLoader(args.input)
        df = loader.load()
        logger.info(f"数据加载成功: {len(df)} 条记录")
        console.print(f"  [green]数据加载成功:[/green] [bold]{len(df)}[/bold] [green]条记录[/green]")

        # 诊断分组
        logger.debug("执行诊断分组...")
        grouper = DiagnosisGrouper(df)
        grouped_df = grouper.group_by_diagnosis()
        logger.info("诊断分组完成")
        console.print("  [green]诊断分组完成[/green]")

        # 费用计算
        logger.debug("计算费用统计...")
        calculator = FeeCalculator(df)
        fee_stats = calculator.calculate_fee_stats(grouped_df)
        logger.info(f"费用统计完成: {len(fee_stats)} 个诊断组")
        console.print(f"  [green]费用统计完成:[/green] [bold]{len(fee_stats)}[/bold] [green]个诊断组[/green]")

        # 异常检测
        logger.debug("执行异常检测...")
        detector = AnomalyDetector(
            df,
            zscore_threshold=args.zscore_threshold,
            iqr_multiplier=args.iqr_multiplier,
            percentile_threshold=args.percentile_threshold,
        )
        anomalies = detector.detect_all(df, group_by="drg_code", fee_col="total_fee", min_samples=args.min_samples)
        logger.info(f"异常检测完成: 发现 {len(anomalies)} 个异常案例")
        console.print(f"  [green]异常检测完成: 发现[/green] [bold magenta]{len(anomalies)}[/bold magenta] [green]个异常案例[/green]")

        # 生成摘要
        summary = detector.get_anomaly_summary(
            df, group_by="drg_code", fee_col="total_fee", min_samples=args.min_samples
        )

        # 保存结果
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        anomaly_file = output_dir / f"anomaly_list_{timestamp}.csv"
        summary_file = output_dir / f"anomaly_summary_{timestamp}.csv"

        logger.debug(f"保存异常清单到 {anomaly_file}...")
        anomalies.to_csv(anomaly_file, index=False, encoding="utf-8-sig")
        logger.debug(f"保存异常摘要到 {summary_file}...")
        summary.to_csv(summary_file, index=False, encoding="utf-8-sig")

        logger.info("分析结果已保存")
        console.print(Panel.fit(f"[bold green]分析结果已保存[/bold green]", border_style="green"))
        console.print(f"  [dim]异常清单:[/dim] [cyan]{anomaly_file}[/cyan]")
        console.print(f"  [dim]异常摘要:[/dim] [cyan]{summary_file}[/cyan]")

        return anomalies

    except DataLoadError as e:
        logger.error(f"数据加载失败: {e}")
        print(f"[ERROR] 数据加载失败: {e}")
        sys.exit(1)
    except DiagnosisGroupingError as e:
        logger.error(f"诊断分组失败: {e}")
        print(f"[ERROR] 诊断分组失败: {e}")
        sys.exit(1)
    except FeeCalculatorError as e:
        logger.error(f"费用计算失败: {e}")
        print(f"[ERROR] 费用计算失败: {e}")
        sys.exit(1)
    except AnomalyDetectorError as e:
        logger.error(f"异常检测失败: {e}")
        print(f"[ERROR] 异常检测失败: {e}")
        sys.exit(1)


def visualize_command(args) -> None:
    """
    执行可视化命令

    Args:
        args: 解析后的命令行参数

    Raises:
        CLIError: 参数校验失败或文件不存在
    """
    print("[VISUALIZE] 生成可视化报表...")
    print(f"  输入文件: {args.input}")
    print(f"  输出格式: {args.format}")

    # 参数校验
    try:
        validate_file_path(args.input, must_exist=True)
    except (CLIError, ParameterValidationError) as e:
        console.print(f"[bold red][ERROR][/bold red] 参数校验失败: {e}")
        sys.exit(1)

    # 验证输出目录
    output_dir = Path(args.output_dir)
    if output_dir.exists() and not output_dir.is_dir():
        print(f"[ERROR] 输出路径不是目录: {args.output_dir}")
        sys.exit(1)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        # 导入可视化模块
        from .visualizer import FeeVisualizer

        # 读取分析结果
        import pandas as pd

        df = pd.read_csv(args.input)

        visualizer = FeeVisualizer(df)

        if args.format in ["html", "both"]:
            from datetime import datetime

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            html_file = output_dir / f"report_{timestamp}.html"
            visualizer.generate_report_html(str(html_file))
            print(f"  HTML报告已生成: {html_file}")

        if args.format in ["png", "both"]:
            from datetime import datetime

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            hist_file = output_dir / f"fee_distribution_{timestamp}.png"
            visualizer.plot_fee_distribution(str(hist_file))
            print(f"  费用分布图已生成: {hist_file}")

            boxplot_file = output_dir / f"boxplot_{timestamp}.png"
            visualizer.plot_boxplot_by_diagnosis(str(boxplot_file))
            print(f"  箱线图已生成: {boxplot_file}")

        print("[VISUALIZE] 可视化报表生成完成!")

    except ImportError:
        print("[WARNING] 可视化模块尚未实现，请先完成任务 #9")
    except Exception as e:
        print(f"[ERROR] 可视化生成失败: {e}")
        sys.exit(1)


def export_command(args) -> None:
    """
    执行导出命令

    Args:
        args: 解析后的命令行参数

    Raises:
        CLIError: 参数校验失败或文件不存在
    """
    print("[EXPORT] 导出分析结果...")
    print(f"  输入文件: {args.input}")
    print(f"  输出文件: {args.output}")
    print(f"  输出格式: {args.format}")
    print(f"  导出类型: {args.type}")

    # 参数校验
    try:
        validate_file_path(args.input, must_exist=True)
        validate_file_path(args.output, must_exist=False, for_writing=True)
    except (CLIError, ParameterValidationError) as e:
        console.print(f"[bold red][ERROR][/bold red] 参数校验失败: {e}")
        sys.exit(1)

    try:
        # 导入导出模块
        from .exporter import ReportExporter

        # 读取分析结果
        import pandas as pd

        df = pd.read_csv(args.input)

        output_path = Path(args.output)
        exporter = ReportExporter()

        if args.type == "anomaly":
            exporter.export_anomaly_list(df, str(output_path))
        elif args.type == "dept":
            exporter.export_dept_comparison(df, str(output_path))
        elif args.type == "doctor":
            exporter.export_doctor_comparison(df, str(output_path))
        elif args.type == "all":
            # 导出所有类型
            base_path = output_path.parent / output_path.stem
            exporter.export_anomaly_list(df, f"{base_path}_anomaly.xlsx")
            exporter.export_dept_comparison(df, f"{base_path}_dept.xlsx")
            exporter.export_doctor_comparison(df, f"{base_path}_doctor.xlsx")

        print(f"[EXPORT] 导出完成: {output_path}")

    except ImportError:
        print("[WARNING] 导出模块尚未实现，请先完成任务 #12")
    except Exception as e:
        print(f"[ERROR] 导出失败: {e}")
        sys.exit(1)


def interactive_query() -> None:
    """
    交互式查询模式
    """
    print("[INTERACTIVE] 进入交互式查询模式...")
    print("  输入 q 或 quit 退出")
    print("-" * 50)

    # 尝试导入rich库美化输出
    try:
        from rich.console import Console

        console = Console()
        use_rich = True
    except ImportError:
        use_rich = False
        print("[INFO] rich库未安装，将使用简单输出")

    # 加载数据（需要用户先准备数据）
    orders_path = input("请输入医嘱数据路径 (或按回车跳过): ").strip()
    if orders_path.lower() in ["q", "quit"]:
        print("退出交互模式")
        return

    if not orders_path:
        print("[INFO] 未提供数据路径，交互模式需要数据支持")
        print("  请使用 analyze 命令先执行分析")
        return

    # 校验文件路径
    try:
        validate_file_path(orders_path, must_exist=True)
    except (CLIError, ParameterValidationError) as e:
        print(f"[ERROR] {e}")
        return

    try:
        loader = MedicalOrderLoader(orders_path)
        df = loader.load()

        if use_rich:
            console.print(f"[green]数据加载成功: {len(df)} 条记录[/green]")
        else:
            print(f"数据加载成功: {len(df)} 条记录")

        # 主循环
        while True:
            print("\n可用查询:")
            print("  1. 按科室筛选 (dept)")
            print("  2. 按诊断筛选 (drg)")
            print("  3. 按日期范围筛选 (date)")
            print("  4. 显示统计摘要 (stats)")
            print("  q. 退出")

            choice = input("\n请选择查询类型: ").strip().lower()

            if choice in ["q", "quit"]:
                print("退出交互模式")
                break

            if choice == "dept":
                dept_code = input("请输入科室代码: ").strip()
                filtered = loader.filter_by_dept(dept_code)
                print(f"  筛选结果: {len(filtered)} 条记录")

            elif choice == "drg":
                drg_code = input("请输入诊断组代码: ").strip()
                filtered = loader.filter_by_drg(drg_code)
                print(f"  筛选结果: {len(filtered)} 条记录")

            elif choice == "date":
                start = input("开始日期 (YYYY-MM-DD): ").strip()
                end = input("结束日期 (YYYY-MM-DD): ").strip()
                if start and end:
                    filtered = loader.filter_by_date_range(start, end)
                    print(f"  筛选结果: {len(filtered)} 条记录")

            elif choice == "stats":
                grouper = DiagnosisGrouper(df)
                grouped_df = grouper.group_by_diagnosis(df)
                summary = grouper.get_diagnosis_summary(grouped_df)
                print(f"\n诊断组统计 (共 {len(summary)} 组):")
                print(summary.head(10).to_string())

    except DataLoadError as e:
        print(f"[ERROR] 数据加载失败: {e}")
    except Exception as e:
        print(f"[ERROR] 查询失败: {e}")


def trend_command(args) -> None:
    """
    执行费用趋势分析命令

    Args:
        args: 解析后的命令行参数

    Raises:
        CLIError: 参数校验失败或文件不存在
    """
    from datetime import datetime
    from .trend_analyzer import TrendAnalyzer, TrendAnalyzerError as TrendError

    logger = get_logger()
    logger.info("开始执行费用趋势分析...")
    logger.debug(f"  输入文件: {args.input}")
    logger.debug(f"  分析周期: {args.period}")
    logger.debug(f"  最小样本数: {args.min_cases}")
    print("[TREND] 开始执行费用趋势分析...")
    print(f"  输入文件: {args.input}")
    print(f"  分析周期: {args.period}")
    print(f"  最小样本数: {args.min_cases}")

    # 参数校验
    try:
        validate_file_path(args.input, must_exist=True)
        if args.min_cases < 1:
            raise ParameterValidationError(f"最小样本数必须大于等于 1，当前值: {args.min_cases}")
    except (CLIError, ParameterValidationError) as e:
        logger.error(f"参数校验失败: {e}")
        console.print(f"[bold red][ERROR][/bold red] 参数校验失败: {e}")
        sys.exit(1)

    # 验证输出目录
    output_dir = Path(args.output_dir)
    if output_dir.exists() and not output_dir.is_dir():
        logger.error(f"输出路径不是目录: {args.output_dir}")
        print(f"[ERROR] 输出路径不是目录: {args.output_dir}")
        sys.exit(1)

    try:
        # 加载数据
        logger.debug("加载数据...")
        loader = MedicalOrderLoader(args.input)
        df = loader.load()
        logger.info(f"数据加载成功: {len(df)} 条记录")
        print(f"  数据加载成功: {len(df)} 条记录")

        # 创建趋势分析器
        analyzer = TrendAnalyzer(df)

        # 执行趋势分析
        logger.debug("执行趋势分析...")
        if args.period == "quarterly":
            trend_df = analyzer.calculate_quarterly_trend(
                df,
                drg_col="drg_code",
                dept_col="dept_code",
                fee_col="total_fee",
                date_col="order_date",
                min_cases=args.min_cases,
            )
        else:
            trend_df = analyzer.calculate_monthly_trend(
                df,
                drg_col="drg_code",
                dept_col="dept_code",
                fee_col="total_fee",
                date_col="order_date",
                min_cases=args.min_cases,
            )
        logger.info(f"趋势分析完成: {len(trend_df)} 条记录")
        print(f"  趋势分析完成: {len(trend_df)} 条记录")

        # 检测持续异常
        logger.debug("检测持续异常...")
        sustained_anomalies = analyzer.detect_sustained_anomaly(
            trend_df=trend_df, min_consecutive=2, min_trend_ratio=0.1
        )
        logger.info(f"发现 {len(sustained_anomalies)} 个持续异常案例")
        print(f"  发现 {len(sustained_anomalies)} 个持续异常案例")

        # 生成摘要
        summary = analyzer.get_trend_summary(
            df,
            period=args.period,
            drg_col="drg_code",
            fee_col="total_fee",
            date_col="order_date",
        )

        # 保存结果
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        trend_file = output_dir / f"trend_summary_{timestamp}.csv"
        anomaly_file = output_dir / f"sustained_anomalies_{timestamp}.csv"

        logger.debug(f"保存趋势摘要到 {trend_file}...")
        trend_df.to_csv(trend_file, index=False, encoding="utf-8-sig")

        logger.debug(f"保存持续异常清单到 {anomaly_file}...")
        sustained_anomalies.to_csv(anomaly_file, index=False, encoding="utf-8-sig")

        logger.info("趋势分析结果已保存")
        print("[TREND] 趋势分析结果已保存:")
        print(f"  趋势摘要: {trend_file}")
        print(f"  持续异常清单: {anomaly_file}")

        # 打印摘要统计
        print("\n趋势摘要:")
        print(f"  分析周期数: {summary.get('total_periods', 0)}")
        print(f"  诊断组/科室组合数: {summary.get('total_drg_dept_combinations', 0)}")
        print(f"  上升趋势: {summary.get('up_trend_count', 0)}")
        print(f"  下降趋势: {summary.get('down_trend_count', 0)}")
        print(f"  稳定: {summary.get('stable_count', 0)}")
        print(f"  持续异常: {summary.get('anomaly_count', 0)}")
        print(f"  - 严重异常: {summary.get('critical_count', 0)}")
        print(f"  - 警告: {summary.get('warning_count', 0)}")

    except TrendError as e:
        logger.error(f"趋势分析失败: {e}")
        print(f"[ERROR] 趋势分析失败: {e}")
        sys.exit(1)
    except DataLoadError as e:
        logger.error(f"数据加载失败: {e}")
        print(f"[ERROR] 数据加载失败: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"分析过程出错: {e}")
        print(f"[ERROR] 分析过程出错: {e}")
        sys.exit(1)


def main() -> None:
    """
    CLI主入口函数
    """
    parser = setup_cli_parser()
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(0)

    if args.command == "load":
        load_data_command(args)
    elif args.command == "analyze":
        analyze_command(args)
    elif args.command == "visualize":
        visualize_command(args)
    elif args.command == "export":
        export_command(args)
    elif args.command == "trend":
        trend_command(args)
    elif args.command == "interactive":
        interactive_query()
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
