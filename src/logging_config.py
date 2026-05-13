"""
日志系统模块 - 使用Python logging模块记录分析过程，支持日志文件输出
"""

import logging
import sys
from pathlib import Path
from typing import Optional
import yaml


class LoggingError(Exception):
    """日志系统错误"""

    pass


def load_logging_config(config_path: str = "config.yaml") -> dict:
    """
    从配置文件加载日志配置

    Args:
        config_path: 配置文件路径

    Returns:
        日志配置字典
    """
    default_config = {
        "level": "INFO",
        "file_enabled": True,
        "log_file": "output/analysis.log",
    }

    if not Path(config_path).exists():
        return default_config

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        if config and "logging" in config:
            return config["logging"]
        return default_config
    except Exception:
        return default_config


def setup_logging(
    level: str = "INFO",
    log_file: Optional[str] = "output/analysis.log",
    log_name: str = "diagnosis_fee_profiler",
    force_console: bool = True,
) -> logging.Logger:
    """
    配置日志系统

    Args:
        level: 日志级别 (DEBUG, INFO, WARNING, ERROR)
        log_file: 日志文件路径，None则不输出到文件
        log_name: logger名称
        force_console: 是否强制输出到控制台

    Returns:
        配置好的logger对象
    """
    # 解析日志级别
    numeric_level = getattr(logging, level.upper(), logging.INFO)

    # 创建logger
    logger = logging.getLogger(log_name)
    logger.setLevel(numeric_level)

    # 清除现有处理器，避免重复
    logger.handlers.clear()

    # 创建格式化器
    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 控制台处理器
    if force_console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(numeric_level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    # 文件处理器
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
            file_handler.setLevel(numeric_level)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        except Exception as e:
            logger.warning(f"无法创建日志文件 {log_file}: {e}")

    return logger


def get_logger(name: str = "diagnosis_fee_profiler") -> logging.Logger:
    """
    获取已配置的logger实例

    Args:
        name: logger名称

    Returns:
        logger对象
    """
    return logging.getLogger(name)


def configure_module_logging(module_name: str, logger: logging.Logger) -> None:
    """
    为指定模块配置日志记录

    Args:
        module_name: 模块名称
        logger: 父logger对象
    """
    module_logger = logging.getLogger(f"{logger.name}.{module_name}")
    module_logger.setLevel(logger.level)
