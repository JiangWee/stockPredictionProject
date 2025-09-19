import logging
import os
from logging.handlers import RotatingFileHandler, TimedRotatingFileHandler
from src.utils.config_loader import config

def setup_logger(
        name=config.get('logging.name'),
        log_dir=config.get('logging.log_dir'),
        level=config.get('logging.level'),
        mode=config.get('logging.mode'),  # 0: 同时输出到文件和终端, 1: 仅终端, 2: 仅文件
        log_format='%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s',
        max_bytes=10 * 1024 * 1024,  # 10MB
        backup_count=5
):
    """
    配置并返回一个日志记录器

    参数:
        name: 日志记录器名称
        log_dir: 日志文件存放目录
        level: 日志级别 (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        mode: 输出模式 (0: 文件+终端, 1: 仅终端, 2: 仅文件)
        log_format: 日志格式
        max_bytes: 日志文件最大字节数 (用于轮转)
        backup_count: 保留的备份文件数量
    """
    # 确保日志目录存在
    os.makedirs(log_dir, exist_ok=True)

    # 获取或创建日志记录器
    logger = logging.getLogger(name)

    # 避免重复添加处理器 (防止日志重复输出)
    if logger.handlers:
        return logger

    logger.setLevel(level)

    # 创建格式化器
    formatter = logging.Formatter(log_format)

    # 根据模式创建处理器
    handlers = []

    if mode in [0, 2]:  # 文件输出 (模式0或2)
        log_file = os.path.join(log_dir, f"{name}.log")

        # 使用 RotatingFileHandler 防止日志文件过大
        file_handler = RotatingFileHandler(
            log_file, maxBytes=max_bytes, backupCount=backup_count, encoding='utf-8'
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        handlers.append(file_handler)

    if mode in [0, 1]:  # 控制台输出 (模式0或1)
        console_handler = logging.StreamHandler()
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        handlers.append(console_handler)

    # 将处理器添加到日志记录器
    for handler in handlers:
        logger.addHandler(handler)

    return logger


# 创建项目全局使用的默认日志记录器
default_logger = setup_logger()