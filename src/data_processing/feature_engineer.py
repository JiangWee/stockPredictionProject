import akshare as ak
import pandas as pd
import numpy as np
import os
import pickle
from datetime import datetime, timedelta
from src.utils.config_loader import config  # 确保正确导入配置加载器
from src.utils.log_setup import setup_logger

logger = setup_logger('DataManager')

def calculate_rsi(series: pd.Series, period: int) -> pd.Series:
    """
    计算RSI的辅助函数，使用向量化操作以提高性能[3](@ref)
    """
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)

    # 使用指数移动平均
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def calculate_technical_indicators(df):
    """
    计算技术指标，所有参数从配置文件获取
    """
    # 从配置获取各指标的参数，并提供默认值
    volume_ratio_window = config.get('features.technical_indicators.volume_ratio.window', 5)
    rsi_period = config.get('features.technical_indicators.rsi.period', 14)
    macd_fast_period = config.get('features.technical_indicators.macd.fast_period', 12)
    macd_slow_period = config.get('features.technical_indicators.macd.slow_period', 26)
    macd_signal_period = config.get('features.technical_indicators.macd.signal_period', 9)
    kdj_period = config.get('features.technical_indicators.kdj.period', 9)
    kdj_smooth1 = config.get('features.technical_indicators.kdj.smooth1', 3)
    kdj_smooth2 = config.get('features.technical_indicators.kdj.smooth2', 3)

    # 优化点5: 使用assign方法进行链式操作，减少中间变量[1](@ref)
    df = df.assign(
        # 计算量比
        volume_ratio=lambda x: x['vol'] / x['vol'].rolling(volume_ratio_window).mean(),

        # 计算RSI
        rsi=lambda x: calculate_rsi(x['close'], rsi_period),

        # 计算MACD
        macd=lambda x: x['close'].ewm(span=macd_fast_period, adjust=False).mean() - x['close'].ewm(
            span=macd_slow_period, adjust=False).mean()
    )

    # 计算MACD信号线和柱状图
    df['macd_signal'] = df['macd'].ewm(span=macd_signal_period, adjust=False).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']

    # 计算KDJ
    low_min = df['low'].rolling(window=kdj_period).min()
    high_max = df['high'].rolling(window=kdj_period).max()
    rsv = (df['close'] - low_min) / (high_max - low_min) * 100
    df['k'] = rsv.ewm(span=kdj_smooth1, adjust=False).mean()
    df['d'] = df['k'].ewm(span=kdj_smooth2, adjust=False).mean()
    df['j'] = 3 * df['k'] - 2 * df['d']

    # === 新增：换手率相关特征参数 ===
    # 换手率移动平均窗口
    turnover_ma_short_window = config.get('features.turnover.ma_short_window', 5)  # 短期均线，默认5日
    turnover_ma_long_window = config.get('features.turnover.ma_long_window', 20)  # 长期均线，默认20日

    # 换手率波动率窗口
    turnover_volatility_window = config.get('features.turnover.volatility_window', 20)  # 波动率计算窗口，默认20日

    # === 新增：计算换手率移动平均 (Turnover Moving Average) ===
    # 假设你的DataFrame中包含 'turnover_rate' 列（来自Tushare daily_basic接口）
    if 'turnover_rate' in df.columns:
        df['turnover_ma_5'] = df['turnover_rate'].rolling(window=turnover_ma_short_window).mean()
        df['turnover_ma_20'] = df['turnover_rate'].rolling(window=turnover_ma_long_window).mean()
        logger.debug("已计算换手率移动平均线")
    else:
        logger.warning("数据中未找到 'turnover_rate' 列，无法计算换手率移动平均")

    # === 新增：计算换手率波动率 (Turnover Volatility) ===
    # 使用滚动标准差衡量换手率的波动程度
    if 'turnover_rate' in df.columns:
        df['turnover_volatility_20'] = df['turnover_rate'].rolling(window=turnover_volatility_window).std()
        logger.debug("已计算换手率波动率")
    else:
        logger.warning("数据中未找到 'turnover_rate' 列，无法计算换手率波动率")

    return df
