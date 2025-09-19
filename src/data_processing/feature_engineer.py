import akshare as ak
import pandas as pd
import numpy as np
import os
import pickle
from datetime import datetime, timedelta
from src.utils.config_loader import config  # 确保正确导入配置加载器


def calculate_technical_indicators(df):
    """
    计算技术指标，所有参数从配置文件获取
    """
    # 从配置获取各指标的参数，并提供默认值
    # 量比参数
    volume_ratio_window = config.get('features.technical_indicators.volume_ratio.window', 5)

    # RSI参数
    rsi_period = config.get('features.technical_indicators.rsi.period', 14)

    # MACD参数
    macd_fast_period = config.get('features.technical_indicators.macd.fast_period', 12)
    macd_slow_period = config.get('features.technical_indicators.macd.slow_period', 26)
    macd_signal_period = config.get('features.technical_indicators.macd.signal_period', 9)

    # KDJ参数
    kdj_period = config.get('features.technical_indicators.kdj.period', 9)
    kdj_smooth1 = config.get('features.technical_indicators.kdj.smooth1', 3)  # K值平滑参数
    kdj_smooth2 = config.get('features.technical_indicators.kdj.smooth2', 3)  # D值平滑参数

    # 计算量比 (量比 = 当日成交量 / 过去N日平均成交量)
    df['volume_ratio'] = df['vol'] / df['vol'].rolling(volume_ratio_window).mean()

    # 计算RSI (N日相对强弱指数)
    delta = df['close'].diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    avg_gain = gain.rolling(window=rsi_period).mean()
    avg_loss = loss.rolling(window=rsi_period).mean()
    rs = avg_gain / avg_loss
    rs.replace([np.inf, -np.inf], np.nan, inplace=True)  # 将无穷大替换为NaN
    df['rsi'] = 100 - (100 / (1 + rs))

    # 计算MACD
    exp_fast = df['close'].ewm(span=macd_fast_period, adjust=False).mean()
    exp_slow = df['close'].ewm(span=macd_slow_period, adjust=False).mean()
    df['macd'] = exp_fast - exp_slow
    df['macd_signal'] = df['macd'].ewm(span=macd_signal_period, adjust=False).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']

    # 计算KDJ
    low_min = df['low'].rolling(window=kdj_period).min()
    high_max = df['high'].rolling(window=kdj_period).max()
    rsv = (df['close'] - low_min) / (high_max - low_min) * 100

    # 使用配置的平滑参数计算K、D、J值
    df['k'] = rsv.ewm(span=kdj_smooth1, adjust=False).mean()  # K值是RSV的EMA平滑
    df['d'] = df['k'].ewm(span=kdj_smooth2, adjust=False).mean()  # D值是K值的EMA平滑
    df['j'] = 3 * df['k'] - 2 * df['d']  # J值是K和D的线性组合

    return df