# src/data_processing/data_fetcher.py
# import akshare as ak
import tushare as ts
import pandas as pd
import pickle
import os
from src.utils.config_loader import config
from src.utils.log_setup import setup_logger

from src.data_processing.feature_engineer import calculate_technical_indicators
from .data_manager import data_manager

from typing import Dict, Any

# 创建模块专用日志记录器
logger = setup_logger('data_fetcher')


# 初始化Tushare Pro接口 (在模块层初始化一次即可)
TUSHARE_TOKEN = config.get('data.tushare_token')
ts.set_token(TUSHARE_TOKEN)
pro = ts.pro_api()

# 获取所有A股股票列表
def get_all_stocks():
    """获取所有股票列表"""
    logger.info("开始获取股票列表")

    try:
        # 使用 DataManager 实例来获取股票列表
        stock_list = data_manager.get_stock_list(exchange='', list_status='L')  # 使用空字符串获取所有交易所上市中的股票

        if stock_list is None:
            logger.error("无法获取股票列表，返回空列表以避免后续处理出错。")
            return []  # 返回空列表而不是None，避免外层循环报错

        logger.info(f"成功获取到 {len(stock_list)} 只股票列表")
        return stock_list

    except Exception as e:
        logger.error(f"获取股票列表时发生错误: {str(e)}", exc_info=True)
        return []  # 确保即使出错也返回一个空列表，保证程序不会因异常中断


# 获取单只股票数据并处理
def process_single_stock(stock_code):
    """处理单只股票数据"""
    logger.info(f"开始处理股票 {stock_code}")
    try:
        # 从配置获取日期范围
        start_date = config.get('data.start_date')
        end_date = config.get('data.end_date')

        # 使用 DataManager 获取原始数据
        df = data_manager.get_raw_stock_data(stock_code, start_date, end_date)
        if df is None or df.empty:
            logger.warning(f"股票 {stock_code} 无数据或数据为空")
            return None

        # 优化点1: 在读取数据后立即指定更高效的数据类型
        dtype_optimizations: Dict[str, Any] = {
            'open': 'float32', 'high': 'float32', 'low': 'float32', 'close': 'float32',
            'vol': 'int32', 'amount': 'float32', 'adj_factor': 'float32'
            # 根据你的数据情况添加其他列
        }
        for col, dtype in dtype_optimizations.items():
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce').astype(dtype)

        # ST股票过滤逻辑 (保持不变，但确保 'name' 列也已优化)
        filter_st = config.get('data_processing.filter_st_stocks', True)
        st_patterns = config.get('data_processing.st_patterns', ["ST", "*ST"])
        logger.info(f"股票ST模版 {st_patterns} ")
        if filter_st and 'name' in df.columns:
            # 确保 'name' 列是字符串类型，避免后续检查出错
            df['name'] = df['name'].astype('string')
            latest_name = df['name'].iloc[-1] if not df.empty else ""
            if pd.notna(latest_name) and any(pattern in latest_name for pattern in st_patterns):
                logger.warning(f"股票 {stock_code} ({latest_name}) 是ST/*ST股票，跳过处理")
                return None

        # 优化点2: 确保数据按日期排序并设置索引 (如果trade_date是日期字符串，先转换)
        if 'trade_date' in df.columns:
            df['trade_date'] = pd.to_datetime(df['trade_date'])
            df = df.set_index('trade_date').sort_index() # 设置时间索引并排序
        else:
            logger.warning(f"股票 {stock_code} 的数据中未找到 'trade_date' 列")
            df = df.sort_values(by='trade_date').reset_index(drop=True) # 回退方案

        # 计算技术指标
        df = calculate_technical_indicators(df)

        # 优化点3: 使用预定义的列表选择列，避免每次循环检查
        final_columns = ['volume_ratio', 'rsi', 'macd', 'macd_signal', 'macd_hist', 'k', 'd', 'j',
                         'open', 'close', 'high', 'low', 'vol', 'amount', 'adj_factor',
                         'turnover_rate', 'turnover_rate_f',
                         'turnover_ma_5', 'turnover_ma_20', 'turnover_volatility_20']
        # 只保留数据中实际存在的列
        columns_to_keep = [col for col in final_columns if col in df.columns]
        df = df[columns_to_keep] # 现在df的索引是trade_date

        # 保存处理后的数据
        processed_data_dir = config.get('data.processed_data_dir')
        os.makedirs(processed_data_dir, exist_ok=True)
        processed_file_path = os.path.join(processed_data_dir, f'{stock_code}.pkl')

        # 优化点4: 考虑使用更高效的存储格式，如Parquet[4](@ref)
        # df.to_parquet(processed_file_path.replace('.pkl', '.parquet'), engine='pyarrow')
        # 当前先保持pickle
        with open(processed_file_path, 'wb') as f:
            pickle.dump(df, f)

        logger.info(f"股票 {stock_code} 处理完成，共处理 {len(df)} 行数据")
        return df

    except Exception as e:
        logger.error(f"处理股票 {stock_code} 时发生错误: {e}", exc_info=True)
        return None


# 主函数：获取所有股票数据
def main_data_collection():
    """主数据收集函数"""
    # 从配置获取参数
    cache_dir = config.get('data.cache_dir')
    os.makedirs(cache_dir, exist_ok=True)

    stock_codes = get_all_stocks()
    print(f"开始获取{len(stock_codes)}只股票的数据...")

    for i, code in enumerate(stock_codes):
        print(f"正在处理第{i + 1}只股票: {code}")
        process_single_stock(code)

    print("所有股票数据处理完成!")

