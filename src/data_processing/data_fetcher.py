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

# 创建存储股票数据的目录
os.makedirs('stock_data', exist_ok=True)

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
        stock_list = data_manager.get_stock_list(exchange='', list_status='L') # 使用空字符串获取所有交易所上市中的股票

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

        # 使用 DataManager 获取原始数据，而不是直接调用 Tushare
        df = data_manager.get_raw_stock_data(stock_code, start_date, end_date)

        if df is None or df.empty:
            logger.warning(f"股票 {stock_code} 无数据或数据为空")
            return None

        # 确保数据按日期排序
        df = df.sort_values(by='trade_date').reset_index(drop=True)

        # 转换数据类型
        numeric_columns = ['open', 'close', 'high', 'low', 'vol', 'amount', 'adj_factor']
        for col in numeric_columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')  # 转换失败则设为NaN

        # 计算技术指标
        df = calculate_technical_indicators(df)

        # 只保留需要的列
        final_columns = ['trade_date', 'volume_ratio', 'rsi', 'macd', 'macd_signal', 'macd_hist', 'k', 'd', 'j','open', 'close', 'high', 'low', 'vol', 'amount', 'adj_factor']
        existing_columns = [col for col in final_columns if col in df.columns]
        df = df[existing_columns]

        # 保存处理后的数据到 processed 目录
        processed_data_dir = config.get('data.processed_data_dir')
        os.makedirs(processed_data_dir, exist_ok=True)
        processed_file_path = os.path.join(processed_data_dir, f'{stock_code}.pkl')
        with open(processed_file_path, 'wb') as f:
            pickle.dump(df, f)

        logger.info(f"股票 {stock_code} 处理完成，处理后数据已保存")
        return df
    except Exception as e:
        print(f"处理股票 {stock_code} 时出错: {e}")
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

