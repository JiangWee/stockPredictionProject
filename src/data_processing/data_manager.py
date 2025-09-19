# src/data_processing/data_manager.py
import os
import pandas as pd
import pickle
from pathlib import Path
from datetime import datetime
from src.utils.config_loader import config
from src.utils.log_setup import setup_logger
import tushare as ts
from typing import Optional, List, Tuple
import time
from typing import Optional, Any

logger = setup_logger('DataManager')

class DataManager:
    """数据管理类，负责智能地从本地缓存或Tushare API获取数据。"""

    def __init__(self):
        self.raw_data_dir = config.get('data.raw_data_dir')
        self.processed_data_dir = config.get('data.processed_data_dir')
        self.data_source_mode = config.get('data.source')  # 获取配置的模式
        self.ts_token = config.get('data.tushare_token')
        # self.ts_token = 'a67ed070a5f49dca280941bfde26e3c7cb219a5910998f4145cad49a'
        # 初始化Tushare Pro接口
        ts.set_token(self.ts_token)
        self.pro = ts.pro_api()

        # 确保目录存在
        os.makedirs(self.raw_data_dir, exist_ok=True)
        os.makedirs(self.processed_data_dir, exist_ok=True)

    def _get_raw_file_path(self, stock_code: str) -> str:
        """生成原始数据文件的存储路径。"""
        return os.path.join(self.raw_data_dir, f"{stock_code}.pkl")

    def _get_processed_file_path(self, stock_code: str) -> str:
        """生成处理后的数据文件的存储路径。"""
        return os.path.join(self.processed_data_dir, f"{stock_code}.pkl")

    def _fetch_from_tushare(self, stock_code: str, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        """
        从Tushare API获取单只股票的原始日线数据。
        返回包含复权因子等原始字段的DataFrame。
        """
        logger.info(
            f"[API] 正在从Tushare获取股票 {stock_code} 的数据, 时间范围: {start_date} 至 {end_date}...")  # 日志增加时间范围

        try:
            # 注意频率限制，适当延迟
            time.sleep(0.2)  # 根据你的Tushare积分等级调整延迟时间

            # 1. 获取日线行情数据
            df_daily = self.pro.daily(ts_code=stock_code, start_date=start_date, end_date=end_date)
            # df_daily = self.pro.daily(ts_code='000001.SZ', start_date='20240901', end_date='20240918')
            logger.debug(f"Tushare API返回的日线数据形状: {df_daily.shape}")  # 直接打印DataFrame的形状
            if df_daily.empty:
                logger.warning(f"从Tushare获取的 {stock_code} 日线数据为空。")
                return None

            # 2. 获取复权因子
            df_adj = self.pro.adj_factor(ts_code=stock_code, start_date=start_date, end_date=end_date)
            logger.debug(f"Tushare API返回的复权因子数据形状: {df_adj.shape}")  # 打印复权因子DataFrame的形状
            # 3. 合并数据
            if not df_adj.empty:
                # 合并行情数据和复权因子数据
                df_merged = pd.merge(df_daily, df_adj, on=['ts_code', 'trade_date'], how='left')
            else:
                logger.warning(f"股票 {stock_code} 的复权因子数据为空，仅使用原始行情数据。")
                df_merged = df_daily.copy()
                df_merged['adj_factor'] = 1.0  # 没有复权因子时默认为1

            logger.debug(f"成功从Tushare获取股票 {stock_code} 的数据，共 {len(df_merged)} 行。")
            return df_merged

        except Exception as e:
            logger.error(f"从Tushare获取股票 {stock_code} 数据时发生错误: {e}")
            return None

    def _save_raw_data(self, stock_code: str, df: pd.DataFrame):
        """将原始数据保存到本地文件。"""
        file_path = self._get_raw_file_path(stock_code)
        try:
            with open(file_path, 'wb') as f:
                pickle.dump(df, f)
            logger.debug(f"股票 {stock_code} 的原始数据已保存至: {file_path}")
        except Exception as e:
            logger.error(f"保存股票 {stock_code} 的原始数据到 {file_path} 时发生错误: {e}")

    def _load_raw_data(self, stock_code: str) -> Optional[pd.DataFrame]:
        """从本地文件加载原始数据。"""
        file_path = self._get_raw_file_path(stock_code)
        if not os.path.exists(file_path):
            logger.debug(f"股票 {stock_code} 的本地原始数据文件不存在: {file_path}")
            return None
        try:
            with open(file_path, 'rb') as f:
                df = pickle.load(f)
            logger.debug(f"已从本地加载股票 {stock_code} 的原始数据，共 {len(df)} 行。")
            return df
        except Exception as e:
            logger.error(f"从本地文件 {file_path} 加载股票 {stock_code} 的数据时发生错误: {e}")
            return None

    def get_raw_stock_data(self, stock_code: str, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        """
        智能获取单只股票的原始数据。
        根据配置的策略决定数据来源。
        """
        # 策略1: 如果配置为只使用本地数据，则尝试从本地加载
        if self.data_source_mode.lower() == 'local':
            local_data = self._load_raw_data(stock_code)
            if local_data is not None:
                return local_data
            else:
                logger.warning(f"配置为仅使用本地数据，但未找到股票 {stock_code} 的本地数据文件。")
                return None

        # 策略2: 如果配置为混合模式（mixed），先检查本地是否存在
        local_data = self._load_raw_data(stock_code)
        if local_data is not None:
            # 这里可以添加更复杂的逻辑，例如检查本地数据的时间范围是否满足需求
            # 简单起见，我们假设本地数据一旦存在就是可用的
            return local_data

        # 策略3: 本地不存在或配置为API优先，则从Tushare获取
        if self.data_source_mode.lower() in ['api', 'mixed']:
            api_data = self._fetch_from_tushare(stock_code, start_date, end_date)
            if api_data is not None:
                # 获取成功后，保存到本地以供后续使用
                self._save_raw_data(stock_code, api_data)
            return api_data

        # 如果所有策略都失败
        logger.error(f"无法为股票 {stock_code} 获取数据。当前模式: {self.data_source_mode}")
        return None

    def get_stock_list(self, exchange='', list_status='L') -> Optional[List[str]]:
        """
        智能获取股票列表。
        遵循配置的策略（local, api, mixed）来决定数据来源。

        Args:
            exchange (str): 交易所代码，空字符串代表所有交易所
            list_status (str): 上市状态，'L'代表上市中

        Returns:
            Optional[List[str]]: 股票代码列表，失败时返回None
        """
        logger.info(f"开始获取股票列表，模式: {self.data_source_mode}")

        # 生成一个用于缓存股票列表的唯一标识键
        cache_key = f"stock_list_{exchange}_{list_status}"

        # 策略1: 如果配置为只使用本地数据，则尝试从本地加载
        if self.data_source_mode.lower() == 'local':
            local_list = self._load_from_cache(cache_key)  # 需要实现缓存读取方法
            if local_list is not None:
                logger.info(f"从本地缓存获取到 {len(local_list)} 只股票列表")
                return local_list
            else:
                logger.warning("配置为仅使用本地数据，但未找到股票列表的本地缓存。")
                return None

        # 策略2 & 3: Mixed 或 API 模式，优先尝试从API获取
        if self.data_source_mode.lower() in ['api', 'mixed']:
            try:
                # 调用 Tushare API 获取股票列表
                df_stock_basic = self.pro.stock_basic(exchange=exchange, list_status=list_status,
                                                     fields='ts_code,symbol,name,area,industry,list_date')
                if df_stock_basic is None or df_stock_basic.empty:
                    logger.warning("从Tushare API获取的股票列表为空。")
                    return None

                stock_list = df_stock_basic['ts_code'].tolist()
                logger.info(f"成功从Tushare API获取到 {len(stock_list)} 只股票列表")

                # 获取成功后，保存到本地缓存以供后续使用
                self._save_to_cache(cache_key, stock_list)  # 需要实现缓存保存方法
                return stock_list

            except Exception as e:
                logger.error(f"通过API获取股票列表时发生错误: {str(e)}", exc_info=True)
                # 如果API失败，且在Mixed模式下，可以尝试回退到本地缓存
                if self.data_source_mode.lower() == 'mixed':
                    logger.info("API获取失败，尝试从本地缓存回退...")
                    local_list = self._load_from_cache(cache_key)
                    if local_list is not None:
                        logger.warning(f"已回退至本地缓存，获取到 {len(local_list)} 只股票列表。数据可能不是最新的。")
                        return local_list
                return None

        logger.error(f"无法获取股票列表。当前模式 '{self.data_source_mode}' 不受支持。")
        return None

    def _load_from_cache(self, key: str) -> Optional[Any]:
        """从缓存中加载数据（示例实现，需完善）"""
        # 这里可以实现从文件、数据库等缓存中读取数据的逻辑
        # 例如，从一个特定的 stock_list.pkl 文件中读取
        cache_file = os.path.join(self.raw_data_dir, f"{key}.pkl")
        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'rb') as f:
                    data = pickle.load(f)
                logger.debug(f"从缓存加载数据: {key}")
                return data
            except Exception as e:
                logger.error(f"从缓存 {cache_file} 读取数据失败: {e}")
        return None

    def _save_to_cache(self, key: str, data: Any) -> bool:
        """保存数据到缓存（示例实现，需完善）"""
        # 这里可以实现将数据保存到文件、数据库等缓存的逻辑
        cache_file = os.path.join(self.raw_data_dir, f"{key}.pkl")
        try:
            os.makedirs(os.path.dirname(cache_file), exist_ok=True)
            with open(cache_file, 'wb') as f:
                pickle.dump(data, f)
            logger.debug(f"数据已保存到缓存: {key}")
            return True
        except Exception as e:
            logger.error(f"保存数据到缓存 {cache_file} 失败: {e}")
            return False


# 创建全局数据管理器实例
data_manager = DataManager()