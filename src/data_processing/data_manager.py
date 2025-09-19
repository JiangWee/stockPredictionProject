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
import re  # 确保导入re模块

logger = setup_logger('DataManager')

class DataManager:
    """数据管理类，负责智能地从本地缓存或Tushare API获取数据。"""

    def __init__(self):
        self.raw_data_dir = config.get('data.raw_data_dir')
        os.makedirs(self.raw_data_dir, exist_ok=True)
        self.processed_data_dir = config.get('data.processed_data_dir')
        os.makedirs(self.processed_data_dir, exist_ok=True)
        self.data_source_mode = config.get('data.source')  # 获取配置的模式
        self.ts_token = config.get('data.tushare_token')
        self._st_stock_cache = None  # 新增：缓存ST股票列表
        self._cache_time = None      # 新增：缓存时间
        self.cache_dir = config.get('data.cache_dir', './data/cache')  # 新增：缓存目录
        os.makedirs(self.cache_dir, exist_ok=True)  # 确保缓存目录存在
        self.cache_ttl = config.get('data.cache_ttl', 36000)  # 缓存有效期，默认1小时 (秒)
        # 初始化Tushare Pro接口
        ts.set_token(self.ts_token)
        self.pro = ts.pro_api()

    def _get_cache_key(self, stock_code: str, start_date: str, end_date: str) -> str:
        """生成缓存键：基于股票代码和时间范围"""
        return f"raw_{stock_code}_{start_date}_{end_date}"

    def _get_cache_path(self, cache_key: str) -> str:
        """生成缓存文件的完整路径"""
        return os.path.join(self.cache_dir, f"{cache_key}.pkl")

    def _load_from_cache(self, cache_key: str) -> Optional[Any]:
        """
        从缓存中加载数据，并检查是否在有效期内。

        Returns:
            如果缓存存在且未过期，返回缓存数据；否则返回None。
        """
        cache_file = self._get_cache_path(cache_key)
        if not os.path.exists(cache_file):
            return None

        try:
            with open(cache_file, 'rb') as f:
                cached_data = pickle.load(f)

            # 检查缓存数据格式是否为 (data, timestamp)
            if isinstance(cached_data, tuple) and len(cached_data) == 2:
                data, timestamp = cached_data
                current_time = time.time()
                # 检查缓存是否在有效期内
                if current_time - timestamp < self.cache_ttl:
                    logger.debug(f"缓存命中且有效: {cache_key}")
                    return data
                else:
                    logger.debug(f"缓存已过期: {cache_key}")
                    os.remove(cache_file)  # 删除过期缓存文件
                    return None
            else:
                # 处理旧的缓存格式（没有时间戳）
                logger.warning(f"缓存格式已过时: {cache_key}")
                return None

        except Exception as e:
            logger.error(f"从缓存 {cache_file} 读取数据失败: {e}")
            return None

    def _save_to_cache(self, cache_key: str, data: Any) -> bool:
        """
        保存数据到缓存，并添加时间戳。
        """
        cache_file = self._get_cache_path(cache_key)
        try:
            os.makedirs(os.path.dirname(cache_file), exist_ok=True)
            # 保存数据和时间戳
            cached_data = (data, time.time())
            with open(cache_file, 'wb') as f:
                pickle.dump(cached_data, f)
            logger.debug(f"数据已保存到缓存（带时间戳）: {cache_key}")
            return True
        except Exception as e:
            logger.error(f"保存数据到缓存 {cache_file} 失败: {e}")
            return False

    def _get_raw_file_path(self, stock_code: str) -> str:
        """生成原始数据文件的存储路径。"""
        return os.path.join(self.raw_data_dir, f"{stock_code}.pkl")

    def _get_processed_file_path(self, stock_code: str) -> str:
        """生成处理后的数据文件的存储路径。"""
        return os.path.join(self.processed_data_dir, f"{stock_code}.pkl")

    def _get_st_stocks(self, start_date: str, end_date: str) -> set[str]:
        """
        获取在指定时间范围内处于ST状态的股票代码集合。
        使用缓存机制避免频繁调用API。

        Args:
            start_date (str): 开始日期，格式YYYYMMDD
            end_date (str): 结束日期，格式YYYYMMDD

        Returns:
            Set[str]: ST股票代码集合
        """
        # 创建基于时间范围的唯一缓存键
        cache_key = f"st_stocks_{start_date}_{end_date}"

        # 尝试从缓存加载（现在会检查有效期）
        cached_data = self._load_from_cache(cache_key)
        if cached_data is not None:
            logger.info(f"[ST过滤] 从缓存加载ST股票列表（在有效期内）")
            return cached_data

        logger.info(f"[ST过滤] 获取时间范围 {start_date} 至 {end_date} 内的ST股票列表")
        st_stocks = set()

        try:
            # 一次性获取所有股票在指定时间范围内的名称变更记录
            df_all_changes = self.pro.namechange(
                start_date=start_date,
                end_date=end_date,
                fields='ts_code,name,start_date,end_date,change_reason'
            )

            if df_all_changes is None or df_all_changes.empty:
                logger.warning("[ST过滤] 未获取到名称变更记录")
                return st_stocks

            # 筛选出ST相关的变更记录
            st_patterns = ['ST', '*ST', 'SST']
            escaped_patterns = [re.escape(pattern) for pattern in st_patterns]
            st_conditions = df_all_changes['change_reason'].str.contains('|'.join(escaped_patterns), na=False)
            st_df = df_all_changes[st_conditions]

            if not st_df.empty:
                # 提取所有ST股票的代码
                st_stocks = set(st_df['ts_code'].unique())
                logger.info(f"[ST过滤] 发现 {len(st_stocks)} 只ST/*ST股票")
            else:
                logger.info("[ST过滤] 未发现ST/*ST股票")

            # 保存到缓存（现在会附带时间戳）
            self._save_to_cache(cache_key, st_stocks)

        except Exception as e:
            logger.error(f"[ST过滤] 获取ST股票列表时发生错误: {e}")

        return st_stocks

    def _fetch_from_tushare(self, stock_code: str, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        """
        从Tushare API获取单只股票的原始日线数据。
        返回包含复权因子等原始字段的DataFrame。
        """
        logger.info(
            f"[API] 正在从Tushare获取股票 {stock_code} 的数据, 时间范围: {start_date} 至 {end_date}...")  # 日志增加时间范围

        try:
            # 注意频率限制，适当延迟
            # time.sleep(0.2)  # 根据你的Tushare积分等级调整延迟时间

            # 1. 获取日线行情数据
            df_daily = self.pro.daily(
                ts_code=stock_code,
                start_date=start_date,
                end_date=end_date,
                fields='ts_code,trade_date,open,high,low,close,pre_close,change,pct_chg,vol,amount'
            )
            logger.debug(f"Tushare API返回的日线数据形状: {df_daily.shape}")  # 直接打印DataFrame的形状
            if df_daily is None or df_daily.empty:
                logger.warning(f"从Tushare获取的 {stock_code} 日线数据为空。")
                return None

            # 2. 获取每日指标数据（包含换手率、市盈率、市净率等）
            df_daily_basic = self.pro.daily_basic(
                ts_code=stock_code,
                start_date=start_date,
                end_date=end_date,
                fields='ts_code,trade_date,turnover_rate,turnover_rate_f,volume_ratio,pe,pe_ttm,pb,ps,ps_ttm,dv_ratio,dv_ttm,total_share,float_share,free_share,total_mv,circ_mv'
            )

            # 3. 合并数据（基于股票代码和交易日期）
            if df_daily_basic is not None and not df_daily_basic.empty:
                # 合并行情数据和每日指标数据
                df_merged = pd.merge(df_daily, df_daily_basic, on=['ts_code', 'trade_date'], how='left')
                logger.debug(f"成功合并股票 {stock_code} 的行情数据和指标数据")
            else:
                logger.warning(f"股票 {stock_code} 的每日指标数据为空，仅使用行情数据。")
                df_merged = df_daily.copy()
                # 为缺失的指标列填充空值，保持数据结构一致
                indicator_cols = ['turnover_rate', 'turnover_rate_f', 'volume_ratio', 'pe', 'pe_ttm', 'pb', 'ps',
                                  'ps_ttm',
                                  'dv_ratio', 'dv_ttm', 'total_share', 'float_share', 'free_share', 'total_mv',
                                  'circ_mv']
                for col in indicator_cols:
                    df_merged[col] = None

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
        智能获取单只股票的原始数据，使用缓存机制并过滤ST股票。

        策略：
        1. 检查是否为ST股票，如果是则跳过
        2. 检查缓存中是否有有效数据
        3. 根据配置策略决定数据来源（本地文件或API）
        4. 将API获取的数据保存到缓存
        """
        # 1. 先检查是否为ST股票
        st_stocks = self._get_st_stocks(start_date, end_date)
        if stock_code in st_stocks:
            logger.warning(f"股票 {stock_code} 在时间范围 {start_date}-{end_date} 内处于ST状态，跳过获取")
            return None

        # 生成缓存键
        cache_key = self._get_cache_key(stock_code, start_date, end_date)

        # 2. 检查缓存中是否有有效数据
        cached_data = self._load_from_cache(cache_key)
        if cached_data is not None:
            logger.info(f"从缓存加载股票 {stock_code} 的数据")
            return cached_data

        # 3. 根据配置策略获取数据
        # 策略1: 如果配置为只使用本地数据，则尝试从本地加载
        if self.data_source_mode.lower() == 'local':
            local_data = self._load_raw_data(stock_code)
            if local_data is not None:
                # 保存到缓存以供后续使用
                self._save_to_cache(cache_key, local_data)
                return local_data
            else:
                logger.warning(f"配置为仅使用本地数据，但未找到股票 {stock_code} 的本地数据文件。")
                return None

        # 策略2: 如果配置为混合模式（mixed），先检查本地是否存在
        local_data = self._load_raw_data(stock_code)
        if local_data is not None:
            # 保存到缓存以供后续使用
            self._save_to_cache(cache_key, local_data)
            return local_data

        # 策略3: 本地不存在或配置为API优先，则从Tushare获取
        if self.data_source_mode.lower() in ['api', 'mixed']:
            api_data = self._fetch_from_tushare(stock_code, start_date, end_date)
            if api_data is not None:
                # 获取成功后，保存到本地原始数据文件和缓存
                self._save_raw_data(stock_code, api_data)
                self._save_to_cache(cache_key, api_data)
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


# 创建全局数据管理器实例
data_manager = DataManager()