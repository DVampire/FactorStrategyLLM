"""
Single Asset Dataset Module

This module provides a simplified dataset class for loading and processing
single asset price and feature data. The dataset concatenates price and feature
data into a single DataFrame without normalization/scaling.
"""

import os
import json
import pandas as pd
pd.set_option('display.max_columns', 100000)
pd.set_option('display.max_rows', 100000)

from typing import Dict, List, Any, Union
from datasets import load_dataset
from pandas import DataFrame
from copy import deepcopy
from pydantic import BaseModel, ConfigDict

from src.utils import get_tag_name
from src.registry import DATASET
from src.utils import assemble_project_path
from src.utils import get_start_end_timestamp, TimeLevel, TimeLevelFormat


@DATASET.register_module(force=True)
class SingleAssetDataset(BaseModel):
    """
    A simplified dataset class for single asset data.
    
    This dataset loads price and optional feature data for a single symbol,
    concatenates them into a single DataFrame, and provides sliding window
    access to historical data without any normalization/scaling.
    
    Attributes:
        symbol: The trading symbol (e.g., 'BTCUSDT', 'AAPL')
        data_path: Path to the data directory containing meta_info.json and data files
        enabled_data_configs: List of data source configurations to load
        history_timestamps: Number of historical timestamps in each sample window
        start_timestamp: Start timestamp for data filtering (optional)
        end_timestamp: End timestamp for data filtering (optional)
        level: Time level granularity (e.g., '1day', '1min')
    """
    
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")

    def __init__(self,
            symbol: str = None,
            data_path: str = None,
            enabled_data_configs: List[Dict[str, Any]] = None,
            history_timestamps: int = 64,
            start_timestamp: str = None,
            end_timestamp: str = None,
            level="1day",
            **kwargs
            ):
        """
        Initialize the SingleAssetDataset.
        
        Args:
            symbol: Trading symbol identifier
            data_path: Path to data directory
            enabled_data_configs: List of data source configs, each containing:
                - asset_name: Name of the asset
                - source: Data source name
                - data_type: 'price' or 'feature'
                - level: Time granularity level
            history_timestamps: Number of timestamps in each sample window
            start_timestamp: Start time for data filtering (format: 'YYYY-MM-DD HH:MM:SS')
            end_timestamp: End time for data filtering (format: 'YYYY-MM-DD HH:MM:SS')
            level: Time level string (e.g., '1day', '1min', '1hour')
        """
        super().__init__(**kwargs)

        self.symbol = symbol
        self.data_path = assemble_project_path(data_path)
        self.enabled_data_configs = enabled_data_configs
        self.history_timestamps = history_timestamps
        self.start_timestamp = start_timestamp
        self.end_timestamp = end_timestamp
        self.level = TimeLevel.from_string(level)
        self.level_format = TimeLevelFormat.from_string(level)

        # Load symbol metadata and data configuration
        self.symbol_metadata = self._load_symbol_metadata()
        self.data_config = self._parse_data_config()
        self.use_features = self.data_config.get("use_features", False)

        # Build combined dataframe and metadata
        self.data = self._build_combined_dataframe()
        self.metadata = self._build_dataset_metadata()

    def _load_symbol_metadata(self) -> Dict[str, Any]:
        """
        Load symbol metadata from meta_info.json file.
        
        Returns:
            Dictionary containing symbol-specific metadata information
            
        Raises:
            AssertionError: If symbol is not found in meta_info.json
        """
        meta_info_path = os.path.join(self.data_path, "meta_info.json")

        with open(meta_info_path) as f:
            meta_info = json.load(f)

        symbols_info = meta_info["symbols_info"]
        assert self.symbol in symbols_info, f"Symbol {self.symbol} not found in meta_info.json"
        symbol_info = symbols_info[self.symbol]

        return symbol_info

    def _parse_data_config(self) -> Dict[str, Any]:
        """
        Parse enabled_data_configs and build data configuration.
        
        Validates that exactly one price data source is configured and
        at most one feature data source is configured.
        
        Returns:
            Dictionary containing:
                - price_config: List with single price data configuration
                - feature_config: List with feature data configuration (empty if none)
                - use_features: Boolean indicating if features are enabled
                
        Raises:
            AssertionError: If price data is not exactly one or feature data is more than one
        """
        meta_info_path = os.path.join(self.data_path, "meta_info.json")

        with open(meta_info_path) as f:
            meta_info = json.load(f)

        available_tags = meta_info["tags"]

        # Parse each data configuration and validate tags
        parsed_configs = []
        for config_item in self.enabled_data_configs:
            asset_name = config_item.get("asset_name")
            source = config_item.get("source")
            data_type = config_item.get("data_type")
            level = config_item.get("level")

            tag = get_tag_name(
                assets_name=asset_name,
                source=source,
                data_type=data_type,
                level=level
            )
            assert tag in available_tags, f"Tag {tag} not found in meta_info.json"

            parsed_configs.append(dict(
                asset_name=asset_name,
                source=source,
                data_type=data_type,
                level=level,
                tag=tag
            ))

        # Separate price and feature configurations
        price_configs = [item for item in parsed_configs if item["data_type"] == "price"]
        feature_configs = [item for item in parsed_configs if item["data_type"] == "feature"]
        
        assert len(price_configs) == 1, "Exactly one price data source must be configured."
        assert len(feature_configs) <= 1, "At most one feature data source is allowed."

        use_features = len(feature_configs) > 0

        data_config = dict(
            price_config=price_configs,
            feature_config=feature_configs,
            use_features=use_features,
        )

        return data_config

    def _load_dataframe_from_files(self,
                        data_config: Union[Dict[str, Any], List[Dict[str, Any]]],
                        symbol: str = None
                        ) -> DataFrame:
        """
        Load DataFrame from JSONL files based on data configuration.
        
        Supports loading from a single file (Dict config) or multiple files (List config).
        Performs timestamp parsing, deduplication, sorting, and time-based filtering.
        
        Args:
            data_config: Single data configuration dict or list of configurations
            symbol: Symbol identifier for file naming
            
        Returns:
            DataFrame with timestamp as index, sorted chronologically
            
        Raises:
            ValueError: If data_config is not Dict or List, or if timestamps are not provided
        """
        start_time = pd.to_datetime(self.start_timestamp) \
            if self.start_timestamp else None
        end_time = pd.to_datetime(self.end_timestamp) \
            if self.end_timestamp else None

        # Load data from file(s)
        if isinstance(data_config, Dict):
            tag = data_config["tag"]
            file_path = os.path.join(self.data_path, tag, f"{symbol}.jsonl")
            df = load_dataset(
                "json",
                data_files=file_path,
            )['train'].to_pandas()
        elif isinstance(data_config, List):
            file_paths = [os.path.join(self.data_path, item["tag"],
                                       f"{symbol}.jsonl") for item in data_config]
            df = load_dataset(
                "json",
                data_files=file_paths,
            )['train'].to_pandas()
        else:
            raise ValueError("data_config must be a Dict or List of Dicts.")

        # Process timestamp column
        df["timestamp"] = pd.to_datetime(df["timestamp"], format='%Y-%m-%d %H:%M:%S', errors='coerce')
        df = df.drop_duplicates(subset=["timestamp"], keep="first")
        df = df.sort_values(by="timestamp")
        df.set_index("timestamp", inplace=True)

        # Filter by time range
        if start_time and end_time:
            df = df[(df.index >= start_time) & (df.index <= end_time)]
        elif start_time:
            df = df[(df.index >= start_time)]
        elif end_time:
            df = df.loc[(df.index <= end_time)]
        else:
            raise ValueError("At least one of start_timestamp or end_timestamp must be provided.")

        return df

    def _load_price_and_feature_dataframes(self) -> Dict[str, Any]:
        """
        Load price and feature DataFrames from configured data sources.
        
        Returns:
            Dictionary containing:
                - price_df: Price DataFrame
                - price_columns: Sorted list of price column names
                - feature_df: Feature DataFrame (None if not enabled)
                - feature_columns: Sorted list of feature column names (None if not enabled)
        """
        # Load price data
        price_config = self.data_config["price_config"][0]
        price_df = self._load_dataframe_from_files(price_config, self.symbol)
        price_columns = sorted(price_df.columns.tolist())
        price_df = price_df[price_columns]

        # Load feature data (if enabled)
        feature_df = None
        feature_columns = None
        if self.use_features:
            feature_config = self.data_config["feature_config"][0]
            feature_df = self._load_dataframe_from_files(feature_config, symbol=self.symbol)
            feature_columns = sorted(feature_df.columns.tolist())
            feature_df = feature_df[feature_columns]

        return dict(
            price_df=price_df,
            price_columns=price_columns,
            feature_df=feature_df,
            feature_columns=feature_columns,
        )

    def _build_combined_dataframe(self) -> Dict[str, Any]:
        """
        Build combined DataFrame by concatenating price and feature data.
        
        If features are enabled, concatenates price and feature DataFrames along columns.
        Removes rows with any NaN values after concatenation.
        
        Returns:
            Dictionary containing:
                - symbol: Symbol identifier
                - combined_df: Combined DataFrame (price + features)
                - price_columns: List of price column names
                - feature_columns: List of feature column names (None if not enabled)
        """
        dataframes = self._load_price_and_feature_dataframes()

        price_df = dataframes["price_df"]
        price_columns = dataframes["price_columns"]
        feature_df = dataframes["feature_df"]
        feature_columns = dataframes["feature_columns"]

        # Concatenate price and feature data
        if self.use_features and feature_df is not None:
            # Align indices and concatenate along columns
            combined_df = pd.concat([price_df, feature_df], axis=1)
            combined_df = combined_df.dropna()  # Remove rows with any NaN values
        else:
            combined_df = price_df

        return dict(
            symbol=self.symbol,
            combined_df=combined_df,
            price_columns=price_columns,
            feature_columns=feature_columns,
        )

    def _build_dataset_metadata(self) -> Dict[str, Any]:
        """
        Build dataset metadata including sample indices and window information.
        
        Creates sliding window indices for accessing historical data.
        Each sample contains a window of history_timestamps consecutive timestamps.
        
        Returns:
            Dictionary containing:
                - symbol: Symbol identifier
                - asset_info: Symbol metadata
                - shape: Shape information of combined DataFrame
                - columns: Column information (price, feature, all)
                - items: Dictionary mapping sample index to window information
                - length: Total number of samples
        """
        sample_count = 0
        combined_df = self.data["combined_df"]

        samples: Dict[int, Any] = {}
        for i in range(self.history_timestamps, len(combined_df)):
            sample_id = sample_count
            samples[sample_id] = {}

            # Extract window slice
            window_df = combined_df.iloc[i - self.history_timestamps: i]

            start_time = window_df.index[0]
            end_time = window_df.index[-1]
            start_time, end_time = get_start_end_timestamp(
                start_timestamp=start_time,
                end_timestamp=end_time,
                level=self.level
            )

            window_info = {
                "start_timestamp": start_time,
                "end_timestamp": end_time,
                "start_index": i - self.history_timestamps,
                "end_index": i - 1,
            }

            samples[sample_id] = {"window_info": window_info}
            sample_count += 1

        shape_info = dict(
            combined_df=combined_df.shape,
        )

        column_info = dict(
            price_columns=self.data["price_columns"],
            feature_columns=self.data["feature_columns"] if self.use_features else None,
            all_columns=list(combined_df.columns),
        )

        metadata = dict(
            symbol=self.symbol,
            asset_info=self.symbol_metadata,
            shape=shape_info,
            columns=column_info,
            items=samples,
            length=sample_count
        )

        return metadata

    def filter_by_timestamp(self,
            start_timestamp: str = None,
            end_timestamp: str = None,
            ):
        """
        Filter dataset to include only samples within the specified time range.
        
        Updates the dataset's data and metadata to contain only samples
        whose windows fall within the specified timestamp range.
        
        Args:
            start_timestamp: Start timestamp for filtering (format: 'YYYY-MM-DD HH:MM:SS')
            end_timestamp: End timestamp for filtering (format: 'YYYY-MM-DD HH:MM:SS')
        """
        start_time = pd.to_datetime(start_timestamp)
        end_time = pd.to_datetime(end_timestamp)

        # Find samples within the time range
        valid_samples = {}
        all_samples = self.metadata['items']
        for sample_id, sample_info in all_samples.items():
            window_start = sample_info["window_info"]["start_timestamp"]
            window_end = sample_info["window_info"]["end_timestamp"]

            if (window_end >= start_time and window_end <= end_time):
                valid_samples[sample_id] = {
                    "start_timestamp": window_start,
                    "end_timestamp": window_end,
                }

        # Get the earliest valid sample's start timestamp
        if not valid_samples:
            raise ValueError("No samples found in the specified time range.")
        
        earliest_sample_id = min(valid_samples.keys())
        filter_start_time = valid_samples[earliest_sample_id]["start_timestamp"]

        # Update data with filtered subset
        filtered_data = dict(
            combined_df=self._slice_dataframe_by_timestamp(
                self.data["combined_df"], filter_start_time, end_time),
        )
        self.data.update(filtered_data)
        self.metadata = self._build_dataset_metadata()

    def __str__(self):
        """Return string representation of the dataset."""
        info_str = f"{'-' * 50} SingleAssetDataset {'-' * 50}\n"
        info_str += f"- Symbol: {self.symbol}\n"
        info_str += f"- Length: {self.metadata['length']}\n"

        shape_str = "\n".join([f"\t{key}: {value}" for key, value in self.metadata["shape"].items()])
        info_str += f"- Shape: \n {shape_str}\n"

        columns_str = "\n".join([f"\t{key}: {value}" for key, value in self.metadata["columns"].items()])
        info_str += f"- Columns: \n{columns_str}\n"

        info_str += f"{'-' * 50} SingleAssetDataset {'-' * 50}\n"
        return info_str

    def __len__(self):
        """Return the number of samples in the dataset."""
        return self.metadata["length"]

    def _slice_dataframe_by_timestamp(self,
                      df: DataFrame,
                      start_timestamp: Any,
                      end_timestamp: Any) -> DataFrame:
        """
        Slice DataFrame to include only rows within the specified timestamp range.
        
        Args:
            df: DataFrame with timestamp index
            start_timestamp: Start timestamp (inclusive)
            end_timestamp: End timestamp (inclusive)
            
        Returns:
            Filtered DataFrame containing only rows within the time range
        """
        df_copy = deepcopy(df)
        df_copy = df_copy[(start_timestamp <= df_copy.index) & (df_copy.index <= end_timestamp)]
        return df_copy

    def __getitem__(self, idx: int) -> DataFrame:
        """
        Get a sample from the dataset.
        
        Args:
            idx: Sample index
            
        Returns:
            DataFrame containing price and feature columns for the sample window.
            The DataFrame has shape (history_timestamps, num_features).
        """
        sample_info = self.metadata['items'][idx]
        window_info = sample_info["window_info"]

        start_time = window_info["start_timestamp"]
        end_time = window_info["end_timestamp"]
        
        # Return the combined DataFrame slice (price + features)
        sample_df = self._slice_dataframe_by_timestamp(
            self.data["combined_df"], start_time, end_time)
        
        return sample_df

__all__ = [
    "SingleAssetDataset"
]
