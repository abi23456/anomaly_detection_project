import pandas as pd
import numpy as np
from typing import List, Optional
from statsmodels.tsa.seasonal import seasonal_decompose
import logging

logger = logging.getLogger(__name__)

class FeatureEngineer:
    """Class for creating features from time series data."""
    
    def __init__(self, data: pd.DataFrame, timestamp_column: str):
        """Initialize FeatureEngineer with data.
        
        Args:
            data (pd.DataFrame): Input time series data
            timestamp_column (str): Name of the timestamp column
        """
        self.data = data.copy()
        self.timestamp_column = timestamp_column
        
    def add_time_features(self) -> pd.DataFrame:
        """Add time-based features from timestamp column.
        
        Returns:
            pd.DataFrame: DataFrame with added time features
        """
        try:
            # Get timestamps from either index or column
            timestamps = self.data.index if self.timestamp_column in [None, self.data.index.name] else self.data[self.timestamp_column]
            
            # Convert to datetime if needed
            if not pd.api.types.is_datetime64_any_dtype(timestamps):
                timestamps = pd.to_datetime(timestamps)
            
            # Extract time components
            self.data['hour'] = timestamps.hour
            self.data['day'] = timestamps.day
            self.data['day_of_week'] = timestamps.dayofweek
            self.data['month'] = timestamps.month
            
            # Add cyclical features
            self.data['hour_sin'] = np.sin(2 * np.pi * self.data['hour'] / 24)
            self.data['hour_cos'] = np.cos(2 * np.pi * self.data['hour'] / 24)
            self.data['day_sin'] = np.sin(2 * np.pi * self.data['day_of_week'] / 7)
            self.data['day_cos'] = np.cos(2 * np.pi * self.data['day_of_week'] / 7)
            
            logger.info("Successfully added time features")
            return self.data
            
        except Exception as e:
            logger.error(f"Error adding time features: {str(e)}")
            raise
            
    def add_rolling_features(self,
                            columns: List[str],
                            windows: List[int] = [5, 10, 20],
                            functions: List[str] = ['mean', 'std', 'min', 'max']
                            ) -> pd.DataFrame:
        """Add rolling window statistics as features.
        
        Args:
            columns (List[str]): Columns to compute rolling features for
            windows (List[int]): Window sizes for rolling calculations
            functions (List[str]): Statistical functions to apply
            
        Returns:
            pd.DataFrame: DataFrame with added rolling features
        """
        try:
            for col in columns:
                for window in windows:
                    for func in functions:
                        feature_name = f"{col}_rolling_{func}_{window}"
                        self.data[feature_name] = getattr(
                            self.data[col].rolling(window=window), func)()
                        
            logger.info("Successfully added rolling features")
            return self.data
            
        except Exception as e:
            logger.error(f"Error adding rolling features: {str(e)}")
            raise
            
    def add_lag_features(self,
                        columns: List[str],
                        lags: List[int] = [1, 3, 5, 10]
                        ) -> pd.DataFrame:
        """Add lagged values as features.
        
        Args:
            columns (List[str]): Columns to compute lag features for
            lags (List[int]): Lag periods to use
            
        Returns:
            pd.DataFrame: DataFrame with added lag features
        """
        try:
            for col in columns:
                for lag in lags:
                    feature_name = f"{col}_lag_{lag}"
                    self.data[feature_name] = self.data[col].shift(lag)
                    
            logger.info("Successfully added lag features")
            return self.data
            
        except Exception as e:
            logger.error(f"Error adding lag features: {str(e)}")
            raise
            
    def add_seasonal_features(self,
                            columns: List[str],
                            period: Optional[int] = None
                            ) -> pd.DataFrame:
        """Add seasonal decomposition features.
        
        Args:
            columns (List[str]): Columns to compute seasonal features for
            period (int, optional): Period for seasonal decomposition
            
        Returns:
            pd.DataFrame: DataFrame with added seasonal features
        """
        try:
            for col in columns:
                # Perform seasonal decomposition
                decomposition = seasonal_decompose(
                    self.data[col],
                    period=period if period else 1,
                    extrapolate_trend='freq'
                )
                
                # Add components as features
                self.data[f"{col}_trend"] = decomposition.trend
                self.data[f"{col}_seasonal"] = decomposition.seasonal
                self.data[f"{col}_residual"] = decomposition.resid
                
            logger.info("Successfully added seasonal features")
            return self.data
            
        except Exception as e:
            logger.error(f"Error adding seasonal features: {str(e)}")
            raise
            
    def scale_features(self,
                      columns: List[str],
                      method: str = 'standard'
                      ) -> pd.DataFrame:
        """Scale features using specified method.
        
        Args:
            columns (List[str]): Columns to scale
            method (str): Scaling method ('standard' or 'minmax')
            
        Returns:
            pd.DataFrame: DataFrame with scaled features
        """
        try:
            if method == 'standard':
                for col in columns:
                    mean = self.data[col].mean()
                    std = self.data[col].std()
                    self.data[f"{col}_scaled"] = (self.data[col] - mean) / std
                    
            elif method == 'minmax':
                for col in columns:
                    min_val = self.data[col].min()
                    max_val = self.data[col].max()
                    self.data[f"{col}_scaled"] = (self.data[col] - min_val) / (max_val - min_val)
                    
            else:
                raise ValueError(f"Unsupported scaling method: {method}")
                
            logger.info(f"Successfully scaled features using {method} scaling")
            return self.data
            
        except Exception as e:
            logger.error(f"Error scaling features: {str(e)}")
            raise