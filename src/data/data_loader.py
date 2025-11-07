import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Tuple
import logging

logger = logging.getLogger(__name__)

class DataLoader:
    """Class for loading and preprocessing time series data."""
    
    def __init__(self, data_path: str):
        """Initialize DataLoader with path to data file.
        
        Args:
            data_path (str): Path to the data file
        """
        self.data_path = Path(data_path)
        self.data = None
        
    def load_data(self) -> pd.DataFrame:
        """Load data from file.
        
        Returns:
            pd.DataFrame: Loaded data
        """
        try:
            if self.data_path.suffix == '.csv':
                self.data = pd.read_csv(self.data_path)
            elif self.data_path.suffix in ['.xls', '.xlsx']:
                self.data = pd.read_excel(self.data_path)
            else:
                raise ValueError(f"Unsupported file format: {self.data_path.suffix}")
                
            logger.info(f"Successfully loaded data from {self.data_path}")
            return self.data
            
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            raise
            
    def handle_missing_values(self, strategy: str = 'interpolate') -> pd.DataFrame:
        """Handle missing values in the dataset.
        
        Args:
            strategy (str): Strategy to handle missing values
                          ('interpolate', 'drop', or 'fill')
                          
        Returns:
            pd.DataFrame: DataFrame with handled missing values
        """
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
            
        try:
            if strategy == 'interpolate':
                # Prefer time-weighted interpolation when the index is a DatetimeIndex.
                # Fall back to linear interpolation for non-datetime indices.
                try:
                    if isinstance(self.data.index, pd.DatetimeIndex):
                        self.data = self.data.interpolate(method='time')
                    else:
                        self.data = self.data.interpolate(method='linear')
                except Exception as e:
                    logger.warning(f"Time interpolation failed, falling back to linear: {e}")
                    self.data = self.data.interpolate(method='linear')
            elif strategy == 'drop':
                self.data = self.data.dropna()
            elif strategy == 'fill':
                self.data = self.data.fillna(self.data.mean())
            else:
                raise ValueError(f"Unsupported strategy: {strategy}")
                
            logger.info(f"Successfully handled missing values using {strategy} strategy")
            return self.data
            
        except Exception as e:
            logger.error(f"Error handling missing values: {str(e)}")
            raise
            
    def remove_outliers(self, 
                       columns: Optional[list] = None,
                       method: str = 'zscore',
                       threshold: float = 3.0) -> pd.DataFrame:
        """Remove outliers from specified columns.
        
        Args:
            columns (list): List of columns to check for outliers
            method (str): Method to detect outliers ('zscore' or 'iqr')
            threshold (float): Threshold for outlier detection
            
        Returns:
            pd.DataFrame: DataFrame with outliers removed
        """
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
            
        if columns is None:
            columns = self.data.select_dtypes(include=[np.number]).columns
            
        try:
            if method == 'zscore':
                z_scores = np.abs(self.data[columns].transform(
                    lambda x: (x - x.mean()) / x.std()))
                self.data = self.data[z_scores.max(axis=1) < threshold]
            
            elif method == 'iqr':
                Q1 = self.data[columns].quantile(0.25)
                Q3 = self.data[columns].quantile(0.75)
                IQR = Q3 - Q1
                self.data = self.data[~((self.data[columns] < (Q1 - 1.5 * IQR)) |
                                      (self.data[columns] > (Q3 + 1.5 * IQR))).any(axis=1)]
            else:
                raise ValueError(f"Unsupported method: {method}")
                
            logger.info(f"Successfully removed outliers using {method} method")
            return self.data
            
        except Exception as e:
            logger.error(f"Error removing outliers: {str(e)}")
            raise
            
    def split_data(self, 
                   test_size: float = 0.2,
                   shuffle: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Split data into train and test sets.
        
        Args:
            test_size (float): Proportion of data to use for testing
            shuffle (bool): Whether to shuffle the data before splitting
            
        Returns:
            Tuple[pd.DataFrame, pd.DataFrame]: Train and test sets
        """
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
            
        try:
            if shuffle:
                data = self.data.sample(frac=1).reset_index(drop=True)
            else:
                data = self.data
                
            split_idx = int(len(data) * (1 - test_size))
            train_data = data.iloc[:split_idx]
            test_data = data.iloc[split_idx:]
            
            logger.info(f"Successfully split data into train ({len(train_data)} samples) "
                       f"and test ({len(test_data)} samples) sets")
            return train_data, test_data
            
        except Exception as e:
            logger.error(f"Error splitting data: {str(e)}")
            raise