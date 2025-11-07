import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)

class TimeSeriesVisualizer:
    """Class for creating visualizations of time series data and anomalies."""
    
    def __init__(self, figsize: Tuple[int, int] = (12, 6)):
        """Initialize TimeSeriesVisualizer.
        
        Args:
            figsize (Tuple[int, int]): Default figure size for plots
        """
        self.figsize = figsize
        sns.set_style("whitegrid")  # Use seaborn's style this way instead
        
    def plot_time_series(self,
                        data: pd.DataFrame,
                        timestamp_column: str,
                        value_columns: List[str],
                        title: str = "Time Series Plot",
                        anomalies: Optional[pd.DataFrame] = None) -> None:
        """Plot time series data with optional anomaly highlighting.
        
        Args:
            data (pd.DataFrame): Time series data
            timestamp_column (str): Name of timestamp column
            value_columns (List[str]): Names of columns to plot
            title (str): Plot title
            anomalies (pd.DataFrame, optional): DataFrame with anomaly indicators
        """
        try:
            plt.figure(figsize=self.figsize)
            
            # Plot each value column
            for column in value_columns:
                # Use index if timestamp_column is None or matches index name
                x_values = data.index if timestamp_column in [None, data.index.name] else data[timestamp_column]
                plt.plot(x_values,
                        data[column],
                        label=column,
                        alpha=0.7)
                
                # Highlight anomalies if provided
                if anomalies is not None and column in anomalies.columns:
                    anomaly_points = data[anomalies[column] == 1]
                    plt.scatter(anomaly_points.index if timestamp_column in [None, data.index.name] else anomaly_points[timestamp_column],
                              anomaly_points[column],
                              color='red',
                              label=f'{column} Anomalies',
                              alpha=0.5)
            
            plt.title(title)
            plt.xlabel('Timestamp')
            plt.ylabel('Value')
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            
            logger.info(f"Successfully created time series plot for {len(value_columns)} columns")
            plt.show()
            
        except Exception as e:
            logger.error(f"Error creating time series plot: {str(e)}")
            raise
            
    def plot_feature_distributions(self,
                                 data: pd.DataFrame,
                                 features: List[str],
                                 n_cols: int = 3) -> None:
        """Plot distribution of features.
        
        Args:
            data (pd.DataFrame): Data containing features
            features (List[str]): List of feature names to plot
            n_cols (int): Number of columns in subplot grid
        """
        try:
            n_features = len(features)
            n_rows = (n_features + n_cols - 1) // n_cols
            
            fig, axes = plt.subplots(n_rows, n_cols,
                                   figsize=(5*n_cols, 4*n_rows))
            axes = axes.flatten()
            
            for i, feature in enumerate(features):
                sns.histplot(data=data, x=feature, ax=axes[i])
                axes[i].set_title(f'Distribution of {feature}')
                
            # Remove empty subplots
            for j in range(i + 1, len(axes)):
                fig.delaxes(axes[j])
                
            plt.tight_layout()
            
            logger.info(f"Successfully created distribution plots for {len(features)} features")
            plt.show()
            
        except Exception as e:
            logger.error(f"Error creating feature distribution plots: {str(e)}")
            raise
            
    def plot_correlation_matrix(self,
                              data: pd.DataFrame,
                              features: List[str],
                              title: str = "Feature Correlation Matrix") -> None:
        """Plot correlation matrix of features.
        
        Args:
            data (pd.DataFrame): Data containing features
            features (List[str]): List of feature names to include
            title (str): Plot title
        """
        try:
            plt.figure(figsize=self.figsize)
            
            correlation_matrix = data[features].corr()
            sns.heatmap(correlation_matrix,
                       annot=True,
                       cmap='coolwarm',
                       center=0,
                       fmt='.2f')
            
            plt.title(title)
            plt.tight_layout()
            
            logger.info("Successfully created correlation matrix plot")
            plt.show()
            
        except Exception as e:
            logger.error(f"Error creating correlation matrix plot: {str(e)}")
            raise
            
    def plot_anomaly_scores(self,
                           scores: np.ndarray,
                           threshold: Optional[float] = None,
                           title: str = "Anomaly Scores Distribution") -> None:
        """Plot distribution of anomaly scores.
        
        Args:
            scores (np.ndarray): Array of anomaly scores
            threshold (float, optional): Anomaly threshold value
            title (str): Plot title
        """
        try:
            plt.figure(figsize=self.figsize)
            
            sns.histplot(scores, bins=50)
            
            if threshold is not None:
                plt.axvline(x=threshold,
                           color='r',
                           linestyle='--',
                           label=f'Threshold: {threshold:.2f}')
                
            plt.title(title)
            plt.xlabel('Anomaly Score')
            plt.ylabel('Count')
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            
            logger.info("Successfully created anomaly scores plot")
            plt.show()
            
        except Exception as e:
            logger.error(f"Error creating anomaly scores plot: {str(e)}")
            raise
            
    def plot_metrics(self,
                    metrics: dict,
                    title: str = "Model Performance Metrics") -> None:
        """Plot model performance metrics.
        
        Args:
            metrics (dict): Dictionary of metric names and values
            title (str): Plot title
        """
        try:
            plt.figure(figsize=self.figsize)
            
            # Create bar plot
            plt.bar(metrics.keys(), metrics.values())
            
            plt.title(title)
            plt.ylabel('Score')
            plt.xticks(rotation=45)
            plt.grid(True, axis='y')
            
            # Add value labels on top of bars
            for i, v in enumerate(metrics.values()):
                plt.text(i, v, f'{v:.3f}',
                        ha='center',
                        va='bottom')
                
            plt.tight_layout()
            
            logger.info("Successfully created metrics plot")
            plt.show()
            
        except Exception as e:
            logger.error(f"Error creating metrics plot: {str(e)}")
            raise