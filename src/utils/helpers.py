import numpy as np
import pandas as pd
from typing import Optional, List, Tuple, Dict, Any
import yaml
import logging
from pathlib import Path
import json

logger = logging.getLogger(__name__)

def load_config(config_path: str) -> dict:
    """Load configuration from YAML file.
    
    Args:
        config_path (str): Path to config file
        
    Returns:
        dict: Configuration dictionary
    """
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        logger.info(f"Successfully loaded configuration from {config_path}")
        return config
    except Exception as e:
        logger.error(f"Error loading configuration: {str(e)}")
        raise

def save_model_results(results: Dict[str, Any],
                      save_path: str,
                      model_name: str) -> None:
    """Save model results and metrics to JSON file.
    
    Args:
        results (Dict[str, Any]): Dictionary of results and metrics
        save_path (str): Directory to save results
        model_name (str): Name of the model
    """
    try:
        save_dir = Path(save_path)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        file_path = save_dir / f"{model_name}_results.json"
        with open(file_path, 'w') as f:
            json.dump(results, f, indent=4)
            
        logger.info(f"Successfully saved {model_name} results to {file_path}")
    except Exception as e:
        logger.error(f"Error saving model results: {str(e)}")
        raise

def evaluate_predictions(y_true: np.ndarray,
                       y_pred: np.ndarray,
                       scores: np.ndarray,
                       threshold: Optional[float] = None) -> Dict[str, float]:
    """Evaluate predictions using multiple metrics.
    
    Args:
        y_true (np.ndarray): True labels
        y_pred (np.ndarray): Predicted labels
        scores (np.ndarray): Anomaly scores
        threshold (float, optional): Custom threshold for scores
        
    Returns:
        Dict[str, float]: Dictionary of evaluation metrics
    """
    from sklearn.metrics import (precision_score, recall_score,
                               f1_score, roc_auc_score)
    
    try:
        # If threshold provided, recompute predictions
        if threshold is not None:
            y_pred = (scores > threshold).astype(int)
        
        # Compute metrics
        results = {
            'precision': precision_score(y_true, y_pred),
            'recall': recall_score(y_true, y_pred),
            'f1': f1_score(y_true, y_pred),
            'auc_roc': roc_auc_score(y_true, scores)
        }
        
        logger.info("Successfully computed evaluation metrics")
        return results
    
    except Exception as e:
        logger.error(f"Error computing evaluation metrics: {str(e)}")
        raise

def generate_report(data: pd.DataFrame,
                   metrics: Dict[str, float],
                   save_path: Optional[str] = None) -> str:
    """Generate a text report summarizing the analysis and results.
    
    Args:
        data (pd.DataFrame): Input data
        metrics (Dict[str, float]): Model performance metrics
        save_path (str, optional): Path to save report
        
    Returns:
        str: Generated report text
    """
    try:
        report = []
        
        # Data summary
        report.append("=== Data Summary ===")
        report.append(f"Time range: {data.index.min()} to {data.index.max()}")
        report.append(f"Number of samples: {len(data)}")
        report.append(f"Number of features: {data.shape[1]}")
        report.append(f"Missing values: {data.isnull().sum().sum()}")
        report.append("")
        
        # Performance metrics
        report.append("=== Model Performance ===")
        for metric, value in metrics.items():
            report.append(f"{metric}: {value:.3f}")
        report.append("")
        
        # Generate report text
        report_text = "\n".join(report)
        
        # Save if path provided
        if save_path:
            save_dir = Path(save_path)
            save_dir.mkdir(parents=True, exist_ok=True)
            
            file_path = save_dir / "analysis_report.txt"
            with open(file_path, 'w') as f:
                f.write(report_text)
            logger.info(f"Successfully saved report to {file_path}")
        
        return report_text
        
    except Exception as e:
        logger.error(f"Error generating report: {str(e)}")
        raise

def setup_logging(log_path: Optional[str] = None,
                 level: str = "INFO") -> None:
    """Set up logging configuration.
    
    Args:
        log_path (str, optional): Path to save log file
        level (str): Logging level
    """
    try:
        # Create formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        
        # Set up root logger
        root_logger = logging.getLogger()
        root_logger.setLevel(getattr(logging, level.upper()))
        
        # Always add console handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)
        
        # Add file handler if path provided
        if log_path:
            log_dir = Path(log_path).parent
            log_dir.mkdir(parents=True, exist_ok=True)
            
            file_handler = logging.FileHandler(log_path)
            file_handler.setFormatter(formatter)
            root_logger.addHandler(file_handler)
            
        logger.info("Successfully set up logging configuration")
        
    except Exception as e:
        print(f"Error setting up logging: {str(e)}")
        raise