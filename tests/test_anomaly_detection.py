import pytest
import pandas as pd
import numpy as np
from datetime import datetime
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.data_loader import DataLoader
from src.features.feature_engineer import FeatureEngineer
from src.models.anomaly_detectors import IsolationForestDetector, AutoencoderDetector

@pytest.fixture
def sample_data():
    """Create sample time series data for testing."""
    dates = pd.date_range(start='2025-01-01', periods=100, freq='5min')
    data = pd.DataFrame({
        'sensor_1': np.random.normal(20, 2, 100),
        'sensor_2': np.random.normal(25, 3, 100),
        'sensor_1_anomaly': np.random.choice([0, 1], 100, p=[0.9, 0.1]),
        'sensor_2_anomaly': np.random.choice([0, 1], 100, p=[0.9, 0.1])
    }, index=dates)
    return data

def test_data_loader(tmp_path):
    """Test DataLoader functionality."""
    # Create a temporary CSV file
    data = pd.DataFrame({
        'sensor_1': [1, 2, 3],
        'sensor_2': [4, 5, 6]
    })
    csv_path = tmp_path / "test.csv"
    data.to_csv(csv_path)
    
    # Test loading data
    loader = DataLoader(str(csv_path))
    loaded_data = loader.load_data()
    assert isinstance(loaded_data, pd.DataFrame)
    assert len(loaded_data) == 3
    
    # Test handling missing values
    data_with_nan = data.copy()
    data_with_nan.loc[1, 'sensor_1'] = np.nan
    data_with_nan.to_csv(csv_path)
    
    loader = DataLoader(str(csv_path))
    loaded_data = loader.load_data()
    cleaned_data = loader.handle_missing_values(strategy='interpolate')
    assert not cleaned_data.isnull().any().any()

def test_feature_engineer(sample_data):
    """Test FeatureEngineer functionality."""
    engineer = FeatureEngineer(sample_data, timestamp_column=sample_data.index.name)
    
    # Test time features
    data_with_time = engineer.add_time_features()
    assert 'hour' in data_with_time.columns
    assert 'day' in data_with_time.columns
    
    # Test rolling features
    data_with_rolling = engineer.add_rolling_features(
        columns=['sensor_1', 'sensor_2'],
        windows=[5],
        functions=['mean', 'std']
    )
    assert 'sensor_1_rolling_mean_5' in data_with_rolling.columns
    assert 'sensor_2_rolling_std_5' in data_with_rolling.columns
    
    # Test lag features
    data_with_lags = engineer.add_lag_features(
        columns=['sensor_1', 'sensor_2'],
        lags=[1, 2]
    )
    assert 'sensor_1_lag_1' in data_with_lags.columns
    assert 'sensor_2_lag_2' in data_with_lags.columns
    
    # Test scaling
    data_scaled = engineer.scale_features(
        columns=['sensor_1', 'sensor_2'],
        method='standard'
    )
    assert 'sensor_1_scaled' in data_scaled.columns
    assert abs(data_scaled['sensor_1_scaled'].mean()) < 0.01  # Close to 0
    assert abs(data_scaled['sensor_1_scaled'].std() - 1) < 0.01  # Close to 1

def test_isolation_forest(sample_data):
    """Test IsolationForestDetector functionality."""
    # Prepare data
    X = sample_data[['sensor_1', 'sensor_2']].values
    
    # Initialize and fit model
    detector = IsolationForestDetector(contamination=0.1)
    detector.fit(X)
    
    # Test predictions
    predictions = detector.predict(X)
    assert len(predictions) == len(X)
    assert set(predictions).issubset({-1, 1})  # Check valid predictions
    
    # Test decision function
    scores = detector.decision_function(X)
    assert len(scores) == len(X)

def test_autoencoder(sample_data):
    """Test AutoencoderDetector functionality."""
    # Prepare data
    X = sample_data[['sensor_1', 'sensor_2']].values
    
    # Initialize model
    detector = AutoencoderDetector(input_dim=2, encoding_dim=1)
    
    # Test training
    history = detector.fit(X, epochs=2)  # Small number of epochs for testing
    assert isinstance(history, dict)
    assert 'loss' in history
    
    # Test predictions
    predictions, scores = detector.predict(X)
    assert len(predictions) == len(X)
    assert len(scores) == len(X)
    assert set(predictions).issubset({0, 1})  # Check valid predictions

if __name__ == '__main__':
    pytest.main([__file__])