import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from typing import Tuple, Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)

class IsolationForestDetector:
    """Anomaly detection using Isolation Forest algorithm."""
    
    def __init__(self,
                 contamination: float = 0.1,
                 random_state: int = 42,
                 **kwargs):
        """Initialize IsolationForestDetector.
        
        Args:
            contamination (float): Expected proportion of outliers
            random_state (int): Random seed for reproducibility
            **kwargs: Additional parameters for IsolationForest
        """
        self.model = IsolationForest(
            contamination=contamination,
            random_state=random_state,
            **kwargs
        )
        self.scaler = StandardScaler()
        
    def fit(self, X: np.ndarray) -> 'IsolationForestDetector':
        """Fit the model to training data.
        
        Args:
            X (np.ndarray): Training data
            
        Returns:
            IsolationForestDetector: Fitted model
        """
        try:
            # Scale the data
            X_scaled = self.scaler.fit_transform(X)
            
            # Fit the model
            self.model.fit(X_scaled)
            
            logger.info("Successfully fit Isolation Forest model")
            return self
            
        except Exception as e:
            logger.error(f"Error fitting Isolation Forest model: {str(e)}")
            raise
            
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict anomalies in data.
        
        Args:
            X (np.ndarray): Data to predict on
            
        Returns:
            np.ndarray: Array of predictions (-1 for anomalies, 1 for normal)
        """
        try:
            # Scale the data
            X_scaled = self.scaler.transform(X)
            
            # Make predictions
            predictions = self.model.predict(X_scaled)
            
            logger.info("Successfully made predictions with Isolation Forest")
            return predictions
            
        except Exception as e:
            logger.error(f"Error making predictions with Isolation Forest: {str(e)}")
            raise
            
    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Get anomaly scores for data points.
        
        Args:
            X (np.ndarray): Data to score
            
        Returns:
            np.ndarray: Array of anomaly scores
        """
        try:
            # Scale the data
            X_scaled = self.scaler.transform(X)
            
            # Get anomaly scores
            scores = self.model.decision_function(X_scaled)
            
            logger.info("Successfully computed anomaly scores with Isolation Forest")
            return scores
            
        except Exception as e:
            logger.error(f"Error computing anomaly scores: {str(e)}")
            raise


class AutoencoderDetector:
    """Anomaly detection using Autoencoder neural network."""
    
    def __init__(self,
                 input_dim: int,
                 encoding_dim: int = 10,
                 activation: str = 'relu',
                 learning_rate: float = 0.001):
        """Initialize AutoencoderDetector.
        
        Args:
            input_dim (int): Input dimension
            encoding_dim (int): Size of the encoding layer
            activation (str): Activation function to use
            learning_rate (float): Learning rate for optimization
        """
        self.input_dim = input_dim
        self.encoding_dim = encoding_dim
        self.activation = activation
        self.learning_rate = learning_rate
        self.scaler = StandardScaler()
        self.model = self._build_model()
        self.threshold = None
        
    def _build_model(self) -> tf.keras.Model:
        """Build the autoencoder model architecture.
        
        Returns:
            tf.keras.Model: Compiled autoencoder model
        """
        try:
            # Encoder
            input_layer = tf.keras.layers.Input(shape=(self.input_dim,))
            encoder = tf.keras.layers.Dense(
                self.encoding_dim * 2,
                activation=self.activation
            )(input_layer)
            encoder = tf.keras.layers.Dense(
                self.encoding_dim,
                activation=self.activation
            )(encoder)
            
            # Decoder
            decoder = tf.keras.layers.Dense(
                self.encoding_dim * 2,
                activation=self.activation
            )(encoder)
            decoder = tf.keras.layers.Dense(
                self.input_dim,
                activation='linear'
            )(decoder)
            
            # Create and compile model
            autoencoder = tf.keras.Model(input_layer, decoder)
            autoencoder.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=self.learning_rate),
                loss='mse'
            )
            
            logger.info("Successfully built autoencoder model")
            return autoencoder
            
        except Exception as e:
            logger.error(f"Error building autoencoder model: {str(e)}")
            raise
            
    def fit(self,
            X: np.ndarray,
            epochs: int = 50,
            batch_size: int = 32,
            validation_split: float = 0.1,
            threshold_percentile: float = 95) -> Dict[str, Any]:
        """Fit the autoencoder model to training data.
        
        Args:
            X (np.ndarray): Training data
            epochs (int): Number of training epochs
            batch_size (int): Batch size for training
            validation_split (float): Proportion of data for validation
            threshold_percentile (float): Percentile for anomaly threshold
            
        Returns:
            Dict[str, Any]: Training history
        """
        try:
            # Scale the data
            X_scaled = self.scaler.fit_transform(X)
            
            # Train the model
            history = self.model.fit(
                X_scaled, X_scaled,
                epochs=epochs,
                batch_size=batch_size,
                validation_split=validation_split,
                verbose=1
            )
            
            # Compute reconstruction error threshold
            reconstructed = self.model.predict(X_scaled)
            errors = np.mean(np.square(X_scaled - reconstructed), axis=1)
            self.threshold = np.percentile(errors, threshold_percentile)
            
            logger.info("Successfully trained autoencoder model")
            return history.history
            
        except Exception as e:
            logger.error(f"Error training autoencoder model: {str(e)}")
            raise
            
    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Predict anomalies in data.
        
        Args:
            X (np.ndarray): Data to predict on
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: Predictions and anomaly scores
        """
        try:
            if self.threshold is None:
                raise ValueError("Model must be fit before making predictions")
                
            # Scale the data
            X_scaled = self.scaler.transform(X)
            
            # Get reconstructions and compute errors
            reconstructed = self.model.predict(X_scaled)
            errors = np.mean(np.square(X_scaled - reconstructed), axis=1)
            
            # Classify based on threshold
            predictions = (errors > self.threshold).astype(int)
            
            logger.info("Successfully made predictions with autoencoder")
            return predictions, errors
            
        except Exception as e:
            logger.error(f"Error making predictions with autoencoder: {str(e)}")
            raise