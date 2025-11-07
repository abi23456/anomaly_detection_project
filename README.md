# Time Series Anomaly Detection for IoT Sensors

This project implements an end-to-end machine learning solution for detecting anomalies in IoT sensor data from manufacturing equipment.

## Project Structure

```
anomaly_detection_project/
├── src/                    # Source code
│   ├── data/              # Data loading and preprocessing
│   ├── features/          # Feature engineering
│   ├── models/            # Anomaly detection models
│   ├── utils/             # Utility functions
│   └── visualization/     # Plotting and visualization
├── notebooks/             # Jupyter notebooks for analysis
├── tests/                 # Unit tests
├── data/                  # Data storage
├── docs/                  # Documentation
└── config/                # Configuration files
```

## Setup and Installation

1. Clone the repository
2. Create a virtual environment:
   ```powershell
   # Create virtual environment
   python -m venv .venv
   
   # Activate virtual environment
   # On Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # On Windows Command Prompt:
   .\.venv\Scripts\activate.bat
   # On Unix or MacOS:
   source .venv/bin/activate
   ```
3. Install dependencies:
   ```powershell
   pip install numpy pandas scikit-learn tensorflow torch matplotlib seaborn jupyter notebook pytest black flake8 python-dotenv tqdm statsmodels plotly pyyaml
   ```

## Running the Project

1. Start Jupyter Notebook:
   ```powershell
   jupyter notebook
   ```

2. Navigate to `notebooks/anomaly_detection.ipynb` in the Jupyter interface.

3. Run the notebook cells in sequence to:
   - Generate synthetic sensor data (or load your own data)
   - Perform data preprocessing and feature engineering
   - Train and evaluate anomaly detection models
   - View visualizations and results

4. For custom data:
   - Place your sensor data files in the `data/` directory
   - Update the data loading section in the notebook
   - Adjust feature engineering parameters if needed
   - Modify model hyperparameters in `config/config.yaml`

5. Running tests:
   ```powershell
   pytest tests/
   ```

## Project Structure and Components

- `notebooks/anomaly_detection.ipynb`: Main analysis notebook
- `src/`: Source code modules
  - `data/`: Data loading and preprocessing
  - `features/`: Feature engineering
  - `models/`: Anomaly detection models
  - `utils/`: Helper functions
  - `visualization/`: Plotting utilities
- `config/config.yaml`: Configuration settings
- `tests/`: Unit tests
- `docs/summary.md`: Detailed project documentation

## Outputs

The project generates:
1. Trained models saved in the project directory
2. Visualization plots in the notebook
3. Performance metrics and evaluation results
4. Analysis report in `docs/`

## Troubleshooting

1. If you encounter memory errors:
   - Reduce the data size in the notebook
   - Adjust batch sizes in `config/config.yaml`
   - Use smaller sliding windows for feature engineering

2. For GPU acceleration:
   - Ensure CUDA is properly installed
   - Check TensorFlow/PyTorch GPU support
   - Monitor GPU memory usage

3. Common issues:
   - Missing dependencies: Run pip install for the specific package
   - Notebook kernel issues: Try "Restart & Run All"
   - Data loading errors: Check file paths and formats

## Features

- Data preprocessing and cleaning
- Feature engineering for time series data
- Two anomaly detection approaches:
  1. Statistical/Unsupervised method
  2. Deep Learning based method
- Comprehensive evaluation metrics
- Visualization tools for anomaly detection

## Documentation

See the `docs/` directory for detailed documentation including:
- Problem understanding and approach
- Feature engineering rationale
- Model selection and comparison
- Key findings and business insights
- Limitations and future improvements

## Testing

Run tests using:
```bash
python -m pytest tests/
```

## License
