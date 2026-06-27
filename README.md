# Thesis Project - Deep Learning to Identify the Spatio-Temporal Cascading Effects of Train Delays in a High-Density Network
This repository contains a machine learning project focused on multi-step train delay forecasting using Graph Attention Networks (GATv2) over a spatio-temporal graph. The model employs a causal k-step rollout strategy with specialized loss functions to predict both delay occurrence and magnitude.

## 📁 Project Structure

### Data Source
The raw data for this project —historical train arrival and departure events— can be downloaded from the public archives provided by Rijden De Treinen:
- **Data Download Link:** [`https://www.rijdendetreinen.nl/en/open-data/train-archive`](https://www.rijdendetreinen.nl/en/open-data/train-archive)

### Data Processing & Feature Engineering
- **`Data_Preprocessing.ipynb`** - Data cleaning, transformation, and preparation pipeline
  - Raw data ingestion and cleaning
  - Missing value handling and outlier detection
  - Data normalization and standardization
  - Graph structure preparation

- **`Feature_Engineering.ipynb`** - Feature extraction, creation, and selection processes
  - Temporal feature extraction
  - Graph-based feature creation
  - Feature scaling and transformation
  - Feature selection techniques

### Model Implementation & Training
- **`GCN_Training.ipynb`** - Graph Convolutional Network model training and optimization
  - GCN architecture implementation
  - Hyperparameter tuning
  - Training loop and validation
  - Model checkpointing and saving

- **`GAT_Training.ipynb`** 
  - GATv2Conv with residuals and LayerNorm implementation
  - Causal k-step rollout training strategy
  - Minimizing a weighted BCE + MSE loss (dual-head prediction)

### Forecasting & Prediction
- **`GCN_Forecasting.ipynb`** - Time series forecasting using trained GCN models
  - Model loading and inference
  - Multi-step ahead forecasting
  - Prediction confidence intervals
  - Results visualization and analysis

- **`GAT_Forecasting.ipynb`** - Predictive analysis with Graph Attention Networks
  - Attention-based predictions
  - Temporal pattern analysis
  - Comparative forecasting results
  - Error analysis and diagnostics

### Analysis & Evaluation
- **`Feature_Importance.ipynb`** - Analysis of feature significance and contribution to model performance
  - Feature ranking and scoring
  - Impact assessment on model predictions
  
- **`Attention_Score_Analysis.ipynb`** - Deep dive into attention mechanisms and score interpretation
  - Attention weight visualization
  - Temporal attention patterns
  - Node importance analysis
  - Interpretability insights

- **`Evaluation.ipynb`** 
  - Model comparison (GATv2 vs GCN baseline)
  - Performance metrics: k-step MAE, Edge-Propagation MAE, and Cascade Detection AUC
  - Statistical significance testing

## 🧠 Key Technologies

- **Graph Neural Networks (GNNs)**
  - Graph Convolutional Networks (GCN)
  - Graph Attention Networks (GAT)
  - PyTorch Geometric implementation
  
- **Machine Learning Pipeline**
  - Data preprocessing and feature engineering
  - Model training and validation
  - Cross-validation strategies
  - Performance evaluation and comparison
  
- **Analysis Tools**
  - Attention mechanism visualization
  - Feature importance analysis
  - Statistical analysis and testing
  - Forecasting and prediction

## 🚀 Recommended Workflow

1. **Data Preparation** → Start with `Data_Preprocessing.ipynb`
   - Clean and prepare your raw dataset
   - Create graph structures from data

2. **Feature Engineering** → Process features using `Feature_Engineering.ipynb`
   - Extract relevant features for your problem
   - Apply necessary transformations

3. **Model Training** → Train models with:
   - `GCN_Training.ipynb` for Graph Convolutional Networks
   - `GAT_Training.ipynb` for Graph Attention Networks

4. **Forecasting** → Generate predictions using:
   - `GCN_Forecasting.ipynb` for GCN-based predictions
   - `GAT_Forecasting.ipynb` for attention-based forecasting

5. **Analysis** → Deep dive with `Attention_Score_Analysis.ipynb` and `Feature_Importance.ipynb`
   - Understand what the models learned
   - Interpret attention mechanisms and feature contribution

6. **Evaluation** → Compare and conclude with `Evaluation.ipynb`
   - Compare model performances
   - Draw final conclusions

## 📊 Research Focus

This thesis project explores the effectiveness of different graph neural network architectures for:

- **Time Series Forecasting**: Predicting future values in temporal sequences
- **Graph-Based Pattern Recognition**: Identifying patterns in graph-structured data
- **Attention Mechanism Analysis**: Understanding how attention improves predictions
- **Feature Importance in Graph Structures**: Determining which features matter most
- **Model Interpretability**: Making black-box models more understandable

## 🔧 Requirements

```python
# Core libraries
torch>=1.9.0
torch-geometric>=2.0.0
numpy>=1.21.0
pandas>=1.3.0
matplotlib>=3.4.0
seaborn>=0.11.0
scikit-learn>=1.0.0
jupyter>=1.0.0
```

## 📈 Expected Outcomes

- Comparison of GCN vs GAT performance on forecasting tasks
- Insights into attention mechanisms in graph neural networks
- Feature importance rankings for graph-based predictions
- Best practices for graph neural network implementation
- Reproducible research methodology

## 🎯 Usage

1. Clone or download this repository
2. Install required dependencies
3. Download the data
4. Follow the recommended workflow above
5. Each notebook is self-contained but builds upon previous steps
6. Modify hyperparameters and configurations as needed for your specific use case

---

*This project represents a comprehensive study of modern graph neural network techniques applied to forecasting and predictive modeling, with emphasis on interpretability and practical application.*

## 📝 Notes

- Models may require significant computational resources for training
- Results and visualizations are saved in each notebook for future reference
- Consider using GPU acceleration for faster training times 
