# ML Plants - Iris Species Classification

A machine learning project that replicates Sir Ronald Fisher's famous 1936 experiment on Iris plant classification using modern neural networks.

## 📖 Overview

This project uses TensorFlow and Keras to build a neural network that classifies Iris flowers into three species based on four physical measurements:

- **Iris setosa**
- **Iris versicolor**  
- **Iris virginica**

The model learns to predict species from four features:
- Sepal length (cm)
- Sepal width (cm)
- Petal length (cm)
- Petal width (cm)

## 🎯 Model Performance

The trained model achieves:
- **Training accuracy**: ~97%
- **Test accuracy**: ~97%

The model successfully separates *Iris setosa* from other species with high confidence, while distinguishing between *Iris versicolor* and *Iris virginica* requires more nuanced pattern recognition.

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip or conda for package management

### Installation

1. Clone the repository:
```bash
git clone https://github.com/coolrey3/ML_Plants.git
cd ML_Plants
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

### Running the Notebook

Open the notebook in Jupyter, Google Colab, or VS Code:

**Jupyter:**
```bash
jupyter notebook Copy_of_IdentifyingIrisPlantsWithMachineLearning.ipynb
```

**Google Colab:**
Click the "Open in Colab" badge at the top of the notebook, or visit:
https://colab.research.google.com/github/coolrey3/ML_Plants/blob/main/Copy_of_IdentifyingIrisPlantsWithMachineLearning.ipynb

**VS Code:**
```bash
code Copy_of_IdentifyingIrisPlantsWithMachineLearning.ipynb
```

## 📊 What the Notebook Does

The notebook walks through a complete machine learning workflow:

1. **Data Loading** - Uses TensorFlow's built-in Iris dataset (150 training samples, 30 test samples)
2. **Data Visualization** - Creates scatter matrices and RadViz plots to understand feature relationships
3. **Model Architecture** - Builds a simple feedforward neural network:
   - Input layer: 4 features
   - Hidden layers: 2 dense layers (10 neurons each)
   - Output layer: 3 neurons (one per species) with softmax activation
4. **Training** - Trains for 100 epochs with batch size of 16
5. **Evaluation** - Tests accuracy on unseen data
6. **Prediction** - Classifies new iris samples

## 🧪 Model Architecture

```
Input (4 features)
    ↓
Dense Layer (10 neurons, ReLU)
    ↓
Dense Layer (10 neurons, ReLU)
    ↓
Output Layer (3 neurons, Softmax)
```

**Optimizer**: Adam  
**Loss Function**: Sparse Categorical Crossentropy  
**Metrics**: Sparse Categorical Accuracy

## 📝 Learning Resources

This project is beginner-friendly and includes:
- Detailed markdown explanations in every cell
- Data visualization techniques
- Step-by-step ML workflow
- Performance evaluation methods

Perfect for those new to:
- Machine learning
- TensorFlow/Keras
- Classification problems
- Neural networks

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is open source and available for educational purposes.

## 🙏 Acknowledgments

Based on the classic Iris dataset from:
*Fisher, R.A. (1936). "The use of multiple measurements in taxonomic problems". Annals of Eugenics. 7 (2): 179–188.*
