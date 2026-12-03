# 📈 Startup Survival Prediction: A Statistical Learning Approach

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![Statistical Learning](https://img.shields.io/badge/Statistical%20Learning-2C3E50)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-00897B)

## 📌 Project Overview

This project investigates the financial, structural, geographical and sector-specific factors associated with startup survival and failure through statistical learning and predictive modelling.

Using Crunchbase data on **66,368 startups**, the study develops a binary classification framework to assess startup failure risk, with potential applications in venture capital, investment risk management and data-driven decision-making.

The analysis combines exploratory data analysis, statistical methods, feature engineering, unsupervised learning and supervised learning, with particular emphasis on model interpretability, predictive performance and the identification of meaningful risk signals.

## Project Resources

| Resource | Description |
| --- | --- |
| [Full HTML Report](https://alessandracosentino.github.io/startup-survival-prediction/Statistical_Learning_Startup_Survival.html) | Complete analysis, methodology, visualisations and interpretation of results |
| [Jupyter Notebook](Statistical_Learning_Startup_Survival.ipynb) | Full Python implementation with code, statistical analysis and model outputs |
| [Project Presentation](Statistical_Learning_Startup_Survival_Presentation.pdf) | Visual summary of the methodology, model performance and key findings |

## 📂 Dataset

The analysis is based on the **Startup Success/Fail Dataset from Crunchbase**, available on Kaggle.

- **Observations:** 66,368 startups
- **Original variables:** 14
- **Data:** funding history, funding rounds, temporal information, geographical location, industry categories and company status
- **Original target variable:** company status
- **Reformulated target variable:** startup survival

Further information about the dataset, its source, licence and download instructions is available in the [dataset documentation](data/README.md).

### Problem Formulation: Why Binary Classification?

The original dataset classifies startups into four distinct categories: Operating, Acquired, IPO and Closed.

From an investment risk management perspective, the primary objective is not to predict the exact trajectory of a startup's success, but to identify the factors associated with business closure and the potential loss of invested capital.

The original multiclass problem was therefore reformulated as a **binary classification task**, aggregating Operating, Acquired and IPO into a single Survival class, while retaining Closed as the Failure class.

This approach reduces modelling complexity and focuses the analysis on the financial and structural patterns associated with startup failure, rather than distinguishing between heterogeneous non-closure outcomes.

| Class | Original status | Observations | Distribution |
| --- | --- | ---: | ---: |
| Survival (1) | Operating, Acquired, IPO | 60,130 | 90.6% |
| Failure (0) | Closed | 6,238 | 9.4% |

The resulting class imbalance represents a central methodological challenge, explicitly addressed during model development and evaluation.

## Methodology

### 1. Exploratory Data Analysis

- Dataset structure and data quality assessment
- Missing values analysis and descriptive statistics
- Univariate and multivariate exploratory analysis
- Distributional analysis of financial and structural variables
- Pearson correlation and categorical association analysis using Cramér's V
- Identification of class imbalance, skewed distributions, outliers and multicollinearity

### 2. Data Preprocessing and Feature Engineering

- Construction of financial, temporal and structural features
- Logarithmic transformations of skewed financial variables
- Management of high-cardinality categorical variables
- Median imputation, standardisation and one-hot encoding
- Stratified 80/20 train-test split
- Fitting preprocessing transformations on training data to prevent train-test contamination

The engineered features capture economically meaningful dimensions of startup activity, including:

- Time from company foundation to first funding
- Funding duration
- Total capital raised
- Average funding per round
- Number of funding rounds
- Sectoral diversification

### 3. Unsupervised Learning

**Principal Component Analysis (PCA)**

PCA was applied to reduce dimensionality and investigate the underlying structure of the data. Seven principal components retained **86.61% of the total explained variance**.

**K-Means Clustering**

The Elbow Method and Silhouette Score were used to guide the selection of four clusters, revealing distinct startup profiles based primarily on financial and structural characteristics:

- Average startups
- Underfunded startups
- Startups with anomalous funding histories
- High-activity startups

### 4. Supervised Learning

Three classification models were developed and compared:

- **Logistic Regression with L2 regularisation:** interpretable linear baseline and management of multicollinearity.
- **Decision Tree:** non-parametric modelling of non-linear relationships, with depth optimisation to control overfitting.
- **Random Forest:** ensemble learning through bagging and feature randomisation.

The modelling strategy included:

- Class weighting to address class imbalance while preserving the original data distribution and avoiding synthetic observations
- Stratified 5-fold cross-validation
- Hyperparameter optimisation
- Validation curves and bias-variance analysis
- Performance evaluation using ROC-AUC, precision, recall, F1-score and confusion matrices, with particular emphasis on minority-class detection rather than accuracy alone, given the substantial class imbalance.

Supervised models were trained on the full preprocessed feature space, preserving the interpretability of the original and engineered predictors.

## Model Performance

The following results were obtained on the held-out test set.

| Model | ROC-AUC | Accuracy | Recall (Closed) | Precision (Closed) | F1 (Closed) | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.710 | 72.4% | **56.7%** | 18.5% | 0.279 | 0.554 |
| Decision Tree | 0.691 | 77.5% | 49.0% | 20.6% | 0.290 | 0.578 |
| Random Forest | **0.739** | **78.2%** | 53.3% | **22.3%** | **0.314** | **0.592** |

**Random Forest** achieved the strongest overall performance, providing the best balance between discriminative ability and minority-class detection among the evaluated models.

**Logistic Regression** remained competitive, achieving the highest recall for failed startups while offering greater interpretability.

The moderate performance gap between linear and non-linear models suggests that non-linear relationships and feature interactions contribute additional predictive information, although a substantial proportion of the signal is already captured by linear effects.

## 💡 Key Findings

The combined interpretation of Logistic Regression coefficients and Random Forest feature importances revealed several financial, structural, geographical and sector-specific patterns associated with startup survival and failure.

### Funding Dynamics

Time to first funding emerged as the most important predictor in the Random Forest model. Longer delays before obtaining initial funding were associated with higher failure risk.

Higher total funding, greater funding intensity per round, multiple funding rounds and sustained funding activity were associated with startup survival.

### Missing Data as a Predictive Signal

Missing geographical and sector-specific information emerged as particularly informative.

| Information | Failure rate — Unknown | Failure rate — Known |
| --- | ---: | ---: |
| Country | 23.73% | 7.72% |
| Main category | 30.27% | 8.36% |

Startups with missing metadata exhibited approximately three to four times higher observed failure rates, highlighting the potential predictive value of missing information beyond its conventional treatment as a data quality issue.

### Geographical and Sector-Specific Patterns

Higher failure risk was observed among startups operating in highly competitive or rapidly evolving sectors, including Music, Games, Social Media, Content, Design and Mobile.

More favourable outcomes were associated with sectors such as EdTech, Medical, Real Estate, B2B, Big Data, Analytics and Manufacturing.

Geographical differences also emerged, with less favourable outcomes associated with Russian startups and more favourable signals observed for China and India within the analysed dataset.

### Investment Risk Profiles

The findings can be summarised into two contrasting startup profiles:

| Higher Failure Risk | Higher Survival Probability |
| --- | --- |
| Long delay before first funding | Fast access to first funding |
| Limited total funding | Substantial total funding |
| Low funding intensity per round | High funding intensity per round |
| Only one funding round | Multiple funding rounds over time |
| Short funding duration | Sustained funding activity |
| Missing country or sector information | Available geographical and sector information |
| Sectors associated with higher failure risk | Sectors associated with more favourable outcomes |

Overall, funding dynamics and information availability emerge as particularly relevant dimensions for startup failure risk assessment.

These findings provide an exploratory framework for identifying potentially vulnerable startups and supporting investment screening and due diligence. However, the identified patterns represent statistical associations within the analysed dataset rather than causal relationships or deterministic indicators of future failure.

### Investment Risk Profiles

The findings can be summarised into two contrasting startup profiles, highlighting the financial, structural, geographical and sector-specific characteristics associated with startup failure and survival.

| Higher Failure Risk | Higher Survival Probability |
| --- | --- |
| Long delay before first funding | Fast access to first funding |
| Limited total funding | Substantial total funding |
| Low funding intensity per round | High funding intensity per round |
| Only one funding round | Multiple funding rounds over time |
| Short funding duration | Sustained funding activity |
| Missing country or sector information | Available geographical and sector information |
| **Sectors:** Music, Games, Social Media, Content, Design, Mobile | **Sectors:** EdTech, Medical, Real Estate, B2B, Big Data, Analytics, Manufacturing |
| **Geographical patterns:** less favourable outcomes for Russia | **Geographical patterns:** more favourable outcomes for China and India |

Overall, funding dynamics and information availability emerge as particularly relevant dimensions for startup failure risk assessment. These findings provide an exploratory framework for identifying potentially vulnerable startups and supporting investment screening and due diligence.

However, the identified profiles reflect statistical associations within the analysed dataset and should not be interpreted as causal relationships or deterministic predictors of future failure.

## Limitations and Future Improvements

Despite the identification of meaningful statistical patterns, several limitations should be considered:

- Strong class imbalance and limited precision in detecting failed startups.
- Substantial overlap between surviving and failed startups across individual predictors.
- Potential data quality issues and limitations in the available financial and structural information.
- Observational associations should not be interpreted as causal relationships.
- Historical funding information may not have been available at an earlier investment decision date.

Future improvements could include temporal validation, additional financial and macroeconomic variables, precision-recall analysis, probability calibration and decision threshold optimisation.

The results should therefore be interpreted as an exploratory risk assessment framework rather than a standalone investment decision system.

## Technologies and Libraries

- **Programming:** Python
- **Data manipulation:** pandas, NumPy
- **Statistical analysis:** SciPy, statsmodels
- **Machine learning:** scikit-learn
- **Data visualisation:** Matplotlib, seaborn
- **Development environment:** Jupyter Notebook

## Reproducibility

1. Clone the repository:

   ```bash
   git clone https://github.com/alessandracosentino/startup-survival-prediction.git
   cd startup-survival-prediction
   ```

2. Install the required dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Download the original dataset following the instructions in the [dataset documentation](data/README.md).

4. Place `big_startup_secsees_dataset.csv` in the root directory of the repository, alongside the Jupyter Notebook.

5. Launch Jupyter Notebook:

   ```bash
   jupyter notebook
   ```

6. Open `Statistical_Learning_Startup_Survival.ipynb` and execute the cells sequentially.

## 👩‍💻 Author

**Alessandra Cosentino**

🔗 [LinkedIn](https://www.linkedin.com/in/alessandra-cosentino/) | [GitHub](https://github.com/alessandracosentino)

