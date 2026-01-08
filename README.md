# Customer Segmentation using RFM Classification

## Overview
This project was completed as part of **CST4225 – Applied Lifecycle Data Science (Final Hackathon)**.  
The objective is to classify customers as **“Good”** or **“Bad”** based on their **RFM (Recency, Frequency, Monetary) behavior** using supervised machine learning models.

The project follows a full data science lifecycle including **target variable creation, data preprocessing, baseline modeling, feature engineering, model optimization, and performance comparison**. Emphasis is placed on both predictive performance and interpretability.

---

## Dataset
The project uses the **Zing Customer Dataset** provided for the hackathon.  
No external datasets were used.

The dataset contains information related to:
- Customer demographics (Age, Gender)
- Transaction behavior (Average transactions per month, tenure)
- Credit information
- Social media activity
- Payback / default behavior
- RFM score

---

## Step 1: Dependent Variable Creation
A dependent variable **`rfm_category`** was created using the RFM score:
- Customers with **RFM score > 3** were labeled **“Good”**
- Customers with **RFM score ≤ 3** were labeled **“Bad”**

The target variable was converted to a **factor** to ensure compatibility with classification models.  
Distribution checks confirmed no missing values in the final target variable.

---

## Step 2: Data Preprocessing

### Data Type Conversion
- Categorical variables such as Gender, Social Media Activity, Profile Picture Status, and Payback Status were converted to factors.
- Numeric variables (Age, Transactions, Credit Balance, Years with Firm) were converted to numeric types.

### Missing Value Handling
- Missing values in key predictors (Age, Average Transactions per Month, Years with Firm) were imputed using **median values**.
- Rows with missing target values were removed, as classification requires a valid dependent variable.

### Outlier Treatment
- Extreme values in **Average Transactions per Month** were capped at the **99th percentile** to reduce distortion.

---

## Step 3: Baseline Models

Two baseline models were developed using a **70/30 train-test split** with a fixed seed for reproducibility.

### Baseline Models
- **Logistic Regression**
- **Decision Tree**

### Baseline Predictors
- Age  
- Gender  
- Years with Firm  
- Average Transactions per Month  

### Baseline Results
- Logistic Regression showed statistically significant predictors but poor classification performance.
- Decision Tree outperformed logistic regression with higher accuracy and better class separation.

---

## Step 4: Feature Engineering & Improved Models

To better capture customer behavior, additional features were engineered:

- **`trans_per_year`**: Transactions normalized by customer tenure  
- **`credit_used_ratio`**: Credit utilization ratio  
- **`social_score`**: Composite engagement score based on social media activity and referrals  
- **`paid_back`**: Binary indicator distinguishing reliable payers from defaulters  

These features introduced behavioral and financial insights beyond basic demographics.

---

## Model Optimization & Evaluation

### Improved Models
- Improved Logistic Regression
- Improved Decision Tree

Multiple probability cutoffs were tested for logistic regression; however, performance remained weak.

### Final Model Performance
| Model | Accuracy |
|-----|---------|
Baseline Logistic Regression | 0.2529 |
Baseline Decision Tree | 0.6897 |
Improved Logistic Regression | 0.2356 |
**Improved Decision Tree** | **0.7241** |

The **improved decision tree** achieved the highest accuracy and demonstrated superior ability to capture non-linear behavioral patterns.

---

## Model Interpretation
- Feature engineering significantly improved decision tree performance.
- Behavioral variables such as credit usage, social engagement, and tenure-adjusted transactions enabled more informative splits.
- Logistic regression struggled due to non-linear relationships in the data.
- Decision trees proved better suited for this classification task.

---

## Final Conclusion
The **improved decision tree model** is the most effective and reliable model for customer classification in this dataset.  
It outperforms all baseline and logistic regression models and better reflects complex customer behavior patterns.

---

## Limitations & Future Improvements

### Limitations
- Median imputation may introduce bias
- Logistic regression assumptions limit performance
- Some behavioral patterns may not be fully captured

### Future Improvements
- Explore ensemble models (Random Forest, Gradient Boosting)
- Address potential class imbalance
- Incorporate additional behavioral or time-series features

---

## Tools & Technologies
- **R** – Data preprocessing, feature engineering, modeling
- **Machine Learning** – Logistic Regression, Decision Trees
- **Git & GitHub** – Version control and documentation

---

## Author
**Abdul Bari Mohammed Abdul Kaleem**  
MSc Data Science & AI  
MISIS: M01087865
