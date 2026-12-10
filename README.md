# Churn Radar — Subscription Churn Prediction

## Table of Contents

- [Author](#author)
- [Business Overview](#business-overview)
- [Business Questions](#business-questions)
- [Dataset](#dataset)
- [Data Preparation](#data-preparation)
- [Renewal Opportunity Analysis](#renewal-opportunity-analysis)
- [Churn Analysis](#churn-analysis)
- [Feature Engineering](#feature-engineering)
- [Machine Learning Analysis](#machine-learning-analysis)
- [Model Comparison and Key Findings](#model-comparison-and-key-findings)
- [Limitations](#limitations)
- [Business Recommendations and Next Steps](#business-recommendations-and-next-steps)
- [Presentation](#presentation)
- [Repository Structure](#repository-structure)
- [How to Run the Project](#how-to-run-the-project)

## Author

Marta Atencia

Individual final project developed as part of the Ironhack Data Analytics Bootcamp.

## Business Overview

Brightloop is a fictional B2B SaaS company operating through a subscription-based business model. Its customers subscribe to different product plans and contract lengths, generating recurring revenue throughout their relationship with the company.

For subscription-based businesses, long-term growth depends not only on acquiring new customers but also on retaining existing ones. Customer churn reduces recurring revenue and limits the value generated throughout the customer relationship.

**Churn Radar** is a predictive analytics tool designed for Brightloop's Customer Success team. Its main objective is to **maximise Customer Lifetime Value (CLTV)** by identifying subscriptions at risk of churn and enabling proactive retention strategies.

This project evaluates the feasibility of using historical subscription data and customer behaviour to predict churn within a three-month period.

## Business Questions

- Can historical renewal opportunities be used to predict unsuccessful subscription renewals?
- Which subscription characteristics and customer behaviours are associated with churn?
- Can machine learning identify subscriptions at risk of churn within the following three months?
- Which classification algorithm achieves the strongest predictive performance while minimising missed churn cases?
- How can Brightloop use these predictions to support customer retention and maximise CLTV?

## Dataset

The project uses the [B2B SaaS Revenue and CRM Dataset](https://www.misata.studio/datasets/premium/saas-revenue-crm), purchased from Misata Studio.

The synthetic dataset represents three years of business activity at Brightloop, covering January 2023 to December 2025, with some historical CRM and subscription records dating back to 2019.

The complete dataset contains 208,956 records across 12 interconnected tables. Eight tables were selected for this project.

| Dataset | Records | Description |
|---|---:|---|
| Accounts | 3,431 | Customer and prospect information |
| Subscriptions | 2,762 | Subscription plans, contracts and recurring revenue |
| Opportunities | 4,532 | Sales and renewal opportunities |
| Product usage | 99,312 | Weekly product engagement |
| Support tickets | 7,498 | Customer support activity |
| Sales activity | 32,311 | Customer and prospect interactions |
| NPS surveys | 3,676 | Customer satisfaction responses |
| Invoices | 35,634 | Billing and payment information |

The datasets are connected through identifiers such as `account_id` and `subscription_id`. An account can have multiple subscriptions with different renewal statuses.

### Data Availability

Following communication with Misata Studio, the complete purchased dataset and its processed versions have not been made publicly available in this repository.

The CSV files included in `data/raw/` correspond to the free preview available on the Misata Studio website. The complete dataset must be purchased to reproduce the analysis and model results presented in this project.

## Data Preparation

Data cleaning and validation were performed in `data_cleanup.ipynb`.

1. Load and inspect the source datasets, including data types, dimensions and missing values.
2. Select the relevant columns for the analysis.
3. Investigate missing values and distinguish between missing information and non-applicable fields.
4. Validate dates, numerical values, unique identifiers and relationships between datasets.
5. Check for duplicate records and data inconsistencies.
6. Export the cleaned datasets to `data/clean/`.

## Renewal Opportunity Analysis

The initial approach was to predict unsuccessful subscription renewals using historical CRM opportunity data. This analysis was performed in `data_preparation.ipynb`.

| Renewal opportunity stage | Records |
|---|---:|
| Closed Won | 818 |
| Closed Lost | 19 |
| Negotiation | 35 |
| Proposal | 71 |
| Qualified | 34 |

Only 19 of the 837 completed renewal opportunities were unsuccessful, representing **2.27%** of completed renewals. The limited number of unsuccessful outcomes made it difficult to develop and reliably evaluate a predictive model.

The subscriptions dataset, however, contained 708 historical churned subscriptions, providing a broader starting point for the analysis.

The project therefore shifted from renewal prediction to subscription churn prediction, maintaining the original business objective of maximising Customer Lifetime Value.

## Churn Analysis

Exploratory data analysis was performed in `churn_analysis.ipynb` to identify potential indicators of subscription churn.

Of the 2,762 historical subscriptions, 708 were classified as churned, representing 25.63% of the subscriptions in the dataset.

### Subscription Plan and Contract Length

| Subscription plan | Historical churn rate |
|---|---:|
| Starter monthly | 37.60% |
| Starter annual | 36.22% |
| Growth monthly | 18.18% |
| Growth annual | 17.86% |
| Enterprise plus | 6.30% |
| Enterprise annual | 4.75% |

Starter subscriptions show considerably higher historical churn rates than Growth and Enterprise subscriptions.

| Contract length | Historical churn rate |
|---|---:|
| 30 days | 30.39% |
| 365 days | 24.20% |
| 730 days | 6.30% |

Subscriptions with longer contract terms show lower historical churn rates, although contract length and subscription plan may be related.

### Customer Behaviour and Recurring Revenue

| Metric | Without churn | With churn |
|---|---:|---:|
| Median subscription MRR | $273 | $80 |
| Average support tickets per account | 6.73 | 3.98 |
| Average high-severity tickets per account | 1.87 | 0.83 |
| Average NPS survey score | 7.64 | 6.75 |

The analysis identified several potential churn indicators:

- **Recurring revenue:** Churned subscriptions generally have lower MRR.
- **Product usage:** Selected churned accounts showed declining product engagement before churn.
- **Customer support:** Accounts with churned subscriptions submitted fewer support tickets, suggesting that higher support activity does not necessarily indicate higher churn risk.
- **Customer satisfaction:** Accounts with churned subscriptions recorded lower satisfaction scores.
- **Payment behaviour:** Accounts with churned subscriptions recorded more overdue invoices on average.

These findings informed feature selection and engineering. Subscription-level and account-level metrics were analysed separately where appropriate.

## Feature Engineering

The final dataset for machine learning was prepared in `model_preparation.ipynb`.

### Prediction Window

A defined observation period and prediction window were established to simulate proactive churn prediction.

| Period | Dates |
|---|---|
| Observation period | 1 October 2024 – 30 September 2025 |
| Prediction date | 30 September 2025 |
| Prediction window | 1 October 2025 – 31 December 2025 |

Only subscriptions that had started and had not churned by the prediction date were included. Historical information was used to predict whether these subscriptions would churn during the following three months.

### Target Variable

| Target | Description | Subscriptions |
|---|---|---:|
| 0 | Not churned during the prediction window | 1,700 |
| 1 | Churned during the prediction window | 82 |
| **Total** | | **1,782** |

Only 4.60% of eligible subscriptions churned during the prediction window, resulting in a highly imbalanced classification problem.

### Selected Features

The final dataset contains 22 predictive features.

| Category | Features |
|---|---|
| Subscription characteristics | Plan, contract length, MRR, seats and tenure |
| Product usage | Average active users, sessions, session duration, features used, API calls and reports generated |
| Product usage trends | Previous and recent quarter active users, change in active users and availability of usage history |
| Customer support | Total support tickets and high-severity tickets |
| Customer satisfaction | Latest NPS survey score and availability of an NPS response |
| Payment behaviour | Invoice count, late payments and late payment ratio |

Product usage, support activity and customer satisfaction were aggregated at account level, while payment behaviour was calculated at subscription level.

Changes in product engagement were measured by comparing average weekly active users between April–June and July–September 2025.

The final dataset was exported as `model_data.csv`, containing 1,782 observations and 25 columns, including the target variable and two identifiers.

## Machine Learning Analysis

### Model Preparation and Evaluation

- Apply an approximately 80/20 train-test split using `StratifiedGroupKFold`, keeping subscriptions from the same account together.
- Handle missing numerical values using median imputation.
- Apply StandardScaler to numerical features and One-Hot Encoding to categorical features.
- Address class imbalance using balanced class weights or sample weights.
- Perform five-fold grouped cross-validation and hyperparameter tuning using GridSearchCV and balanced accuracy.

| Dataset | Not churned | Churned | Total |
|---|---:|---:|---:|
| Training | 1,360 | 66 | 1,426 |
| Testing | 340 | 16 | 356 |

Given the class imbalance, overall accuracy alone is not sufficient to evaluate model performance. A model predicting every subscription as not churned would achieve approximately 95.5% test accuracy without identifying any churned subscriptions.

The evaluation therefore focuses on balanced accuracy, churn recall, precision, F1-score, average precision and confusion matrices.

### Logistic Regression

Logistic Regression was used as the baseline classification model. Hyperparameter tuning evaluated different regularisation strengths and class weights.

The tuned model achieved a test balanced accuracy of **80.44%**, correctly identifying 12 of the 16 churned subscriptions.

Model coefficients suggest that subscription plans, contract length and product usage are important indicators within the fitted model. Enterprise subscriptions, longer contracts and higher recent product usage were associated with lower predicted churn risk.

Some usage features showed conflicting relationships, potentially due to correlation between features.

### Random Forest

Random Forest was trained to investigate whether combining multiple decision trees could improve churn prediction.

Hyperparameter tuning evaluated the number of trees, maximum depth, minimum samples per leaf and class weights.

The selected configuration used 200 trees, a maximum depth of 3, a minimum leaf size of 1 and balanced class weights.

Tuning improved mean cross-validation balanced accuracy from 56.10% to 76.67%. The tuned model achieved a test balanced accuracy of **72.43%**.

### Gradient Boosting

Gradient Boosting was trained to investigate whether sequentially trained decision trees could improve predictive performance.

Hyperparameter tuning evaluated the number of trees, learning rate, maximum depth and minimum samples per leaf.

The selected configuration used 200 trees, a learning rate of 0.01, a maximum depth of 2 and a minimum leaf size of 5.

Tuning improved mean cross-validation balanced accuracy from 66.57% to 80.82%. The tuned model achieved a test balanced accuracy of **74.19%**.

## Model Comparison and Key Findings

| Test metric | Logistic Regression | Random Forest | Gradient Boosting |
|---|---:|---:|---:|
| Accuracy | **85.39%** | 81.46% | 84.83% |
| Balanced accuracy | **80.44%** | 72.43% | 74.19% |
| Churn recall | **75.00%** | 62.50% | 62.50% |
| Churn precision | **20.00%** | 14.29% | 17.24% |
| Churn F1-score | **31.58%** | 23.26% | 27.03% |
| Average precision | 43.20% | 17.82% | **44.46%** |
| Correctly identified churn cases | **12** | 10 | 10 |
| Missed churn cases | **4** | 6 | 6 |
| Incorrect churn alerts | **48** | 60 | **48** |
| Train-test balanced accuracy gap | **10.12 pp** | 13.73 pp | 16.16 pp |

### Precision-Recall Curves

Gradient Boosting achieved the highest average precision, closely followed by Logistic Regression. All three models performed above the baseline of 4.49%.

### Model Selection

**Logistic Regression is the preferred candidate for further development of Churn Radar.**

Although Gradient Boosting achieved a slightly higher average precision, Logistic Regression performed better across the remaining evaluation metrics at the default classification threshold.

From a business perspective, particular importance is given to false negatives, as these represent churned subscriptions that were not identified by the model and therefore potential missed opportunities for retention.

Logistic Regression missed four churned subscriptions, compared with six for both Random Forest and Gradient Boosting. It also offers greater interpretability and showed the smallest train-test performance gap.

However, only 20% of its churn alerts corresponded to subscriptions that actually churned. Further improvements are required to reduce unnecessary Customer Success interventions while maintaining strong churn recall.

The model selection is provisional and requires independent validation before production use.

## Limitations

- **Synthetic dataset:** The data may not fully represent real-world B2B SaaS customer behaviour.
- **Class imbalance:** Only 82 eligible subscriptions churned during the prediction window, with 16 included in the test dataset.
- **Single prediction window:** Model performance across different periods remains unverified.
- **Account-level features:** Customer behaviour cannot always be attributed to individual subscriptions.
- **Correlated features:** Some Logistic Regression coefficients may be unstable and should be interpreted with caution.
- **Temporal data availability:** The availability of weekly usage records and invoice statuses at the exact prediction date requires further validation.
- **Model evaluation:** Gradient Boosting sample weights were calculated before cross-validation, and test results informed the final model selection.
- **Uncalibrated predictions:** Model scores should not be interpreted directly as probabilities of churn.
- **CLTV measurement:** The project predicts subscription churn rather than calculating Customer Lifetime Value directly.

## Business Recommendations and Next Steps

1. **Introduce proactive churn monitoring.** Use model predictions to identify subscriptions requiring additional attention before churn occurs.

2. **Monitor changes in customer engagement.** Declining product usage could trigger customer health checks, product training or discussions about customer needs.

3. **Develop targeted retention strategies.** Investigate the higher churn rates observed among Starter subscriptions and identify opportunities to improve onboarding, adoption and customer engagement.

4. **Prioritise retention opportunities by customer value.** Combine churn risk scores with recurring revenue and estimated CLTV to support Customer Success prioritisation.

5. **Improve model reliability.** Incorporate multiple historical prediction windows, validate performance on unseen periods and explore classification thresholds that balance churn recall with the operational cost of incorrect alerts.

6. **Measure the business impact.** Monitor customer retention, recurring revenue retained, intervention costs and CLTV to evaluate the effectiveness of proactive retention strategies.

## Presentation

The `slides/` directory contains the project presentation, covering the business objectives, dataset, exploratory analysis, machine learning methodology, model comparison, key findings and business recommendations for Brightloop.

## Repository Structure

```text
churn-radar/
├── data/                          # Source and processed datasets
│   ├── raw/                       # Source data and publicly available preview
│   └── clean/                     # Cleaned and model-ready datasets
├── figures/                       # Visualisations and supporting graphics
├── notebooks/                     # Data analysis and machine learning
│   ├── data_cleanup.ipynb         # Data cleaning and validation
│   ├── data_preparation.ipynb     # Renewal opportunity analysis
│   ├── churn_analysis.ipynb       # Exploratory churn analysis
│   ├── model_preparation.ipynb    # Feature engineering and dataset preparation
│   └── model_training.ipynb       # Model training, tuning and evaluation
├── slides/                        # Project presentation
├── src/                           # Project source code
├── pyproject.toml                 # Python project configuration and dependencies
├── uv.lock                        # Locked dependencies for reproducibility
└── README.md                      # Project documentation and instructions
```

## How to Run the Project

1. Clone the repository and navigate to its root directory.

2. Obtain the complete dataset from [Misata Studio](https://www.misata.studio/datasets/premium/saas-revenue-crm) and place the required source files in `data/raw/`.

3. Install the locked dependencies and launch Jupyter Notebook.

   ```bash
   uv sync --locked
   uv run jupyter notebook
   ```

4. Run the notebooks in the following order:

   - `data_cleanup.ipynb`
   - `data_preparation.ipynb`
   - `churn_analysis.ipynb`
   - `model_preparation.ipynb`
   - `model_training.ipynb`
  
**Note:** `data_preparation.ipynb` documents the initial exploration of renewal opportunities before the project shifted to churn prediction. It is included for context and is not required to reproduce the final analysis.

5. Review the exploratory analysis, classification reports, confusion matrices, model coefficients and precision-recall curves.

The main Python libraries used are pandas, NumPy, scikit-learn, Matplotlib and Seaborn.

---

*Developed as an individual final project for the Ironhack Data Analytics Bootcamp. Churn Radar is a proof of concept developed using synthetic business data and has not been validated for production use.*
