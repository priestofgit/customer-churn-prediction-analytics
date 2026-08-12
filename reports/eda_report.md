# Telco Churn - EDA Report

- Rows: **7043** | Columns: **20**
- Churn rate: **26.54%** (1869 of 7043 customers)

## Key churn drivers (churn rate by attribute)

- **gender**: highest churn for `Female` (26.9%) vs `Male` (26.2%)
- **SeniorCitizen**: highest churn for `1` (41.7%) vs `0` (23.6%)
- **Partner**: highest churn for `No` (33.0%) vs `Yes` (19.7%)
- **Dependents**: highest churn for `No` (31.3%) vs `Yes` (15.5%)
- **PhoneService**: highest churn for `Yes` (26.7%) vs `No` (24.9%)
- **MultipleLines**: highest churn for `Yes` (28.6%) vs `No phone service` (24.9%)
- **InternetService**: highest churn for `Fiber optic` (41.9%) vs `No` (7.4%)
- **OnlineSecurity**: highest churn for `No` (31.3%) vs `Yes` (14.6%)
- **OnlineBackup**: highest churn for `No` (29.2%) vs `Yes` (21.5%)
- **DeviceProtection**: highest churn for `No` (28.7%) vs `Yes` (22.5%)
- **TechSupport**: highest churn for `No` (31.2%) vs `Yes` (15.2%)
- **StreamingTV**: highest churn for `Yes` (30.1%) vs `No` (24.3%)
- **StreamingMovies**: highest churn for `Yes` (29.9%) vs `No` (24.4%)
- **Contract**: highest churn for `Month-to-month` (42.7%) vs `Two year` (2.8%)
- **PaperlessBilling**: highest churn for `Yes` (33.6%) vs `No` (16.3%)
- **PaymentMethod**: highest churn for `Electronic check` (45.3%) vs `Credit card (automatic)` (15.2%)

## Numeric insights

- Median tenure: **29** months (churners: **10**)
- Median monthly charges: **$70.3** (churners: **$79.7**)
- Median total charges: **$1394.5**