# Part B: Business Case Analysis


## B1. Problem Formulation

### (a) Machine Learning Problem Formulation

    - Target Variable: items_sold (continuous numerical value).

    - Candidate Input Features: store_id, location_type (urban, semi-urban, rural), store_size, footfall, competition_density, month, is_weekend, is_festival, and most importantly, promotion_type.

    - Problem Type: Supervised Machine Learning — Regression.

    - Justification: The business goal is to maximize the number of items sold. By framing this as a regression problem, we can predict the continuous expected volume (items_sold) for each store under each possible promotion type. In production, we would feed all five promotion types into the model for a single store, predict the items_sold for each, and simply select the promotion that yields the highest predicted value.

### (b) Target Variable Selection: Sales Volume vs. Revenue

    - Why items_sold is better: 
        - Revenue can be heavily distorted by product mix and price changes.
        - For example, a "Flat Discount" lowers the price of items, which might decrease short-term revenue even if it drives massive footfall and clears out hundreds of units of inventory. 
        - If the goal is measuring the effectiveness of the promotion at driving consumer behavior and footfall, volume (items_sold) isolates the promotional lift from the variable pricing mechanics.

    - Broader Principle: 
     
        - The target variable must strictly align with the specific business objective (e.g., moving inventory/driving traffic) rather than a generic top-line metric.
        - It highlights the principle of isolating the causal effect of an intervention from confounding variables (like price).

### (c) Alternative Modelling Strategy

    - Strategy: Instead of one global model, a Clustered Modeling Approach is better.

    - Justification: A single clustered global model will average out the localized effects. 
    - A "BOGO" offer might perform incredibly well in rural locations but poorly in urban ones.
    - By first clustering the 50 stores using K-Means (based on location_type, competition_density, and store_size), we can train separate models for each cluster. 


## B2. Data and EDA Strategy


### (a) Data Joining and Grain

    - Grain of the Dataset: Because the marketing team runs promotions on a monthly cadence, the ideal grain of the final modelling dataset is Store-Month. 
    - One row = One store's performance for one specific month.

    - Joining Process: 1. Aggregate the transactions table to the monthly level per store_id (summing items_sold).

      - Left join the store attributes table onto the aggregated transactions using store_id.
      - Left join the calendar table using the month/year to bring in aggregated flags (e.g., num_weekends, has_festival).
      - Left join the promotion details table using store_id and month to identify which promotion was active.

### (b) Exploratory Data Analysis (EDA)

    - Distribution of Target (items_sold - Histogram/KDE): Look for skewness or extreme outliers. If highly right-skewed, this indicates a log transformation might be needed before regression.

    - Bivariate Categorical (Boxplots of items_sold by promotion_type): Look for the baseline median effectiveness and variance of each promotion. This helps establish which promotions generally perform best and guides baseline expectations.

    - Interaction Heatmap (location_type vs promotion_type colored by average items_sold): Look for cross-over effects (e.g., BOGO works best in Rural, Loyalty works best in Urban). This justifies the need for interaction features in the model.

    - Time Series Line Chart (Average items_sold over Time): Look for seasonality (e.g., spikes in December). If strong seasonality exists, we must extract temporal features (month-of-year) or create lagging indicators.

### (c) Addressing Data Imbalance (80% No Promotion)

    - Effect: The model will become very good at predicting the baseline sales volume but may struggle to accurately estimate the marginal lift of the minority classes (the specific promotions), treating them as noise.

    - Solution: I would use Sample Weighting during model training. By assigning higher weights to the rows where a promotion was active, the loss function will penalize the model more heavily for getting the promotional predictions wrong, forcing it to learn the nuances of the 20% promotional data.

## B3. Model Evaluation and Deployment

### (a) Train-Test Split and Metrics

    - Split Setup: A Temporal (Out-of-Time) Split. I would use the first 28 months as the training set and the final 8 months as the test set.

    - Why Random is Inappropriate: Random splitting causes data leakage. It mixes future events into the training data, allowing the model to "peek" at temporal trends (like an unexpected economic downturn in year 3) before predicting them.

    - Metrics:
        - MAE (Mean Absolute Error): Easy to interpret for the business. It tells the team, "On average, our prediction is off by X number of items."

         - RMSE (Root Mean Squared Error): Penalizes large errors. If getting a prediction disastrously wrong causes severe supply chain issues, RMSE is critical to track.

### (b) Explaining Recommendations via Feature Importance

    - To explain this to the marketing team, I would use SHAP (SHapley Additive exPlanations) values or waterfall plots for those specific predictions.

    - Investigation: I would generate a SHAP waterfall chart for Store 12 in December and another for March.

    - Communication: I would show the team that while the base characteristics of Store 12 don't change, the interaction with the calendar does. I would explain, "In December, the model sees the is_festival feature spike. Historically, Loyalty Points interact powerfully with festival months because shoppers are making large gift purchases and want reward accumulation. In March, there are no festivals, so the model relies purely on price sensitivity, where Flat Discounts win out."

### (c) End-to-End Deployment Process

    - Saving the Model: After training the final pipeline (including OneHotEncoders, Scalers, and the Regressor), I would serialize it using joblib or pickle and store it in a model registry (e.g., MLflow) or cloud bucket.

    - Batch Scoring Pipeline: At the start of each month, an automated script fetches the upcoming month's calendar data and the current store attributes. For each of the 50 stores, the script artificially generates 5 rows (one for each of the 5 promotion types). It feeds these 250 rows through the saved pipeline to predict items_sold. An aggregation step groups by store, finds the max() predicted volume, and outputs the winning promotion to a marketing dashboard.

    - Monitoring & Retraining: I would track Concept Drift by continuously calculating the MAE of predicted vs. actual items_sold at the end of each month. I would set an alert threshold (e.g., if MAE increases by more than 15% over a 3-month rolling average), which would automatically trigger a model retraining pipeline using the freshest data.