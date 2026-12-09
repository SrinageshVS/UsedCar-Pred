Used Car Price Prediction & Inventory Optimization

1. Executive Summary & Problem Statement
A used car dealership leadership and inventory acquisition team wants to understand which vehicle attributes make a used car more or less expensive in the retail market. Using a Kaggle dataset of 426,000 used vehicle listings (`vehicles.csv`), this project applies the CRISP-DM (Cross-Industry Standard Process for Data Mining) framework to build predictive pricing models, isolate key value drivers, and deliver actionable acquisition and pricing recommendations.

Core Business & Data Objective
Business Objective: Identify which vehicle characteristics command price premiums or incur steep depreciation so the dealership can optimize auction bidding, reconditioning spends, and lot pricing.
Objective: Frame vehicle valuation as a supervised regression and feature-attribution problemâ predicting log-transformed resale price while evaluating out-of-sample generalization via MSE, RMSE, MAE, and $R^2$.



2. Initial Hypotheses
Prior to exploratory data analysis and modeling, we established four core hypotheses regarding consumer valuation in the used car market:
a. Non-Linear Depreciation & Mileage Cliffs: Vehicle age and odometer reading will explain the majority of price variance, with steep depreciation in the first 1â€“5 years and noticeable price drops around major psychological mileage milestones (50K and 100K miles).
b. Utility & Drivetrain Premiums: Pickup trucks, SUVs, and 4WD/AWD vehicles will command substantial price premiums over commuter sedans and mini-vans of comparable age.
c.Powertrain & Engine Differentiation: Diesel powertrains and higher-cylinder engines (V6/V8+) will retain significantly higher resale value due to heavy-duty utility demand.
d. Title & Condition Penalties: Salvage, rebuilt, or parts-only titles and poor mechanical condition will incur severe price discounts regardless of low mileage.


3. Methodology & Steps Taken

Step 1: Data Understanding & Quality Remediation
Inspection of the raw 426K-row, 18-column dataset revealed placeholder price outliers (`$0`, `$1`, `$999,999,999`), unrealistic odometer readings (`0` or `9,999,999` miles), high missingness in `size` (~70%) and `condition` (~40%), and high-cardinality free-text `model` entries.

Step 2: Data Preparation & Feature Engineering
Outlier Filtering: Retained realistic market listings with `price` between $1,000 and $150,000, `odometer` between 100 and 400,000 miles, and `year` between 1990 and 2026.
Feature Engineering: Created `car_age` (`max_year - year`) and `miles_per_year` (`odometer / max(car_age, 1)`) to capture annual usage intensity.
Cardinality & Target Transformation: Consolidated `model` into the top 50 high-volume models (`model_clean`, grouping long-tail entries into `'other'`) and transformed target `price` via `np.log1p(price)` to stabilize variance across economy and luxury segments.
Leak-Free Preprocessing Pipeline: Built a `ColumnTransformer` fitted strictly on training data, imputing numeric medians + `StandardScaler`, and imputing categorical modes + `OneHotEncoder` (yielding 209 encoded features).

<img width="1214" height="390" alt="PriceAndOdometerDist" src="https://github.com/user-attachments/assets/cac32d55-c009-43c4-a7f6-bf327a1159bf" />

			Cleaned Price and Odometer Distributions   


Figure 1: Post-cleaning distributions confirm a right-skewed market price concentrated between $5,000 and $35,000 and a bimodal odometer distribution peaking near 30,000 miles (off-lease) and 100,000 miles.

Step 3: Modeling & Cross-Validation
We evaluated regression models using both an 80/20 holdout split and 5-Fold Cross-Validation inside a unified `Pipeline`:
Linear Regression & Ridge Regression ($\alpha = 10.0$): Achieved consistent generalization (Train MSE: `0.1627`, Test MSE: `0.1635` on `log_price`) with virtually zero overfitting, enabling transparent coefficient interpretation across all 209 features. 



4. Key Analytical Findings

1. Age-Driven Depreciation Curve
Vehicle age is a primary driver of resale value. Median prices drop sharply during the first 1 to 7 years (from ~$41,000 at 1 year old to ~$20,000 at 7 years old) before flattening around $5,000-$7,500 after year 13.  
<img width="779" height="400" alt="MedianCarPriceWithCarAge" src="https://github.com/user-attachments/assets/6f447a3f-7b67-40b8-960a-c4ee5e5c3138" />

			Median Used Car Price by Vehicle Age 
Figure 2: Median resale price by vehicle age demonstrates steep early depreciation followed by a flatter value floor after year 12.

2. Body Type Value Hierarchy
Consumer willingness to pay varies dramatically by vehicle utility. Pickup trucks and trucks lead all categories with median prices approaching $27,000â€“$29,000, more than double the median price of sedans (~$12,000) and mini-vans (~$7,500).

<img width="995" height="478" alt="CarPriceByVehicleBody" src="https://github.com/user-attachments/assets/9de728b5-b3df-486f-aa68-9ec6360dab82" />

			Used Car Price by Vehicle Body Type 
Figure 3: Box plot distribution of cleaned resale prices by body type (ordered by median price), highlighting strong valuation premiums for pickups, trucks, and coupes.

3. Top Regression Drivers & Coefficient Insights
Inspecting the largest standardized and one-hot coefficients highlights both broad everyday dealership drivers and specialty/exotic premiums:
Strong Positive Drivers: Exotic/luxury brands (`ferrari`, `tesla`, `porsche`), high-displacement engines (`12 cylinders`, `10 cylinders`), high-retention icons (`corvette`, `wrangler` / `wrangler unlimited`), and `diesel` fuel (`+0.58` log-price lift).
Strong Negative Drivers: Non-clean titles (`parts only`), `salvage` condition, discontinued/low-retention brands (`morgan`, `mercury`), and economy compact models (`focus`, `impala`), alongside continuous penalties for higher `car_age` (`-0.35` per SD) and `odometer` (`-0.33` per SD).

	Top 15 Most Influential Features on Log Price
<img width="1073" height="562" alt="Top15Features" src="https://github.com/user-attachments/assets/2bf8c020-7ae9-4e88-9c57-b4e3a6aee8d2" />

Figure 4: Top 15 individual encoded features ranked by magnitude of regression coefficient on `log(price)`.


5. Strategic Recommendations for the Dealership

Based on our statistical findings and regression insights, we recommend four concrete actions to maximize gross margin and inventory turn:

1. Target the Off-Lease Acquisition Sweet Spot (3-6 Years Old, Under 65K Miles):
   Concentrate wholesale and trade-in purchasing on 3- to 6-year-old vehicles. At this stage, the steepest initial depreciation has already been absorbed by the first owner, while mileage remains safely below the 75K-100K psychological pricing cliff.
2. Over-Index Inventory Capital on High-Margin Trucks, SUVs & Diesel Powertrains:
   Allocate acquisition budget disproportionately toward pickup trucks, 4WD/AWD SUVs, high-retention models (e.g., Jeep Wrangler), and diesel trims, which command substantial dollar premiums and exhibit slower price decay per mile than sedans or mini-vans.
3. Enforce Strict Clean-Title & Mileage Arbitrage Rules:
   Avoid salvage, rebuilt, or missing/parts-only title inventory unless acquired at greater than 40% below clean-book value, as retail demand and buyer financing drop sharply.
   When bidding at auction, aggressively target clean-title vehicles sitting just below 50K or 100K miles (e.g., 47K or 96K miles) and list them promptly before test-drive mileage crosses those thresholds.
4. Prioritize High-ROI Reconditioning & Listing Completeness:
   Focus reconditioning budgets on cosmetic and mechanical repairs that elevate a vehicle from "fair" to "good/excellent" condition, capturing significant margin expansion.
   Standardize online merchandising to ensure zero missing fields (`condition`, `drive`, `cylinders`, `title_status`), complete listings build buyer trust and consistently realize higher selling prices.
