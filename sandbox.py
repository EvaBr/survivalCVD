#%%
import pandas as pd
import numpy as np
import datetime as dt
from sksurv.ensemble import RandomSurvivalForest
from sksurv.metrics import concordance_index_censored
from pathlib import Path
import json

from survival_analysis import prepare_data, tune_tree, get_importance




#change code: 
# do stratified 5-fold cross validation, 
# for every imputation? same indeces or? and how to join the results then?
# concatnate concordance indeces and any other metrics indeces over all folds (so that
# you basucally have the unbiased results for the entire dataset)
# for the iportances: how to join? Consider only those that were used in ALL 5folds?
# double check, it might be that ALL variables actyallt show up... due to bootstrapping
# wihtin tree training. 
# for those that show up always, do ranking and avg rank, since it's impossible to
#  compare raw importances (or is it? if not it's maybe better to report average importances!)
# then create the artificial people cases, and the PDP or whatever they're called 
# plots, to see in 2/3 D how risk is changeing according to the change in variables.. 

# Though, how is that done in case of cross val - can you average something??



#%%
import os
import json
import numpy as np
import pandas as pd
import joblib
from sksurv.metrics import integrated_brier_score
from survival_analysis import prepare_data

# Lists to store final scores
ibs_full_list = []
ibs_nested_list = []

# Loop through your saved configurations
df = pd.read_csv("results_tmp.csv")
#assuming wearTimeTotal is based on validDays and daily weartime, and normalized PA values are
#normalized by these. So remove all time related and nonnormalized variables. 
df.drop(columns=['wearTimeTotal', 'total_PA_z', 'lipa', 'sed', 'mvpa',
                 'total_PA', 'PRS', 'validDays', 'wearTimeDaily', 'Age'], inplace=True)
df.drop(index=df.index[df.isna().any(axis=1)], inplace=True)
#df.set_index("Subject", inplace=True)
df.drop(columns=["Subject"], inplace=True)


print("Loading presaved kfold config.")
with open("exp_Main_PA/cv_indices.json", "r") as file:
    cv_indices = json.load(file)
#%%
for imp in range(1,2): #,6):
    print()
    print("----- Imputation nr ", imp, " -----")
    df_one = df[df.imputation==imp]
    df_one.drop(columns=["imputation"], inplace=True)
    df_one.reset_index(drop=True, inplace=True)
    df_one.drop(columns="Unnamed: 0", inplace=True)
    df_one_noPA = df_one.copy()
    df_one_noPA.drop(columns=["lipa_z", "sed_z", "mvpa_z"], inplace=True)
    
    for fold in range(1,2): #,6):
        X_test, y_test, X_train, y_train = prepare_data(df_one, test_index=cv_indices[f"fold_{fold}"]["test"])
        X_test_npa, y_test_npa, X_train_npa, y_train_npa = prepare_data(df_one_noPA, test_index=cv_indices[f"fold_{fold}"]["test"])
        
        
        print("loading saved models...")
        model_full = joblib.load(f"exp_Main_PA/saved_models/rsf_imp{imp}_fold{fold}.joblib")
        model_noPA = joblib.load(f"exp_Main_noPA/saved_models/rsf_imp{imp}_fold{fold}.joblib")
        

        # 1. Define time points for evaluation (e.g., from 10th to 90th percentile of event times)
        event_times = y_train["Time"][y_train["Status"] == True]
        times = np.percentile(event_times, np.linspace(10, 90, 15))
        
        # 2. Predict survival functions (returns arrays of StepFunction objects)
        surv_funcs_full = model_full.predict_survival_function(X_test)
        surv_funcs_nested = model_noPA.predict_survival_function(X_test_npa)
        
        # 3. Convert StepFunctions to a dynamic 2D array of probabilities matching 'times'
        preds_full = np.row_stack([f(times) for f in surv_funcs_full])
        preds_nested = np.row_stack([f(times) for f in surv_funcs_nested])
        
        # 4. Calculate Integrated Brier Score
        ibs_full = integrated_brier_score(y_train, y_test, preds_full, times)
        ibs_nested = integrated_brier_score(y_train_npa, y_test_npa, preds_nested, times)
        
        ibs_full_list.append(ibs_full)
        ibs_nested_list.append(ibs_nested)

print(f"Mean IBS (Full Model): {np.mean(ibs_full_list):.4f}")
print(f"Mean IBS (Nested Model): {np.mean(ibs_nested_list):.4f}")
# A lower IBS means a more accurately calibrated and predictive model.
#%%
with open("IBS_results.txt", "w") as f:
    f.write("Mean IBS (Full Model):")
    for x in ibs_full_list:
        f.write(f"\n{x:.4f}")
    f.write("Mean IBS (Nested Model):")
    for x in ibs_nested_list:
        f.write(f"\n{x:.4f}")



#%%%
import matplotlib.pyplot as plt

# 1. Define your baseline (e.g., median/mode values from your overall dataset)
baseline_subject = dict(X_train.median(axis=0))

sedentary = baseline_subject.copy()
sedentary['sed_z'] = 3.22 # 3.7
sedentary['lipa_z'] = -2.173 # -2.9
sedentary['mvpa_z'] = -1.676 #-1.8

low_act = baseline_subject.copy()
low_act['sed_z'] = 0.748 #2.0
low_act['lipa_z'] = 0.283 #2.0
low_act['mvpa_z'] = 0.336 #-1.8

high_act = baseline_subject.copy()
high_act['sed_z'] = -2.502 #-1.5
high_act['lipa_z'] = 0.1 #3
high_act['mvpa_z'] = 9.125 #9

# 2. Define the realistic activity profiles (ensure they make logical sense together)
archetypes_data = [
    {**sedentary},  # Couch Potato
    {**low_act},  # Balanced Mover
    {**high_act}   # Highly Active
]
archetypes_df = pd.DataFrame(archetypes_data)

# Grid of times you want to evaluate survival probabilities for (e.g., 0 to 10 years)
eval_times = np.linspace(0, 10.1, 111) 
eval_days = eval_times * 365.25

# Container to hold predictions: Shape will be (25_models, 3_archetypes, 100_time_points)
all_predictions = []

# Loop through pre-trained models to extract curves
for imp in range(5):
    for fold in range(5):
        # model_full = load_model(imp, fold, 'full')
        
        # Predict survival curves for the 3 archetypes
        surv_funcs = model_full.predict_survival_function(archetypes_df)
        
        # Evaluate the step functions at our precise evaluation time grid
        curves = np.row_stack([f(eval_days) for f in surv_funcs]) # Shape: (3, 100)
        all_predictions.append(curves)

# Convert to a single numpy array: Shape (25, 3, 100)
all_predictions = np.array(all_predictions)

# 3. Pool the results across all 25 iterations (mean survival curve per archetype)
mean_curves = np.mean(all_predictions, axis=0) # Shape: (3, 100)
std_curves = np.std(all_predictions, axis=0)   # Variance/uncertainty framework

# 4. Plot the curves
labels = ['Sedentary Profile', 'Balanced Profile', 'Active Profile']
colors = ['#de2d26', '#3182bd', '#31a354']

plt.figure(figsize=(10, 6))
for i in range(3):
    plt.plot(eval_days, mean_curves[i], label=labels[i], color=colors[i], lw=2)
    # Optional: Add a shaded ribbon representing variance across your 25 models
    plt.fill_between(eval_days, 
                     mean_curves[i] - std_curves[i], 
                     mean_curves[i] + std_curves[i], 
                     color=colors[i], alpha=0.15)

plt.title("Predicted Survival Curves by Physical Activity Archetype")
plt.xlabel("Time (Years)")
plt.ylabel("Survival Probability")
plt.ylim(0, 1.05)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()

#%%

sed_profile = pd.Series({
    "sed_z":  3.218769,
    "lipa_z": -2.173179,
    "mvpa_z": -1.675731
})

mid_profile = pd.Series({
    "sed_z":  0.747523,
    "lipa_z": 0.282920,
    "mvpa_z": 0.335923
})

active_profile = pd.Series({
    "sed_z":  -2.501517,
    "lipa_z": 0.100235,
    "mvpa_z": 9.124751
})

profiles = [sed_profile, mid_profile, active_profile]

mean_curves = []

for profile in profiles:

    X_scenario = X_test.copy()

    X_scenario[["sed_z", "lipa_z", "mvpa_z"]] = profile.values

    funcs = model_full.predict_survival_function(X_scenario)

    curves = np.row_stack([f(eval_days) for f in funcs])

    mean_curves.append(curves.mean(axis=0))

mean_curves = np.array(mean_curves)




#%%
#plot survival and risk curves
labels = ["Sedentary", "Middle", "Active"]

plt.figure(figsize=(8, 5))

for i, label in enumerate(labels):
    plt.plot(
        eval_days,
        mean_curves[i],
        label=label,
        linewidth=2
    )

plt.xlabel("Time (days)")
plt.ylabel("Predicted CVD-free survival")
plt.ylim(0.8, 1.01)   # useful because survival is high
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

#%%

plt.figure(figsize=(8, 5))

for i, label in enumerate(labels):
    plt.plot(
        eval_days,
        1 - mean_curves[i],
        label=label,
        linewidth=2
    )

plt.xlabel("Time (days)")
plt.ylabel("Predicted CVD risk")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()





#%%
#sed mean = 2988.272707952637 sd = 768.8426768409536 max error = 1.5010215292932116e-13
#lipa mean = 2264.8047774897796 sd = 640.4463265307013 max error = 1.5276668818842154e-13
#mvpa mean = 366.3735707910513 sd = 195.36164992632604 max error = 2.391420395042587e-13


#sed_z  = (sed  - 2988.272707952637) / 768.8426768409536
#lipa_z = (lipa - 2264.8047774897796) / 640.4463265307013
#mvpa_z = (mvpa - 366.3735707910513) / 195.36164992632604


### OBS!!!

#  SED + LIPA + MVPA = wearTimeTotal


#%%

import numpy as np
import matplotlib.pyplot as plt

# Original-data -> z-score transformation
means = {
    "sed":  2988.272707952637,
    "lipa": 2264.8047774897796,
    "mvpa": 366.3735707910513,
}

sds = {
    "sed":  768.8426768409536,
    "lipa": 640.4463265307013,
    "mvpa": 195.36164992632604,
}

# --------------------------------------------------
# 1. Observed PA proportions
# --------------------------------------------------
sed_frac  = df2["sed"]  / df2["wearTimeTotal"]
mvpa_frac = df2["mvpa"] / df2["wearTimeTotal"]

# Stay inside reasonably well-supported ranges
sed_grid = np.linspace(
    sed_frac.quantile(0.05),
    sed_frac.quantile(0.95),
    30
)

mvpa_grid = np.linspace(
    mvpa_frac.quantile(0.05),
    mvpa_frac.quantile(0.95),
    30
)

# --------------------------------------------------
# 2. Calculate compositional PDP
# --------------------------------------------------
risk_10y = np.full((len(mvpa_grid), len(sed_grid)), np.nan)

for i, mf in enumerate(mvpa_grid):
    for j, sf in enumerate(sed_grid):

        lf = 1 - sf - mf

        # Invalid composition
        if lf < 0:
            continue

        X = X_test.copy()

        # Preserve each person's actual total wear time
        sed  = sf * X["wearTimeTotal"]
        mvpa = mf * X["wearTimeTotal"]
        lipa = lf * X["wearTimeTotal"]

        # Apply exactly the transformation used for training
        X["sed_z"]  = (sed  - means["sed"])  / sds["sed"]
        X["lipa_z"] = (lipa - means["lipa"]) / sds["lipa"]
        X["mvpa_z"] = (mvpa - means["mvpa"]) / sds["mvpa"]

        surv = model_full.predict_survival_function(X)

        risk_10y[i, j] = np.mean([
            1 - f(10 * 365.25)
            for f in surv
        ])

# --------------------------------------------------
# 3. Plot
# --------------------------------------------------
S, M = np.meshgrid(sed_grid * 100, mvpa_grid * 100)

plt.figure(figsize=(8, 6))

cont = plt.contourf(
    S, M, risk_10y * 100,
    levels=20
)

plt.colorbar(cont, label="Mean predicted 10-year CVD risk (%)")

plt.xlabel("Sedentary time (% of wear time)")
plt.ylabel("MVPA (% of wear time)")

plt.tight_layout()
plt.show()





#%%


###############################################
#imputacija 1: age group, no age, PA_z
#--- Final Feature Importance Table ---
#Variable / Block  OOB Importance Drop
#             Sex             0.088656
#       Age_group             0.044751
# TOTAL_LIFESTYLE             0.023439
#           PRS_z             0.016550
#         SMOKING             0.006092
#         MARITAL             0.003468
#           PC2_z             0.002739
#   Unfors.Events             0.001960
#            Diet             0.001920
#        Expenses             0.001784



#imputacija 2: age group, no age, PA_z
#--- Final Feature Importance Table (imp=2) ---
#Variable / Block  OOB Importance Drop
#             Sex             0.087951
#       Age_group             0.042388
# TOTAL_LIFESTYLE             0.022055
#           PRS_z             0.015389
#         SMOKING             0.004891
#            Diet             0.003104
#         MARITAL             0.003016
#        Expenses             0.001951
#           PC2_z             0.001436
#           PC6_z             0.001408



#imputacija 3: age group, no age, PA_z
#--- Final Feature Importance Table (imp=3) ---
#Variable / Block  OOB Importance Drop
#             Sex             0.087998
#       Age_group             0.045578
# TOTAL_LIFESTYLE             0.022436
#           PRS_z             0.016210
#         SMOKING             0.005001
#            Diet             0.003406
#         MARITAL             0.003296
#           PC2_z             0.002281
#        Expenses             0.002008
#   Unfors.Events             0.001698



#imputacija 4: age group, no age, PA_z
#--- Final Feature Importance Table (imp=4) ---
#Variable / Block  OOB Importance Drop
#             Sex             0.086391
#       Age_group             0.043830
# TOTAL_LIFESTYLE             0.023145
#           PRS_z             0.014804
#         SMOKING             0.006394
#            Diet             0.003886
#         MARITAL             0.003858
#        Expenses             0.002521
#           PC2_z             0.002086
#   Unfors.Events             0.001825



#imputacija 5: age group, no age, PA_z
#--- Final Feature Importance Table (imp=5) ---
#Variable / Block  OOB Importance Drop
#             Sex             0.086828
#       Age_group             0.042535
# TOTAL_LIFESTYLE             0.022723
#           PRS_z             0.015448
#         SMOKING             0.005463
#         MARITAL             0.002737
#        Expenses             0.002456
#            Diet             0.001998
#           PC6_z             0.001856
#           PC2_z             0.001702




# USING AVG PARAMS (depth 8, min samples/leaf 50):


#--- Final Feature Importance Table (imp=5) ---
#Variable / Block  OOB Importance Drop
#             Sex             0.077426
#       Age_group             0.047593
# TOTAL_LIFESTYLE             0.036103
#           PRS_z             0.022889
#         SMOKING             0.009188
#            Diet             0.005729
#           PC9_z             0.003546
#         MARITAL             0.002350
# heredity_Stroke             0.001873
#        Expenses             0.001814

#--- Final Feature Importance Table (imp=3) ---
#Variable / Block  OOB Importance Drop
#             Sex             0.078421
#       Age_group             0.047090
# TOTAL_LIFESTYLE             0.033900
#           PRS_z             0.019564
#         SMOKING             0.010020
#            Diet             0.005351
#         MARITAL             0.002707
#   Sleep_quality             0.002200
#         Alkohol             0.001784
#        Expenses             0.001584







# %%
