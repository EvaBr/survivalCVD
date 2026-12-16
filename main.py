#%%
"""README:
main file for running the survival analysis. All training happens here. For analysis and plotting see individual 
scripts/files. """


import pandas as pd
import numpy as np
import datetime as dt
from sksurv.ensemble import RandomSurvivalForest
from sksurv.metrics import concordance_index_censored
from pathlib import Path
import json
import joblib
import os

from survival_analysis import prepare_data, tune_tree, get_importance, get_kfolds
from plotting import importance_bars


#%%
EXP_NAME = "Main_noPA"

k_fold = 5

df = pd.read_csv("P:/H1_Scapis/Data/Imputed datasets/imputed_datasets_long_final.csv")
#assuming wearTimeTotal is based on validDays and daily weartime, and normalized PA values are
#normalized by these. So remove all time related and nonnormalized variables. 
df.drop(columns=['wearTimeTotal', 'total_PA_z', 'lipa', 'sed', 'mvpa', 'lipa_z', 'sed_z', 'mvpa_z',
                 'total_PA', 'PRS', 'validDays', 'wearTimeDaily', 'Age'], inplace=True)
df.drop(index=df.index[df.isna().any(axis=1)], inplace=True)
#df.set_index("Subject", inplace=True)
df.drop(columns=["Subject"], inplace=True)

avg_oob = 0
importances = []

Path(f"exp_{EXP_NAME}/saved_models").mkdir(parents=True, exist_ok=True)

#create json for saving experiment header
#best_max_depth, best_min_leaf_samples = tune_tree(X_tune, y_tune)
#we skip tuning, instead test data will be used for unbiased eval.
best_max_depth, best_min_leaf_samples = None, 50 #need to set it to be the same for all models. about 3 events per 50samples
n_estimators = 300
json_data = {"time_stamp": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),  
            "max_depth": best_max_depth, 
            "min_leaf": best_min_leaf_samples,
            "n_trees": n_estimators,
            "OOB_C": {f"imp_{i}": [None for _ in range(k_fold)] for i in range(1,6)},
            "test_scores": {f"imp_{i}": [None for _ in range(k_fold)] for i in range(1,6)} }

#could be that we're continuing the training; read the original json data and overwrite
#  the placeholder with it, if it exists!
if os.path.exists(f"exp_{EXP_NAME}/experiment_details.json"):
    with open(f"exp_{EXP_NAME}/experiment_details.json", "r") as file:
        json_data = json.load(file)

for imp in range(1,6):
    print()
    print("----- Imputation nr ", imp, " -----")
    df_one = df[df.imputation==imp]
    df_one.drop(columns=["imputation"], inplace=True)
    df_one.reset_index(drop=True, inplace=True)

    #prepare data: one hot encoding, change to float...
    if imp==1: #create cross validation indices:
        # Create the composite event + time bin labels for advanced stratification
        if os.path.exists(f"exp_{EXP_NAME}/cv_indices.json"): #load existing indeces
            print("Loading presaved kfold config.")
            with open(f"exp_{EXP_NAME}/cv_indices.json", "r") as file:
                cv_indices = json.load(file)
        else:
            cv_indices = get_kfolds(df_one, k=k_fold)
            # save the kfold indices for check/later use
            with open(f"exp_{EXP_NAME}/cv_indices.json", "w") as file:
                json.dump(cv_indices, file, indent=4) 
    elif ('cv_indices' not in locals()) and os.path.exists(f"exp_{EXP_NAME}/cv_indices.json"): #load existing indeces
        print("Loading presaved kfold config.")
        with open(f"exp_{EXP_NAME}/cv_indices.json", "r") as file:
            cv_indices = json.load(file)

    for k in range(1,k_fold+1):
        X_test, y_test, X_final, y_final = prepare_data(df_one, test_index=cv_indices[f"fold_{k}"]["test"])

        # MAIN MODEL TRAINING
        # We up the trees to 300+ for stable importances on the 20,000 subjects
        if os.path.exists(f"exp_{EXP_NAME}/saved_models/rsf_imp{imp}_fold{k}.joblib"):
            print("OBS Model already exists; skipping training, loading saved model...")
            final_rsf = joblib.load(f"exp_{EXP_NAME}/saved_models/rsf_imp{imp}_fold{k}.joblib")
        else:
            final_rsf = RandomSurvivalForest(
                n_estimators=n_estimators,
                max_depth=best_max_depth,
                min_samples_leaf= best_min_leaf_samples,
                oob_score=True, # Enables out-of-bag tracking
                random_state=42,
                n_jobs=-1
            )
            final_rsf.fit(X_final, y_final)
            #save model to disk in case anything breaks
            joblib.dump(final_rsf, f"exp_{EXP_NAME}/saved_models/rsf_imp{imp}_fold{k}.joblib", compress=3)

        # Get the OOB eval
        # This is the true, unbiased model performance metric
        oob_c_index = final_rsf.oob_score_
        print(f"Final Model OOB Concordance Index (imp={imp}, fold={k}): {oob_c_index:.4f}") #0.692
        
        #po imputacijah, za en random fold: [0.6904, 0.6906, 0.6885, 0.6901, 0.6894]
        avg_oob += oob_c_index
        json_data["OOB_C"][f"imp_{imp}"][k-1] = oob_c_index

        #results on held-out tuning data:
        test_predictions = final_rsf.predict(X_test)
        test_score = concordance_index_censored(y_test['Status'], y_test['Time'], test_predictions)[0]
        print(f"Final concordance score on test data (imp={imp}, fold={k}): {test_score:.4f}")     

        json_data["test_scores"][f"imp_{imp}"][k-1] = test_score
        #po imputacijah, random fold: [0.7072, 0.7061, 0.7065, 0.7074, 0.7037]

        #just in case of segFault etc, save json every time
        with open(f"exp_{EXP_NAME}/experiment_details.json", "w") as file:
            json.dump(json_data, file, indent=4) 

        # Get variable importance
        if os.path.exists(f"exp_{EXP_NAME}/importance_imp{imp}_f{k}.csv"):
            importances.append(pd.read_csv(f"exp_{EXP_NAME}/importance_imp{imp}_f{k}.csv"))
        else:
            importance_df = get_importance(X_test, y_test, test_score, final_rsf, n_repeats=3)
            importance_df["Fold"] = [k for _ in range(len(importance_df))]
            importance_df["Imputation"] = [imp for _ in range(len(importance_df))]
        
            importance_df.to_csv(f"exp_{EXP_NAME}/importance_imp{imp}_f{k}.csv")
            importances.append(importance_df)

##
#importances = [pd.read_csv(f"exp_{EXP_NAME}/importance_imp{imp}_f{k}.csv") for imp in range(1,6) for k in range(1,k_fold+1)]
#avg_oob = sum([sum(json_data["OOB_C"][f"imp_{imp}"]) for imp in range(1,6)])
##
json_data["OOB_C_index_avg"] = avg_oob/(5*k_fold)
print("Average OOB c score: ", avg_oob/(5*k_fold))

#Applying also Rubins rule for the C-indexes:
q_m = [np.mean(json_data["test_scores"][f"imp_{i}"]) for i in range(1,6)]
print("Average c score on unseen set, per imputation: ", q_m)
v_m = [np.var(json_data["test_scores"][f"imp_{i}"], ddof=1)/5 for i in range(1,6)] #ddof=1 sample variance
W = np.mean(v_m)
B = np.var(q_m, ddof=1) #between-imputation variance
total_variance = W + (1+1/5)*B 
pooled_se = np.sqrt(total_variance)
final_pooled_c_index = np.mean(q_m)
# Calculate degrees of freedom (df) with the Barnard-Rubin correction
r = ((1 + 1/5) * B) / W if W > 0 else 0
df = (5 - 1) * (1 + 1/r)**2 if r > 0 else 9999


# Compute 95% Confidence Intervals
import scipy.stats as stats
t_critical = stats.t.ppf(0.975, df)
ci_lower = final_pooled_c_index - t_critical * pooled_se
ci_upper = final_pooled_c_index + t_critical * pooled_se

print(f"Final Reported Test C-Index: {final_pooled_c_index:.4f}")
print(f"95% Confidence Interval      : [{ci_lower:.4f}, {ci_upper:.4f}]")
json_data["Rubin_c_index_95_confidence"] = {"mean_c_index": final_pooled_c_index, "confidence_int_95": [ci_lower, ci_upper]}

with open(f"exp_{EXP_NAME}/experiment_details.json", "w") as file:
    json.dump(json_data, file, indent=4) 

df_all_importances = pd.concat(importances, ignore_index=True)
# Group by Feature and calculate the mean and standard deviation across all 25 runs
final_importance_summary = df_all_importances.groupby('Variable / Block').agg(
    Mean_Importance_Drop=('OOB Importance Drop', 'mean'),
    Std_Importance_Drop=('OOB Importance Drop', 'std'),
    Mean_Rank=('Rank', 'mean')
).sort_values(by='Mean_Importance_Drop', ascending=False)

print("\n--- FINAL VARIABLE IMPORTANCE SUMMARY ---")
print(final_importance_summary.head(10).to_string())        
final_importance_summary.to_csv(f"exp_{EXP_NAME}/variable_importance_summary.csv")



# Creating plots; importance bar plot, partial dependence plots (PDP) and siomulated profiles risk curves
importance_bars(final_importance_summary, savepath=f"exp_{EXP_NAME}")


#  Simulated Profiles (Individual Survival Curves)Random Survival Forests output a unique,
#  step-down survival curve for every individual. You can leverage this to create a "digital twin" 
# simulation to prove clinical impact:Take an average subject or a specific high-risk profile from 
# your dataset.Clone this subject into two artificial rows.Set Row A's physical activity variable 
# to 0 hours and Row B's physical activity variable to 5 hours, leaving all other demographics 
# (age, smoking status, blood pressure) exactly identical.Pass both rows 
# into your trained forest and plot their survival curves side-by-side

 
# OBS!!! You cannot directly compare the raw importance numbers of a variable between the two models if dropping 
# variables alters how the tree splits. Random forests distribute importance across correlated features. 
# If you drop physical activity, the importance of a correlated variable (like "resting heart rate" or "BMI") might 
# suddenly spike because it absorbs the predictive signal left behind.

