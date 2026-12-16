#%%
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sksurv.ensemble import RandomSurvivalForest
from sksurv.metrics import concordance_index_censored
import tqdm



def get_kfolds(df, k=5):
    """Creates a k-fold stratified split for cross validation"""

    y_baseline = np.array(
            list(zip(df['CVD'].astype(bool), df['time_days'].astype(float))),
            dtype=[('Status', '?'), ('Time', '<f8')]  # '?' represents boolean, '<f8' represents float64
            )

    #X = df.drop(columns=["CVD", "time_days"])
    #X_final, X_tune, y_final, y_tune = train_test_split(
    #    X, y_baseline, test_size=testamount, stratify=[event for event, time in y], random_state=42
    #)

    time_bins = pd.qcut(y_baseline['Time'], q=2, labels=False, duplicates='drop')
    stratify_labels = np.array([f"{ev}_{tb}" for ev, tb in zip(y_baseline['Status'], time_bins)])

    # 3. Generate and store the indices for all 5 folds
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    cv_indices = {}
  
    for fold_idx, (train_idx, test_idx) in enumerate(cv.split(df, stratify_labels), 1):
        cv_indices[f"fold_{fold_idx}"] = {
            "train": train_idx.tolist(),
            "test": test_idx.tolist()
        }

    return cv_indices



def prepare_data(working_df, test_index):
    """PRoperly encodes data from given df (but make sure
    the input df has only the variables of interest!).
    Returns the split data, for tuning and training. 
    If the test/train list is not provided, it creates a 
    new train/test split and saves the indexes in test/train.npy."""

    #which should I one-hot encode, and which should be ordered numbers?
    #onehot: Smoking, Marital_status
    #ordered numbers: 
    # Snus(binary nonuser, user ), Alkohol (binary, nonhazardous, hazardous), 
    # Diet, Sleep_quality   (Poor, Moderate, Good)
    # Usl_sleep_hours (Short, Normal, Long)
    # Education (Primary, Secondary, University)
    # Age_group (50-,55-,60-)
    # Comorbidity (No, One, Two or more)
    ordinal_map = {"Poor":0, "Moderate":1, "Good":2,
                   "50-54":0, "55-59":1, "60-65":2,
                   "No comorbidity":0, "One comorbidity":1, "Two or more comorbidities":2,
                   "NO":0, "YES":1, "MALE":0, "FEMALE":1,
                   "Primary school or lower":0, "Secondary school":1, "University degree":2,
                   "Short (<7 hours)": 0, "Normal (7-8 hours)":1, "Long (>9 hours)":2,
                   "Not hazardous":0, "Hazardous":1, "Non-user":0, "User":1}
    # Sex, Unfors.Events and Expenses (YES/NO) are binary
    # heredity_Stroke and heredity_MI (YES/NO)

    # One-Hot Encode unordered variables (like smoking)
    # This drops one category to avoid redundant columns, or keep all since trees don't mind collinearity
    df_encoded = pd.get_dummies(working_df, columns=["Smoking", "Marital_status"])


    # Explicitly map ordered variables
    for col in df_encoded.select_dtypes(include=['object', 'category', 'string']).columns:
        df_encoded[col] = df_encoded[col].map(lambda x: ordinal_map.get(x, x))

    # Ensure everything is strictly numeric (convert booleans from get_dummies to 0/1)
    df_encoded = df_encoded.astype(float)


  
    X_final = df_encoded.drop(index=test_index)
    X_test = df_encoded.loc[test_index]

    y_final = np.array(
                list(zip(X_final['CVD'].astype(bool), X_final['time_days'].astype(float))),
                dtype=[('Status', '?'), ('Time', '<f8')]  # '?' represents boolean, '<f8' represents float64
            )
    y_test = np.array(
                list(zip(X_test['CVD'].astype(bool), X_test['time_days'].astype(float))),
                dtype=[('Status', '?'), ('Time', '<f8')]  # '?' represents boolean, '<f8' represents float64
            )    

    X_final.drop(columns=["CVD", "time_days"], inplace=True)
    X_test.drop(columns=["CVD", "time_days"], inplace=True)

    return X_test, y_test, X_final, y_final



def tune_tree(X_tune, y_tune, depths=[5,8,12,15,20,None], minleaf=[10,20,50,100]):
    """Use this to tune tree depth and min nr of samples per leaf. 
    Should only be run once (or for every imputation then collated
    in come way) - all subsequent trainings should use the same
    tree/forest settings!
    Tune with X-tune and y-tune data only."""

    # Tune tree depth on the tuning set. only first time you run. 
    # (or, for info you can run it every time, but reuse the same params you get
    #  the first time later in training!)
    rsf_tune = RandomSurvivalForest(n_estimators=50, random_state=42, n_jobs=-1)

    param_distributions = {
        'max_depth': depths, # [5, 8, 12, 15, 20, None],
        'min_samples_leaf': minleaf #[10, 20, 50, 100]  # Higher protects your rare subclasses from noise
    }

    # Cross-validation inside the tuning subset
    search = RandomizedSearchCV(
        rsf_tune, param_distributions, n_iter=10, cv=5, n_jobs=-1, random_state=42
    )
    search.fit(X_tune, y_tune)

    print("Best Parameters Found:", search.best_params_)
    return search.best_params_['max_depth'], search.best_params_['min_samples_leaf']



def get_importance(X_data, y_data, orig_score, final_rsf, n_repeats=3):
    blocks = {
        'TOTAL_LIFESTYLE': ['lipa_z', 'mvpa_z', 'sed_z', 'lipa', 'mvpa', 'sed', 'total_PA', 'total_PA_z'],
        'SMOKING': ['Smoking_Never', 'Smoking_Former smoker', 'Smoking_Regular/occasional smoker'],
        'MARITAL': ['Marital_status_Alone', 'Marital_status_Married', 'Marital_status_Widowed/Divorced']
    }

    # Identify all individual continuous columns (biomarkers, age, etc.)
    all_blocked_cols = [col for block in blocks.values() for col in block if col in X_data.columns]
    individual_cols = [col for col in X_data.columns if col not in all_blocked_cols]

    # Combine everything into a single master task list
    importance_tasks = {}
    for var_name in individual_cols:
        importance_tasks[var_name] = [var_name] # Individual variable tasks
    for block_name, col_list in blocks.items():
        lista = [i for i in col_list if i in X_data.columns]
        if len(lista)==0:
            continue
        #else:
        importance_tasks[block_name] = lista # Group block tasks


    # THE UNIFIED OOB PERMUTATION LOOP 
    rng = np.random.default_rng(42)
    final_importances = {}
    print("Calculating OOB importance for all features and blocks...")

    for target_name, columns_to_shuffle in tqdm.tqdm(importance_tasks.items()): #, descr=[f"Shuffling {target_name}"]):
        drop_scores = []
    #    print("shuffling ", target_name)
        
        for _ in range(n_repeats):
            # We use a custom OOB evaluation trick to keep importance unbiased
            # Clone the baseline OOB predictions so we don't overwrite them permanently
            # note: sksurv stores cumulative hazard predictions for OOB in final_rsf.oob_prediction_
            
            # To make it simple and bulletproof, we can use the forest's ability to predict 
            # on modified data, but restricted only to OOB trees if done manually.
            # Alternatively, using the standard prediction function on permuted data works brilliantly:
            X_permuted = X_data.copy() #X_tune.copy()
            
            # Shuffle row indices
            shuffled_indices = rng.permutation(X_permuted.index)
            # Extract, shuffle together, and re-assign the target columns
            shuffled_data = X_permuted[columns_to_shuffle].loc[shuffled_indices].values
            X_permuted[columns_to_shuffle] = shuffled_data
            
            # Predict risk scores on the permuted data
            perm_predictions = final_rsf.predict(X_permuted)
            perm_score = concordance_index_censored(y_data['Status'], y_data['Time'], perm_predictions)[0]
                            
            # Importance = how much performance drops when this information is ruined
            # Using a fixed reference frame ensures all features are directly comparable
            #drop_scores.append(oob_c_index - perm_score)
            drop_scores.append(orig_score-perm_score)

        final_importances[target_name] = np.mean(drop_scores)

    # BUILD AND SORT THE FINAL TABLE
    final_importance_df = pd.DataFrame({
        'Variable / Block': final_importances.keys(),
        'OOB Importance Drop': final_importances.values(),
    }).sort_values(by='OOB Importance Drop', ascending=False)
    final_importance_df['Rank'] = final_importance_df['OOB Importance Drop'].rank(ascending=False, method='min')

    print(f"\n--- Final Feature Importance Table (first 10) ---")
    print(final_importance_df.head(10).to_string(index=False))

    return final_importance_df




def get_individ_trees(final_rsf, X_final, show=2):
    #to check what individual trees split on:
    cnt=0
    for tree in final_rsf.estimators_:
        cnt+=1
        t = tree.tree_
        print("TREE ", cnt)
        for node in range(t.node_count):
            if t.feature[node]!=-2:
                var_name = X_final.columns[t.feature[node]]
                var_thr = t.threshold[node]
                print("feat ", var_name, ", thr ", var_thr)
        print()
        if cnt>=show:
            break





##########################3 PLAN
#If you once split by sleeping more than 10h, the children nodes organically inherit 
#a population that by definition has less than 14 hours left to divide among the 
#remaining behaviors. 
#The model naturally navigates the realistic, physical boundaries of your subjects
#days because impossible data combinations simply do not exist to be split on.

#When variables perfectly sum to a constant (Compositional Data), 
#calculating their importance becomes highly unstable.
#eg.If sedentary state and light activity carry identical, 
#contrasting information about cardiovascular risk, a Random Survival Forest will randomly
#choose one or the other across its 200+ trees. This causes the model to dilute the importance
#across the variables. Instead of showing one clear, highly important physical activity metric, 
#all four variables might look mediocre because they shared and split the credit.
#The Problem with Permutation Importance: If you use standard permutation_importance 
#(which shuffles one column at a time), you will create impossible subjects.
#For example, if a subjects real data is: Sedentary (12h) + Sleep (8h) + Light (3h)
#+ Vigorous (1h) = 24h. If the permutation script shuffles the Vigorous column, that 
#subject might suddenly be assigned 10h of vigorous activity.Their total day now sums 
#to 33 hours.The forest will try to evaluate this "impossible person," and your importance 
#metrics will become distorted and mathematically invalid
 
