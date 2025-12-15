# -*- coding: utf-8 -*-
"""
Created on Mon Dec  1 10:40:46 2025

@author: SOFYA
"""
#For each product id make a prediction of sales for the enxt day.
#base your predictions on all other columns in data frame for this product id.

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import r2_score
from sklearn.preprocessing import OneHotEncoder

from sklearn.inspection import permutation_importance


#IMPORTING DATA 
#Column Product Id: Unique for each product
 
sales_data_for_model=pd.read_csv("data/Sales_data_for_model.csv" )

#1 SHUFFLING DATA
sales_data_for_model=shuffle(sales_data_for_model,random_state=42)
sales_data_for_model.info()


#Task:
#choose part of the data set that you will be using to train your data
#(rows where"Sold_Date_datetime_and_next_29_days" not empty and sales_data_for_model["0-30 Days"] )
#remove Prod Id from sales_data_for_model,
#train model on part of the data set with Prod id removed.
#connect output of the model with corresponding Prod Id

# SELECTING ONLY ROWS WHERE "Sold_Date_datetime_and_next_29_days" and column "0-30 Days" ARE NOT EMPTY 
nans_per_column = sales_data_for_model.isna().sum()
sales_data_for_model=sales_data_for_model.loc[(~sales_data_for_model["Sold_Date_datetime_and_next_29_days"].isna()) &(~sales_data_for_model["0-30 Days"].isna())]


sales_data_for_model.info()

#2 SPLITTING DATA INTO INPUT VARIABLES AND OUTPUT VARIABLES
X=sales_data_for_model.drop(columns=["Sold_Date_datetime_and_next_29_days","Product_Id_Encoded"])
y=sales_data_for_model["Sold_Date_datetime_and_next_29_days"]


#3 SPLITTING TRAINING AND TEST SETS
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

#4 MODEL TRAINING
regressor=RandomForestRegressor(random_state=42,max_depth=4)
regressor.fit(X_train,y_train)


#5 PREDICT ON THE TEST SET
y_pred=regressor.predict(X_test)

#6 ASSESS ACCURACY OF THE MODEL

#6.1 Calculate R-squared
r_squared=r2_score(y_test,y_pred)
print(r_squared)

#6.2 Cross validation
cv=KFold(n_splits=4,shuffle=True,random_state=42)
cv_scores=cross_val_score(regressor,X,y,cv=cv,scoring="r2")
r2_score_regression=cv_scores.mean()

#6.3 Calculate adjusted r-squared
num_data_points,num_input_vars=X_test.shape
adjusted_r_2= 1 - (1 - r_squared) * (num_data_points - 1) / (num_data_points - num_input_vars - 1)


#7 CHECKING IMPORTANCE OF EACH VARIABLE


#7.1 Method 1(Square of residuals):

feature_importances=regressor.feature_importances_ #Array showing importance of each feature
feature_importances_df=pd.DataFrame(feature_importances)
feature_names=pd.DataFrame(X.columns)

feature_importance_summary=pd.concat([feature_names,feature_importances_df],axis=1)
feature_importance_summary.columns=["feature_name","importance_score"]


# Barchart feature-importance
import matplotlib.pyplot as plt

plt.barh(feature_importance_summary["feature_name"],feature_importance_summary["importance_score"],color="salmon" )
plt.title("Feature Importance of Random Forest")
plt.xlabel("Feature Importance")
plt.tight_layout()
plt.show()


#7.2 Method 2(Permutation importance):


#Repeating permutation(shuffling) 10 times for each feature
result = permutation_importance(regressor, X_test, y_test, n_repeats = 10, random_state = 42)

permutation_importances_df=pd.DataFrame(result["importances_mean"])
feature_names=pd.DataFrame(X.columns)
permutation_importance_summary=pd.concat([feature_names,permutation_importances_df],axis=1)
permutation_importance_summary.columns=["feature_name","permutation_importance"]
permutation_importance_summary=permutation_importance_summary.sort_values(by="permutation_importance")

plt.barh(permutation_importance_summary["feature_name"],permutation_importance_summary["permutation_importance"],color="salmon" )
plt.title("Permutation Importance of Random Forest")
plt.xlabel("Permutation Importance")
plt.tight_layout()
plt.show()


#8 EXPORTING OUR TRAINED MODEL
import pickle
pickle.dump(regressor,open("models/sales_prediction_random_forest_regression_model_not_using_prod_id.p", "wb"))



