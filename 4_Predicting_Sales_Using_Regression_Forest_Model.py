# -*- coding: utf-8 -*-
"""
Created on Thu Dec 11 23:08:31 2025

@author: SOFYA
"""
#Import required packages
import pandas as pd
import matplotlib.pyplot as mp
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import pickle

from sklearn.preprocessing import OneHotEncoder

#1. IMPORT  DATA
sales_data_for_model=pd.read_csv("data/Sales_data_for_model.csv")

sales_data_for_prediction=sales_data_for_model.copy(deep=True)

#2.SELECTING RELEVANT ROWS

# NOTE 1: FOR TESTING PURPOSES WE ARE SELECTING ONLY ROWS WHERE "Sold_Date_datetime_and_next_29_days" IS NOT EMPTY 
# SO THAT WE COULD COMPARE PREDICTION WITH ACTUAL SALES DATA  AND EVALUATE OUR MODEL.


#NOTE 2: if you want to make predictions for rows with unknown result, use following line instead:
#sales_data_for_prediction=sales_data_for_prediction.loc[(sales_data_for_prediction["Sold_Date_datetime_and_next_29_days"].isna()) &(~sales_data_for_prediction["0-30 Days"].isna())]

sales_data_for_prediction=sales_data_for_prediction.loc[(~sales_data_for_prediction["Sold_Date_datetime_and_next_29_days"].isna()) &(~sales_data_for_prediction["0-30 Days"].isna())]


#DROPPING OUTPUT COLUMN "Sold_Date_datetime_and_next_29_days"
sales_data_for_prediction=sales_data_for_prediction.drop(["Sold_Date_datetime_and_next_29_days","Product_Id_Encoded"],axis=1)


#3. IMPORT PRETRAINED MODEL 
regressor=pickle.load(open("models/sales_prediction_random_forest_regression_model_not_using_prod_id.p","rb"))

#4. MAKING PREDICTION USING PRETRAINED MODEL
sales_data_for_prediction["Prediction_sales_next_30_days"]=regressor.predict(sales_data_for_prediction)




#5. ADDING "PRODUCT ID" TO CORRESPONDING PREDICTION AND EXPORTING RESULTS INTO .CSV FILE
prediction_and_product_id = pd.concat([sales_data_for_model,sales_data_for_prediction], axis=1)
prediction_and_product_id=prediction_and_product_id[["Product_Id_Encoded","0-30 Days","30-60 Days",
                                                       "60-90 Days","Month","Day","DayOfYear",
                                                       "Sold_Date_datetime_and_next_29_days",
                                                       "Prediction_sales_next_30_days"]]

prediction_and_product_id=prediction_and_product_id.loc[:, ~prediction_and_product_id.columns.duplicated()] 
#comparison=pd.merge(sales_data_for_model,sales_data_for_prediction,on=["0-30 Days","30-60 Days","60-90 Days","Month","Day","DayOfYear"],how="left")
prediction_and_product_id["error"]=prediction_and_product_id["Prediction_sales_next_30_days"]-prediction_and_product_id["Sold_Date_datetime_and_next_29_days"]
prediction_and_product_id["error_percentage_from_true_sales"]=(prediction_and_product_id["error"]/prediction_and_product_id["Sold_Date_datetime_and_next_29_days"])*100
#demo=prediction_and_product_id[["Product_Id_Encoded","Sold_Date_datetime_and_next_29_days","Month","Day","DayOfYear","Prediction_sales_next_30_days","error","error_percentage_from_true_sales"]]


prediction_and_product_id.to_csv("data/Predictions_made_not_using_prod_id.csv")
