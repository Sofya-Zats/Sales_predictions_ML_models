# -*- coding: utf-8 -*-
"""
Created on Mon Dec  1 10:40:46 2025

@author: SOFYA
"""
#For each product id make a prediction of sales for the enxt day.
#base your predictions on all other columns in data frame for this product id.

import pandas as pd



#1.IMPORTING DATA WITH SALES
Sales_df=pd.read_csv(
                     "data/Sales_data_all_history_cleaned.csv",
                     dtype={"Product Id":str,
                                                "MPN": str, 
                                                "Name": str
                                                }                   
                     )



#2.ADDING COLUMN "Sold_Date_datetime_and_next_29_days"

#GOAL:FOR EACH PRODUCT ADDING COLUMN "Sold_next_30_days" CONTAINING TOTAL NUMBER
# OF SALES DURING NEXT 30 DATES AVAILABLE IN DATASET




all_product_id=[]
all_product_id=Sales_df["Product Id"].unique().tolist()


#Delete later:Creating copy of data base
Sales_df_2=Sales_df.copy(deep=True)

#STRATEGY: 
#WE WILL CREATE DATA FRAME WITH RECORDS ONLY FOR INDIVIDUAL PRODUCT ID
#THEN WITHIN THIS SMALLER DATAFRAME:FOR EACH DATE WE WILL
#CALCULATE SUM OF "Sold Last 24h"  FOR FOLLOWING 30 DAYS.
#WE WILL CALL THIS NEW COLUMN "Sum_next_30_rows".
#THEN WE WILL UPDATE CELLS IN A COLUMN "Sold_next_30_days" IN OUR MAIN DATA FRAME WITH VALUES OF "Sum_next_30_rows"


#Adding new column "Sold_next_30_days" and filling it up with "0"
Sales_df_2["Sold_Date_datetime_and_next_29_days"]=pd.NA
single_product_df=pd.DataFrame()



for p_id in all_product_id:
    
    #STEP 1:CREATING DATA FRAME FOR INDIVIDUAL PRODUCT ID
    #       AND CALCULATING NUMBER OF SOLD ITEMS TODAY AND NEXT 29 DAYS
    
    #Selecting only rows with our selected product Id into a new dataframe
    single_product_df=Sales_df.loc[Sales_df['Product Id']==p_id].reset_index()
    #Sorting new dataframe by date (oldest dates are first)
    single_product_df = single_product_df.sort_values(by="Date_datetime",ascending=False)
    #For each date:summarizing "Sold Last 24h" of the next 30 days.
    #Important:we will always summarizeinformation of 30 days.
    #          even if nOt consequent.
    #For example if sales for Jan 29th is missing in our data set, we
    #:will still summarize 30 days: Jan1,Jan2...Jan27,Jan28,_,Jan30,Feb1
    single_product_df["Sold_Date_datetime_and_next_29_days"] = (
    single_product_df["Sold Last 24h"]
      .shift(1)                      
      .rolling(window=30)
      .sum()
    )
    
   
    # IMPORTANT: COLUMN "Sold_next_30_days" CONTAINS TOTAL NUMBER OF ITEMS
    # THAT WERE SOLD TODAY AND DURING NEXT 29 DAYS
    
    #STEP 2: FILLING UP COLUMN "Sold_next_30_days" OF MAIN DATA FRAME
    #        WITH VALUES OF "Sold_next_30_days"  FOR CORRESPONDING 
    #        "Product Id" AND "Date_datetime"
    
    # "within loop" data frame for this specific Product Id=p_id
    single_product_df= single_product_df[["Product Id","Date_datetime","Sold_Date_datetime_and_next_29_days"]]  
    
    
    #Step 2.1 
    #Left merging  main df Sales_df and small df single_product_df
    #Explanation:we are adding a new column to Sales_df_2.
                 #This column will contain "Sold_next_30_days" for in rows that correspond to 
                 #current prod_id.
    
    Sales_df_2 = Sales_df_2.merge(
    single_product_df,
    on=["Product Id", "Date_datetime"],
    how="left",
    suffixes=("", "_new")
)

    #Step 2.2
    #Substituting NaN values in  "Sold_next_30_days" where available
    #Explanation: If row with Product Id=p_id has "missing value" in column
    #              "Sold_next_30_days"
    #              then we fill this missing value with this row's value 
    #              in column "Sold_next_30_days_new"
    Sales_df_2["Sold_Date_datetime_and_next_29_days"] = (
    Sales_df_2["Sold_Date_datetime_and_next_29_days"].fillna(Sales_df_2["Sold_Date_datetime_and_next_29_days_new"])
                                      )      
    # Drop the helper column
    Sales_df_2 = Sales_df_2.drop(columns=["Sold_Date_datetime_and_next_29_days_new"])
    


#3. SELECTING ONLY COLUMNS THAT DIRECTLY AFFECT OUTPUT COLUMN  "Sold_Date_datetime_and_next_29_days"
sales_data_for_model=Sales_df_2 [["Product_Id_Encoded","0-30 Days","30-60 Days","60-90 Days","Month","Day",
                       "DayOfYear","Sold_Date_datetime_and_next_29_days"]]


sales_data_for_model.to_csv("data/Sales_data_for_model.csv",index=False)
"""
selected_rows = df.iloc[0:50]
Sales_df_2.iloc[0:50].to_csv("data/example_before_encoding.csv",index=False)
"""