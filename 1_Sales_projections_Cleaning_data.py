# -*- coding: utf-8 -*-
"""
Created on Sat Nov 29 22:03:08 2025

@author: SOFYA
"""
"""

1.Create algorithm implementing machine learnng algorithm for prediction
  to create predictions for column Projections. 
  Column Projections contains number of units of each product that will be sold next day.
"""
import pandas as pd

file_path = "data/Inventory Management.xlsx"

#1.UPLOADING THE DATA FROM EXCEL BOOK
xls = pd.ExcelFile(file_path)

# Get the list of sheet names
sheet_names = xls.sheet_names

# Count the number of sheets
num_sheets = len(sheet_names)
    
            
            #READING EACH SHEET INTO A DATA FRAME AND ADDING IT TO THE LIST OF DATA FRAMES
df_list = []

iter=0




#WE NEED TO CREATE ADDTNL COLUMN CONTAINING DATE OF EACH SHEET
for sheet_name_ in xls.sheet_names:
    #Some of the columns in spreadsheets have '
    #     name of the product containing numbers.
    #     Python reads these columns as numbers.
    #     To prevent this,we need to read these specific columns as string format.
    df_ = pd.read_excel(xls, sheet_name=sheet_name_,dtype={"Product Id":str,
                                                    "MPN": str, 
                                                    "Name": str})
    #Adding column with a date.
    #To extract a date we use a name of a sheet in a excel workbook.
    
    df_["Date"]=sheet_name_ 
    df_list.append(df_)
    iter+=1
    print(f"Excel sheet #{ iter} was succesfully read")
print(f"Iterated through all of the sheets in a book. \nAppended contents of {iter} excel sheets to the list of data frames")

  

           #MAKING SURE THAT EACH DATA FRAME IN A LIST HAS EXACTLY SAME COLUMNS IN EXACTLY SAME ORDER
        
#From each dataframe we we will extract columns that we need for our prediction
#and will remove columns that we don't need. 
#Now each data frame will have a set of same columns 
#neatly organized in the exact same order.

selected_columns_df_list=[]
iter=0
for df in df_list:   
    try:
        iter+=1
        selected_columns_DF=df[[  "Date",
                                  "MPN","Product Id","Name",
                                  "Sold Last 24h",
                                  "0-30 Days","30-60 Days","60-90 Days",
                                  "Sales","Sold Qty","Orders Qty",
                                  "Projection"
                                  ]]
        selected_columns_df_list.append(selected_columns_DF)
        print(f"Excel sheet number {iter} was succesfully appended to a list")
    except KeyError:
        print(f"Data frame number {iter} doesn't have columns we are interested in. \nSkipping over to the next data frame in the list")
        break
        
    
        #CONCATENATING ALL DATAFRAMES FROM A LIST OF DATA FRAMES INTO A ONE UNITED DATAFRAME
Sales_DF = pd.concat(selected_columns_df_list, ignore_index=True)
print(f"Concatenated all of the data frames into a single data frame")

Sales_DF.info()


    #CLEANING DATA


#Removing records with duplicate data
#Removing "Hazmat" sheets as they contain duplicate records of sales data
Hazmat_Df=Sales_DF.loc[Sales_DF["Date"].str.contains('Hazmat', case=False, na=False)]
Sales_DF=Sales_DF.loc[~ Sales_DF["Date"].str.contains('Hazmat', case=False, na=False)]

#Removing records that came from sheets with "(2)" in a name of a sheet 
#as they contain duplicate records for sale data.
Sales_DF=Sales_DF.loc[~ Sales_DF["Date"].str.contains('(2)', case=False, na=False)]


#ADDING COLUMN "Product Id" IN A  NUMERICAL FORMAT 
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
Sales_DF['Product_Id_Encoded'] = le.fit_transform(Sales_DF ['Product Id'])


#Adding columns with dates
Sales_DF['Month']=Sales_DF['Date'].str[:2]
Sales_DF['Day']=Sales_DF['Date'].str[2:]
Sales_DF['Year'] ="2025"
Sales_DF['Date_str']=Sales_DF['Year'].astype(str) +"-"+ Sales_DF['Month'].astype(str)+"-"+Sales_DF['Day'].astype(str)
Sales_DF['Date_datetime'] = pd.to_datetime(Sales_DF['Date_str'], format='%Y-%m-%d')
Sales_DF=Sales_DF.drop(["Date","Year"],axis=1)


Sales_DF['Date_datetime'] = pd.to_datetime(Sales_DF['Date_str'])
#Adding "day of the week" to base our predictions on day of the week as well
Sales_DF['DayOfWeek'] = Sales_DF['Date_datetime'].dt.dayofweek

#Adding "day of the year" to base our predictions on  seasonality as well
Sales_DF['DayOfYear'] = Sales_DF['Date_datetime'].dt.dayofyear


Sales_DF['Date_plus_30'] = Sales_DF['Date_datetime'] + pd.Timedelta(days=30)
Sales_DF['Date_minus_30'] = Sales_DF['Date_datetime'] - pd.Timedelta(days=30)

Sales_DF.to_csv("data/Sales_data_all_history_cleaned.csv", index=False)






 






