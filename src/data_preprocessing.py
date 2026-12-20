
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler,OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from imblearn.over_sampling import SMOTE 

def data_preprocessing(df):
   

    # Step1: Drop duplicated values
    # Step2: Feature Engineering (Optional)**
    # Step3: Split the dataset into Indepedent columns {X} and target column {y}
    # Step4: Split the dataset into {train} Seen and {test} Unseen data
    # Step5: Split the dataset into numerical and categorical columns. 
    # Step6: Build numerical and categorical pipeline.
    # Step7: ColumnTransformer to concat numerical and categorical columns.
    # Step8: Use transformer on train and test data.
    # Step9: Use Smote Technique to balance Target Column.
    # Step10: Return the data values


        #Step-01 : Drop duplicate values.
        df.drop_duplicates(inplace = True)
       


        #Step-02 : Feature Engineering(Optional).


        #Step-03 : Split the dataset into X and y.
        X = df.drop(columns= ['customerID','Churn'])  #Independent Column
        y = df['Churn']                                #Dependent Column


        #Step-04 : Split the dataset into Train(Seen) and Test(Unseen) data.
        X_train,X_test,y_train,y_test = train_test_split(X,y,
                                                        test_size=0.3,
                                                        random_state=1,
                                                        stratify = y
                                                        )


        #Step-05 : Split the dataset into numerical and categorical columns.
        numerical_col = X_train.select_dtypes(exclude = 'object').columns
        categorical_col = X_train.select_dtypes(include = 'object').columns


        #Step-06 : Build numerical and categorical pipeline.
        numerical_pipeline = Pipeline([('imputation',SimpleImputer(strategy = 'constant',fill_value = 0)),
                                       ('scaling',MinMaxScaler())])

        categorical_pipeline = Pipeline([('imputation',SimpleImputer(strategy = 'most_frequent')),
                                        ('encoding',OneHotEncoder(handle_unknown = 'ignore'))])


        #Step-07 : ColumnTransformer to concat numerical and categorical columns.
        transformer = ColumnTransformer([('numerical_pipeline',numerical_pipeline,numerical_col),
                                         ('categorical_pipeline',categorical_pipeline,categorical_col)])


        #Step-08 : Use transformer on train and test data.
        X_train_transform = transformer.fit_transform(X_train)  #Seen Data
        X_test_transform = transformer.transform(X_test)        #Unseen Data


        
        #Step-09 : Use Smote Technique to balance Target Column.
        smote = SMOTE(random_state = 1)
        X_train_resample,y_train_resample = smote.fit_resample(X_train_transform,y_train)


        #Return the data values.
        return X_train_resample,X_test_transform,y_train_resample,y_test