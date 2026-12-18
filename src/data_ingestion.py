
import pandas as pd
from src.logger import logger

def data_ingestion():
    try:

        '''
        * Problem Statement     :   To predict Customer Churn for
                                    a Telecommunications Company.

        * Objective             :   To predict customer churn by analyzing
                                    customer demographics, service usage and billing
                                    information using Machine Learning.

        * Independent Columns(X):   gender, SeniorCitizen, Partner, Dependents,
                                    tenure, PhoneService, MultipleLines,
                                    InternetService, OnlineSecurity, OnlineBackup,
                                    DeviceProtection, TechSupport, StreamingTV,
                                    StreamingMovies, Contract, PaperlessBilling,
                                    PaymentMethod, MonthlyCharges, TotalCharges

        * Target Column(y)      :   Churn

        * Model Type            :   Classification
        '''

        df = pd.read_csv(
            r"C:\MLOps_Customer_Churn_Prediction\data\raw\telco_customer_churn.csv"
        )

        logger.info(f'Data Ingestion Completed Successfully with {df.shape}')
        logger.info(f'Dataset Columns...{df.columns}')

        return df

    except FileNotFoundError as e:
        logger.exception(f'Exception Occurs...{e}')
        raise
