from src.logger import logger
from src.data_ingestion import data_ingestion
from src.data_preprocessing import data_preprocessing
from sklearn.model_selection import train_test_split
def main():

    # Step1 : Data_Ingestion
    df = data_ingestion()

    #Step-02 : Data_Preprocessing.
    X_train_resample,X_test_transform,y_train_resample,y_test = data_preprocessing(df)
    
    print("X_train_resample:", X_train_resample.shape)
    print("X_test_transform:", X_test_transform.shape)
    print("y_train_resample:", y_train_resample.shape)
    print("y_test:", y_test.shape)
main()