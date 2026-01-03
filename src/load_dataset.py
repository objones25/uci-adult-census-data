import kagglehub
import pandas as pd
import os

def load_dataset(user_name:str, dataset_name:str,file_name:str):
    file_path=kagglehub.dataset_download(f"{user_name}/{dataset_name}")
    return pd.read_csv(os.path.join(file_path,file_name))

if __name__ == '__main__':
    df = load_dataset(user_name="sagnikpatra",dataset_name="uci-adult-census-data-dataset",file_name="adult_test.csv")
    print(df.head())
    print(df.shape)
    print(df.columns)