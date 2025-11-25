from scipy.io import arff
import numpy as np
import pandas as pd
import os
from sklearn.model_selection import train_test_split
import glob


DATA_DIR="data/processed"
def load_data(path):
    df=arff.loadarff(path)
    df=pd.DataFrame(df[0])
    train,holdout=train_test_split(df,test_size=0.2)
    validation,test=train_test_split(holdout,test_size=0.5)
    os.makedirs(DATA_DIR,exist_ok=True)
    train.to_csv(os.path.join(DATA_DIR,"train.csv"),index=False)
    validation.to_csv(os.path.join(DATA_DIR,"validation.csv"),index=False)
    test.to_csv(os.path.join(DATA_DIR,"test.csv"),index=False)

def save_to_csv():
    file=glob.glob("data/raw/*.arff")
    load_data(file[0])


if __name__== "__main__":
    save_to_csv()
    

