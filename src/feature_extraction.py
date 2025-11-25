import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import os

DATA_DIR="data/processed_pca"
processed="data/processed"


def pca_transform(path):
    os.makedirs(DATA_DIR,exist_ok=True)
    df_train=pd.read_csv(os.path.join(path,"train.csv"))
    X_train_df=df_train.drop(columns=["critical_temp"])
    y_train_df=df_train[["critical_temp"]]

    std=StandardScaler()
    X_train_scaled=std.fit_transform(X_train_df)

    pca = PCA(11)
    pca.fit(X_train_scaled)

    X_train=pca.transform(X_train_scaled)
    X_train=pd.DataFrame(X_train)
    train=pd.concat([X_train,y_train_df],axis=1)
    train.to_csv(os.path.join(DATA_DIR,"train.csv"),index=False)


    df_val=pd.read_csv(os.path.join(path,"validation.csv"))
    X_val_df=df_val.drop(columns=["critical_temp"])
    y_val_df=df_val[["critical_temp"]]

    X_val_scaled=std.transform(X_val_df)
    X_val=pca.transform(X_val_scaled)

    X_val=pd.DataFrame(X_val)

    val=pd.concat([X_val,y_val_df],axis=1)
    val.to_csv(os.path.join(DATA_DIR,"validation.csv"),index=False)


    df_test=pd.read_csv(os.path.join(path,"test.csv"))
    X_test_df=df_test.drop(columns=["critical_temp"])
    y_test_df=df_val[["critical_temp"]]

    X_test_scaled=std.transform(X_test_df)
    X_test=pca.transform(X_test_scaled)

    X_test=pd.DataFrame(X_test)

    test=pd.concat([X_test,y_test_df],axis=1)
    test.to_csv(os.path.join(DATA_DIR,"test.csv"),index=False)

def save_to_csv():
    pca_transform(processed)

if __name__=="__main__":
    save_to_csv()






    

