import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error,r2_score,mean_absolute_percentage_error,mean_absolute_error,root_mean_squared_error
import joblib
import json
import os

def train(path):
    df=pd.read_csv(path)
    X_train=df.drop(columns=["critical_temp"])
    y_train=df["critical_temp"]
    model_rf=RandomForestRegressor(max_depth=16, n_estimators= 46)
    model_rf.fit(X_train,y_train)
    

    return model_rf

def metrics(path,model):
    df=pd.read_csv(path)
    X_test=df.drop(columns=["critical_temp"])
    y_test=df["critical_temp"]

    y_pred=model.predict(X_test)
    mae=mean_absolute_error(y_test,y_pred)
    mse=mean_squared_error(y_test,y_pred)

    rmse=root_mean_squared_error(y_test,y_pred)
    mpe=mean_absolute_percentage_error(y_test,y_pred)
    R2_score=r2_score(y_test,y_pred)

    metrics={"Mean absolute error" : mae,
             "Mean sqaured error": mse,
             "Root mean squared error": rmse,
             "Mean absolute percentage error": mpe,
             "R2_score": R2_score}

    return metrics

if __name__=="__main__":
    model= train(r"data\processed\train.csv")
    os.makedirs("model",exist_ok=True)
    joblib.dump(model, "model/random_forest_model.pkl")
    metrics = metrics(r"data\processed\test.csv",model)
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    print("Model saved at ./model")
    print(metrics)





