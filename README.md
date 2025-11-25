This project builds a machine learning pipeline to predict the critical temperature of superconducting materials using data from OpenML.  
The dataset contains atomic, electronic, and material related features, and the goal is to build a model that can estimate the critical temperature at which materials starts exhibiting superconductor behaviour  

Source: OpenML Superconductor Dataset  

Link: https://openml.org/search?type=data&sort=runs&status=active&qualities.NumberOfInstances=between_10000_100000&id=44964)

## <u>Tech stack</u>

**DVC for pipeline & dataset versioning**

**MLflow for experiment tracking**

**Scikit-learn / XGBoost for modeling**

**Python (NumPy + Pandas) for preprocessing**

.  
│── src/  
│   ├── data_ingestion.py  
│   ├── feature_extraction.py  
│   └── model_train_n_eval.py  
│  
│── data/raw         
│── model/  
│── metrics.json       
│── dvc.yaml            
│── requirements.txt  
│── README.md  



