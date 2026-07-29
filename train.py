from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle
import os
import json
from datetime import datetime

def main():
    iris = load_iris()
    X, y = iris.data,iris.target
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.1,random_state=100)

    ### trainining model
    model  = LogisticRegression()
    model.fit(X_train,y_train)

    ## prediction
    y_pred = model.predict(X_test)

    ### model name

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_filename = f"model_{timestamp}.pkl"

    ### saving the model
    mkdir = os.makedirs("artifacts",exist_ok=True)
    model_path = os.path.join("artifacts",model_filename)
    with open (os.path.join("artifacts",model_filename),'wb') as f:
        pickle.dump(model,f)

    print("model saved to",model_path)

    ### saving the metrics
    acc = accuracy_score(y_test,y_pred)
    metrics  = {"accuracy":float(acc)}
    with open (os.path.join("artifacts","metrics.json"),'w') as f:
        json.dump(metrics,f)

    print("metrics saved to metrics.json")

if __name__ == "__main__":
    main()