import pandas as pd
import pickle

#load the model
with open ("model/model.pkl","rb") as f:
    model=pickle.load(f)

model_version="1.0.0"
# Get class labels from model(Important for matching probabilities to class names)
class_labels=model.classes_.tolist()



def predict_output(user_input:dict):
    
    #convert the input to df
    input_df=pd.DataFrame([user_input])
    
    #predict the model
    predicted_class=model.predict(input_df)[0]
    
    #get probabilities for all classes
    probabilities=model.predict_proba(input_df)[0]
    confidence=max(probabilities)
    
    #create mapping : {classname:probabilities}
    class_probs=dict(zip(class_labels,map(lambda p: round(p,4),probabilities)))
    return {
        "predicted_category":predicted_class,
        "confidence":round(confidence,4),
        "class_probabilities":class_probs
    }