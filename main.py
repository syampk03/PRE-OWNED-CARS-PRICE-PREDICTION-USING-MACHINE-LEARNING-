import numpy as np
from flask import Flask,jsonify,render_template,request
import pickle


import os
print(os.path.getsize("my_model.pkl"))


with open("my_model.pkl", "rb") as f:
    model = pickle.load(f)

# from keras import models
file=open('my_model.pkl','rb')
model=pickle.load(file)

#file.close()

app=Flask(__name__)

@app.route('/',methods=['GET','POST'])
def hello_world():
    if request.method == 'POST':
        mydict=request.form
        Kilometers_Driven=mydict['Kilometers_Driven']
        Fuel_Type=mydict['Fuel_Type']
        Transmission=mydict['Transmission']
        Exhaust_Type=mydict['Exhaust_Type']
        ECU_Remap=mydict['ECU_Remap']
        Tuning_Stage=mydict['Tuning_Stage']
        Manufacturing_Year=mydict['Manufacturing_Year']
        Brand=mydict['Brand']
        Model=mydict['Model']
        Suspension_Modification=mydict['Suspension_Modification']

        
        
        input_feature=[Brand,Model,Manufacturing_Year,Kilometers_Driven,Fuel_Type,Transmission,Tuning_Stage,ECU_Remap,Exhaust_Type,Suspension_Modification]
        #input_feature=[100,1,45,1,1,0]

        #input_feature=[1,-1,0,1,-1,0,0,1,0]
        infprob=model.predict([input_feature])
        
        #infprob = infprob*100
        return render_template('result.html',inf=infprob)
   
    return render_template('index.html')
   
if __name__ == '__main__'  :
    app.run(debug=False) 
