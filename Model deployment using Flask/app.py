from flask import Flask, render_template, request
import joblib
import os
import pandas as pd

app = Flask(__name__)

# Correct path to the model file
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
model_path = os.path.join(parent_dir, "model.pkl")
print(f"Corrected model path: {model_path}")

# Load the model
Model = joblib.load(model_path)

@app.route('/', methods=['GET'])
def index():
    return render_template("index.html", result=None)

@app.route('/', methods=['POST'])
def pre():
    txt = request.form['txt']
    
    # Keep text raw and let the pipeline handle preprocessing
    txt_series = pd.Series([txt])

    try:
        result = Model.predict(txt_series)
        result = result[0]
        print("Input text:", txt)
        print("Predicted:", result)
    except Exception as e:
        result = f"Error: {str(e)}"
    
    return render_template("index.html", result=result, text=txt)

if __name__ == "__main__":
    app.run(debug=True)
