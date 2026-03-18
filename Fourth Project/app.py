from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load the trained model we downloaded from Colab
with open('model.pkl', 'rb') as file:
    model = pickle.load(file)

# Route for the home page
@app.route('/')
def home():
    return render_template('index.html')

# Route that handles the prediction when the form is submitted
@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        # 1. Grab all the input data from the HTML form
        day = request.form['day']
        weather = request.form['weather']
        festival = int(request.form['festival'])
        customers = int(request.form['customers'])
        prev_day = int(request.form['prev_day'])
        prev_week = int(request.form['prev_week'])
        
        # 2. Recreate our Feature Engineering (Weekend Indicator)
        is_weekend = 1 if day in ['Saturday', 'Sunday'] else 0
        
        # 3. Create a blank dataframe using the exact columns the model learned during training
        # model.feature_names_in_ is a handy trick to guarantee the columns match perfectly
        input_data = pd.DataFrame(columns=model.feature_names_in_)
        input_data.loc[0] = 0  # Fill the row with 0s initially
        
        # 4. Insert our numerical inputs
        input_data['Expected_Customers'] = customers
        input_data['Festival'] = festival
        input_data['Previous_Day_Consumption'] = prev_day
        input_data['Previous_Week_Same_Day'] = prev_week
        input_data['Is_Weekend'] = is_weekend
        
        # 5. Insert our categorical inputs (recreating the One-Hot Encoding)
        # If the specific day or weather column exists, set it to 1
        day_col = f'Day_of_Week_{day}'
        weather_col = f'Weather_{weather}'
        
        if day_col in input_data.columns:
            input_data[day_col] = 1
        if weather_col in input_data.columns:
            input_data[weather_col] = 1
            
        # 6. Feed the processed row to the model to get the prediction
        prediction = model.predict(input_data)[0]
        
        # 7. Send the final number back to the webpage, rounded to the nearest whole meal
        return render_template('index.html', prediction_text=f'Recommended Meals to Prepare: {int(prediction)}')

if __name__ == "__main__":
    app.run(debug=True)