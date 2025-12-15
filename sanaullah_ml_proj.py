from flask import Flask, request, jsonify, render_template
import pandas as pd
import joblib

app = Flask(__name__)

# Load the trained model and X_train_columns
try:
    model = joblib.load('random_forest_model.joblib')
    X_train_columns = joblib.load('X_train_columns.joblib')
except FileNotFoundError:
    print("Error: Model or X_train_columns file not found. Please ensure 'random_forest_model.joblib' and 'X_train_columns.joblib' are in the same directory as this script, or provide the full path.")
    exit()

# Helper function to preprocess input (adapted for form data)
def preprocess_input(data_dict):
    # Ensure boolean-like inputs are integers. 'on' is the value for a checked checkbox.
    data_dict['required_car_parking_space'] = int(data_dict.get('required_car_parking_space', 'off') == 'on')
    data_dict['repeated_guest'] = int(data_dict.get('repeated_guest', 'off') == 'on')

    # Convert numerical inputs to appropriate types
    for key in ['no_of_adults', 'no_of_children', 'no_of_weekend_nights', 'no_of_week_nights',
                 'lead_time', 'no_of_previous_cancellations', 'no_of_previous_bookings_not_canceled',
                 'avg_price_per_room', 'no_of_special_requests']:
        data_dict[key] = float(data_dict.get(key, 0)) # Use float then int for whole numbers

    # Calculate total_nights
    data_dict['total_nights'] = data_dict['no_of_weekend_nights'] + data_dict['no_of_week_nights']

    input_data = {col: 0 for col in X_train_columns}

    # Populate numerical and binary features
    for feature in ['no_of_adults', 'no_of_children', 'required_car_parking_space', 'lead_time',
                    'repeated_guest', 'no_of_previous_cancellations', 'no_of_previous_bookings_not_canceled',
                    'avg_price_per_room', 'no_of_special_requests', 'total_nights']:
        input_data[feature] = data_dict.get(feature, 0)

    # Handle one-hot encoded 'type_of_meal_plan'
    type_of_meal_plan = data_dict.get('type_of_meal_plan', 'Meal Plan 1')
    if type_of_meal_plan == 'Meal Plan 2':
        if 'type_of_meal_plan_Meal Plan 2' in input_data: input_data['type_of_meal_plan_Meal Plan 2'] = 1
    elif type_of_meal_plan == 'Meal Plan 3':
        if 'type_of_meal_plan_Meal Plan 3' in input_data: input_data['type_of_meal_plan_Meal Plan 3'] = 1
    elif type_of_meal_plan == 'Not Selected':
        if 'type_of_meal_plan_Not Selected' in input_data: input_data['type_of_meal_plan_Not Selected'] = 1

    # Handle one-hot encoded 'room_type_reserved'
    room_type_reserved = data_dict.get('room_type_reserved', 'Room_Type 1')
    if room_type_reserved != 'Room_Type 1':
        if f'room_type_reserved_{room_type_reserved}' in input_data: input_data[f'room_type_reserved_{room_type_reserved}'] = 1

    # Handle one-hot encoded 'market_segment_type'
    market_segment_type = data_dict.get('market_segment_type', 'Online')
    if market_segment_type == 'Corporate':
        if 'market_segment_type_Corporate' in input_data: input_data['market_segment_type_Corporate'] = 1
    elif market_segment_type == 'Offline':
        if 'market_segment_type_Offline' in input_data: input_data['market_segment_type_Offline'] = 1
    elif market_segment_type == 'Online':
        if 'market_segment_type_Online' in input_data: input_data['market_segment_type_Online'] = 1
    elif market_segment_type == 'Complementary':
        if 'market_segment_type_Complementary' in input_data: input_data['market_segment_type_Complementary'] = 1

    return pd.DataFrame([input_data], columns=X_train_columns)

@app.route('/', methods=['GET', 'POST'])
def home():
    prediction_result = None
    if request.method == 'POST':
        # Process form submission
        data = request.form.to_dict() # Get form data as dictionary

        try:
            input_df = preprocess_input(data)
            prediction = model.predict(input_df)[0]
            prediction_result = "Canceled" if prediction == 1 else "Not Canceled"
        except Exception as e:
            prediction_result = f"Error: {str(e)}"

    # Render the HTML template, passing the prediction result if available
    return render_template('index.html', prediction_result=prediction_result)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
