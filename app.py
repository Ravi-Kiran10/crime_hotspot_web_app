import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import os
import pandas as pd
import dash
from dash import html, dcc, Input, Output, State
import dash_bootstrap_components as dbc
import plotly.express as px
import joblib
import numpy as np

# Load data
df = pd.read_csv('data/crime_data_cleaned.csv', parse_dates=['Date'], dayfirst=False)
df.dropna(subset=['Latitude', 'Longitude', 'Primary Type'], inplace=True)

# Load ML models and encoders
model_type = joblib.load('model/crime_type_model.pkl')
model_zone = joblib.load('model/crime_zone_model.pkl')
le_type = joblib.load('model/label_encoder_type.pkl')
le_zone = joblib.load('model/label_encoder_zone.pkl')
kmeans = joblib.load('model/kmeans_zones.pkl')

# Extract crime types
crime_types = sorted(df['Primary Type'].unique())

# Initialize app
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.FLATLY])
server = app.server

# Layout
app.layout = dbc.Container([
    html.H2("📍 City Crime Hotspot Dashboard", className="text-center my-4 text-white bg-primary p-3 rounded"),

    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.Label("🔍 Crime Types", className="fw-bold"),
                    dcc.Dropdown(
                        id='crime-type-dropdown',
                        options=[{'label': c, 'value': c} for c in crime_types],
                        value=crime_types,
                        multi=True
                    ),

                    html.Br(),

                    html.Label("📅 Date Range", className="fw-bold"),
                    dcc.DatePickerRange(
                        id='date-picker',
                        min_date_allowed=df['Date'].min().date(),
                        max_date_allowed=df['Date'].max().date(),
                        start_date=df['Date'].min().date(),
                        end_date=df['Date'].max().date()
                    ),

                    html.Br(), html.Br(),

                    html.Label("🗺️ Map View", className="fw-bold"),
                    dcc.RadioItems(
                        id='map-toggle',
                        options=[
                            {'label': 'Crime Map (Markers)', 'value': 'standard'},
                            {'label': 'Cluster Map (Zones)', 'value': 'cluster'}
                        ],
                        value='standard',
                        labelStyle={'display': 'block'}
                    )
                ])
            ], color="light", className="shadow-sm p-2")
        ], width=3),

        dbc.Col([
            dbc.Card([
                dbc.CardHeader("🗺️ Map", className="bg-info text-white fw-bold"),
                dbc.CardBody([
                    html.Iframe(
                        id='map',
                        srcDoc=open('templates/crime_map.html', 'r').read(),
                        width='100%',
                        height='600',
                        style={"border": "2px solid #ddd", "borderRadius": "8px"}
                    )
                ])
            ], className="shadow-sm")
        ], width=9),
    ], className="my-3"),

    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("📊 Crime Type Distribution", className="bg-warning text-dark fw-bold"),
                dbc.CardBody([dcc.Graph(id='crime-bar-chart')])
            ], className="shadow-sm")
        ], width=6),

        dbc.Col([
            dbc.Card([
                dbc.CardHeader("📈 Crimes Over Time", className="bg-success text-white fw-bold"),
                dbc.CardBody([dcc.Graph(id='crime-time-series')])
            ], className="shadow-sm")
        ], width=6),
    ], className="my-3"),

    html.Hr(),

    html.H4("🔮 Predict Crime Type & Zone from Time", className="bg-dark text-white p-2 rounded"),

    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.Label("Hour (0–23)", className="fw-bold"),
                    dcc.Input(id='input-hour', type='number', min=0, max=23, placeholder="e.g. 15", className="form-control"),
                    html.Br(), html.Br(),

                    html.Label("Day (1–31)", className="fw-bold"),
                    dcc.Input(id='input-day', type='number', min=1, max=31, placeholder="e.g. 5", className="form-control"),
                    html.Br(), html.Br(),

                    html.Label("Month (1–12)", className="fw-bold"),
                    dcc.Input(id='input-month', type='number', min=1, max=12, placeholder="e.g. 6", className="form-control"),
                    html.Br(), html.Br(),

                    dbc.Button("🔍 Predict", id='predict-button', color='primary', className="mt-2")
                ])
            ], className="shadow-sm")
        ], width=3),

        dbc.Col([
            dbc.Card([
                dbc.CardHeader("📌 Prediction Output", className="bg-secondary text-white fw-bold"),
                dbc.CardBody([
                    html.Div(id='prediction-output', style={"fontSize": 22})
                ])
            ], className="shadow-sm")
        ])
    ], className="my-3")

], fluid=True, style={"backgroundColor": "#f8f9fa", "padding": "20px"})


# Dashboard update callback
@app.callback(
    [Output('map', 'srcDoc'),
     Output('crime-bar-chart', 'figure'),
     Output('crime-time-series', 'figure')],
    [Input('crime-type-dropdown', 'value'),
     Input('date-picker', 'start_date'),
     Input('date-picker', 'end_date'),
     Input('map-toggle', 'value')]
)
def update_dashboard(selected_types, start_date, end_date, map_toggle):
    filtered_df = df[
        (df['Primary Type'].isin(selected_types)) &
        (df['Date'] >= pd.to_datetime(start_date)) &
        (df['Date'] <= pd.to_datetime(end_date))
    ]

    type_counts = filtered_df['Primary Type'].value_counts()
    bar_chart = px.bar(
        x=type_counts.index,
        y=type_counts.values,
        labels={'x': 'Crime Type', 'y': 'Count'},
        title='Crime Type Distribution'
    )

    daily_counts = filtered_df.groupby(filtered_df['Date'].dt.date).size()
    time_series = px.line(
        x=daily_counts.index,
        y=daily_counts.values,
        labels={'x': 'Date', 'y': 'Crime Count'},
        title='Crimes Over Time'
    )

    map_file = 'templates/crime_map.html' if map_toggle == 'standard' else 'templates/cluster_map.html'
    with open(map_file, 'r') as f:
        map_html = f.read()

    return map_html, bar_chart, time_series

# Prediction callback
@app.callback(
    Output('prediction-output', 'children'),
    Input('predict-button', 'n_clicks'),
    [State('input-hour', 'value'),
     State('input-day', 'value'),
     State('input-month', 'value')]
)
def predict_crime_and_zone(n_clicks, hour, day, month):
    if n_clicks and None not in (hour, day, month):
        features = np.array([[hour, day, month]])
        pred_type = model_type.predict(features)[0]
        pred_zone = model_zone.predict(features)[0]

        crime = le_type.inverse_transform([pred_type])[0]
        zone = le_zone.inverse_transform([pred_zone])[0]

        return f"🚨 Predicted Crime: {crime} \n📍 Likely Zone: Zone {zone}"
    return "Enter values and click Predict"

# Run app
if __name__ == '__main__':
    app.run(debug=True)
