import os
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib

# Ensure model directory exists
os.makedirs("model", exist_ok=True)

# Load data
df = pd.read_csv("data/crime_data_cleaned.csv", parse_dates=['Date'])
df.dropna(subset=['Latitude', 'Longitude', 'Primary Type'], inplace=True)

# Extract features
df['Hour'] = df['Date'].dt.hour
df['Day'] = df['Date'].dt.day
df['Month'] = df['Date'].dt.month

# Limit to top 5 crime types
top_crimes = df['Primary Type'].value_counts().nlargest(5).index
df = df[df['Primary Type'].isin(top_crimes)]

# Run KMeans to generate location zones
k = 5  # most convenient and interpretable
coords = df[['Latitude', 'Longitude']]
kmeans = KMeans(n_clusters=k, random_state=42)
df['Zone'] = kmeans.fit_predict(coords)

# Save the cluster centers (to visualize later)
joblib.dump(kmeans, 'model/kmeans_zones.pkl')

# Encode labels
le_type = LabelEncoder()
le_zone = LabelEncoder()
df['CrimeLabel'] = le_type.fit_transform(df['Primary Type'])
df['ZoneLabel'] = le_zone.fit_transform(df['Zone'])

# Features: only temporal
X = df[['Hour', 'Day', 'Month']]
y_type = df['CrimeLabel']
y_zone = df['ZoneLabel']

# Train models
X_train, X_test, y_type_train, y_type_test, y_zone_train, y_zone_test = train_test_split(
    X, y_type, y_zone, test_size=0.2, random_state=42
)

clf_type = RandomForestClassifier(n_estimators=100, random_state=42)
clf_zone = RandomForestClassifier(n_estimators=100, random_state=42)

clf_type.fit(X_train, y_type_train)
clf_zone.fit(X_train, y_zone_train)

# Save models and encoders
joblib.dump(clf_type, 'model/crime_type_model.pkl')
joblib.dump(clf_zone, 'model/crime_zone_model.pkl')
joblib.dump(le_type, 'model/label_encoder_type.pkl')
joblib.dump(le_zone, 'model/label_encoder_zone.pkl')

print("✅ Model training completed and saved: crime type + crime zone")
