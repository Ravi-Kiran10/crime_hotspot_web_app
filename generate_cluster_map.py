import pandas as pd
import folium
from folium.plugins import MarkerCluster
import joblib

# Load data and KMeans model
df = pd.read_csv("data/crime_data_cleaned.csv", parse_dates=['Date'])
df.dropna(subset=['Latitude', 'Longitude'], inplace=True)
df = df[['Latitude', 'Longitude']]
# Optional: limit to speed up processing
if len(df) > 10000:
    df = df.sample(10000, random_state=42)


# Load trained KMeans model
kmeans = joblib.load("model/kmeans_zones.pkl")
df['Zone'] = kmeans.predict(df[['Latitude', 'Longitude']])

# Define colors for clusters
colors = ["red", "blue", "green", "purple", "orange"]

# Create map
m = folium.Map(location=[41.8781, -87.6298], zoom_start=11)

# Add points colored by zone
for idx, row in df.iterrows():
    folium.CircleMarker(
        location=[row['Latitude'], row['Longitude']],
        radius=2,
        color = colors[int(row['Zone']) % len(colors)],

        fill=True,
        fill_opacity=0.6
    ).add_to(m)

# Add cluster centers
centers = kmeans.cluster_centers_
for i, (lat, lon) in enumerate(centers):
    folium.Marker(
        location=[lat, lon],
        popup=f"Zone {i}",
        icon=folium.Icon(color=colors[i % len(colors)], icon='flag')
    ).add_to(m)

# Save map
m.save("templates/cluster_map.html")
print("✅ Cluster map saved as templates/cluster_map.html")
