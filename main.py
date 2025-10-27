import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Generate synthetic data simulating Curiosity rover measurements
np.random.seed(42)  # for reproducibility
data = {
    'Sample_ID': range(1, 51),
    'Latitude': np.random.uniform(-5, 5, 50),  # Latitude within Gale Crater
    'Longitude': np.random.uniform(137, 138, 50),  # Longitude within Gale Crater
    'Clay_Content': np.random.normal(20, 5, 50),  # Percentage of clay minerals
    'Sulfate_Content': np.random.normal(15, 3, 50), # Percentage of sulfate minerals
    'Iron_Oxide_Content': np.random.normal(10, 2, 50), # Percentage of iron oxide
    'pH': np.random.normal(7.5, 0.5, 50),  # pH level
    'Redox_Potential': np.random.normal(0, 0.2, 50),  # Redox potential (mV)
    'Organic_Carbon': np.random.exponential(5, 50), # Organic carbon content (ppm)
    'Water_Activity': np.random.normal(0.8, 0.1, 50) # Water activity (0-1)
}

df = pd.DataFrame(data)

# Exploratory Data Analysis

# 1. Descriptive Statistics
print("Descriptive Statistics:\n", df.describe())

# 2. Histograms for key variables
plt.figure(figsize=(12, 8))
plt.subplot(2, 2, 1)
sns.histplot(df['Clay_Content'], kde=True)
plt.title('Clay Content Distribution')

plt.subplot(2, 2, 2)
sns.histplot(df['pH'], kde=True)
plt.title('pH Distribution')

plt.subplot(2, 2, 3)
sns.histplot(df['Organic_Carbon'], kde=True)
plt.title('Organic Carbon Distribution')

plt.subplot(2, 2, 4)
sns.histplot(df['Water_Activity'], kde=True)
plt.title('Water Activity Distribution')

plt.tight_layout()
plt.show()

# 3. Scatter plots to explore relationships
plt.figure(figsize=(10, 6))
plt.scatter(df['Clay_Content'], df['Organic_Carbon'])
plt.xlabel('Clay Content (%)')
plt.ylabel('Organic Carbon (ppm)')
plt.title('Clay Content vs. Organic Carbon')
plt.show()

plt.figure(figsize=(10, 6))
plt.scatter(df['pH'], df['Water_Activity'])
plt.xlabel('pH')
plt.ylabel('Water Activity')
plt.title('pH vs. Water Activity')
plt.show()

# 4. Correlation matrix
correlation_matrix = df.corr()
plt.figure(figsize=(8, 6))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix')
plt.show()

# 5. Box plots for categorical comparisons (if applicable - creating a synthetic one)
df['Habitable'] = np.where((df['pH'] > 6.5) & (df['pH'] < 8.5) & (df['Water_Activity'] > 0.7), 'Yes', 'No')

plt.figure(figsize=(8, 6))
sns.boxplot(x='Habitable', y='Organic_Carbon', data=df)
plt.title('Organic Carbon by Habitability')
plt.show()

print("\nValue counts for Habitability:\n", df['Habitable'].value_counts())