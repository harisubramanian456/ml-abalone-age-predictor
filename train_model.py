import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
import pickle

# Load dataset
df = pd.read_csv('abalone.csv')

# Features and target
X = df[['Length', 'Diameter', 'Height', 'Whole weight',
        'Shucked weight', 'Viscera weight', 'Shell weight']]
y = df['Rings']

# Split data
xtrain, xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=0
)

# Train model
model = KNeighborsRegressor(n_neighbors=10)
model.fit(xtrain, ytrain)

# Save model
with open('abalone_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("Model saved as abalone_model.pkl")