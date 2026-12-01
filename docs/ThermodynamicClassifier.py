import vTPU
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

# Load written numbers
X, y = load_digits(return_X_y = True)

X = X / 16.0

# Ready train and test
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create Vtpu
model = vTPU.ThermodynamicClassifier(
    inputs=64,
    outputs=10,
    temperature=1.0
)

# Train
model.fit(X_train, y_train)

# Predict

predictions = model.predict(X_test, cycles = 500)

accuracy = np.mean(predictions == y_test)

print("Precission: ", accuracy * 100, "%")