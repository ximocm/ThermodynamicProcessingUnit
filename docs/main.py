import numpy as np
import matplotlib.pyplot as plt

from network import Network
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


# Cargar los datos
digits = load_digits()

X = digits.data / 16.0
y = digits.target

# Separar entrenamiento y evaluación
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Crear la red
network = Network()

# Entrenar
network.train(
    X_train,
    y_train,
    epochs=1200,
    lr=0.5
)

# Evaluar
predictions = network.predict(X_test)

accuracy = np.mean(predictions == y_test)

print("Accuracy:", accuracy)

index = 0

image = X_test[index]

prediction = network.predict(image)[0]
probabilities = network.probabilities(image)[0]

print("Real:", y_test[index])
print("Prediction:", prediction)

for number, probability in enumerate(probabilities):
    print(f"{number}: {probability:.2%}")

plt.imshow(image.reshape(8, 8), cmap="gray")
plt.title(f"Prediction: {prediction}")

plt.savefig("prediction.png", dpi=300, bbox_inches="tight")
plt.close()