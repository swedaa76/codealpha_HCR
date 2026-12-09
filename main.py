import gzip
import numpy as np

with open("data/train-images", "rb") as f:
    f.read(16)
    images = np.frombuffer(f.read(), dtype=np.uint8)

images = images.reshape(-1, 28, 28)

print("Total training images:", len(images))
print("Image size:", images[0].shape)
with open("data/train-labels", "rb") as f:
    f.read(8)
    labels = np.frombuffer(f.read(), dtype=np.uint8)

print("Total labels:", len(labels))
print("First 10 labels:", labels[:10])
with open("data/test-images", "rb") as f:
    f.read(16)
    test_images = np.frombuffer(f.read(), dtype=np.uint8)

test_images = test_images.reshape(-1, 28, 28)

print("Total testing images:", len(test_images))
# Convert images into 1D arrays
X_train = images.reshape(len(images), -1)
X_test = test_images.reshape(len(test_images), -1)

# Normalize pixel values
X_train = X_train / 255.0
X_test = X_test / 255.0

# Convert labels from 1-26 to 0-25
y_train = labels - 1
with open("data/test-labels", "rb") as f:
    f.read(8)
    test_labels = np.frombuffer(f.read(), dtype=np.uint8)

print("Total testing labels:", len(test_labels))
y_test = test_labels - 1

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)
print("Number of classes:", len(np.unique(y_train)))
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

model = RandomForestClassifier(n_estimators=50, n_jobs=-1, random_state=42)

print("Training started...")
model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Model training completed!")
print("Accuracy:", accuracy * 100, "%")

joblib.dump(model, "models/handwriting_model.pkl")
print("Model saved successfully!")
sample = X_test[0].reshape(1, -1)
prediction = model.predict(sample)

print("Predicted Letter:", chr(prediction[0] + 65))
print("Actual Letter:", chr(y_test[0] + 65))
for i in np.random.choice(len(X_test), 5, replace=False):
    prediction = model.predict(X_test[i].reshape(1, -1))
    print("Predicted:", chr(prediction[0] + 65),
          "| Actual:", chr(y_test[i] + 65))