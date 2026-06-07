import os
import pandas as pd
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib
import kagglehub

path = kagglehub.competition_download('digit-recognizer')
print("Arquivo importado com sucesso:", path)

df = pd.read_csv(os.path.join(path, 'train.csv'))
x = df.drop('label', axis=1).values / 255.0
y = df['label'].values

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

mlp = MLPClassifier(
    hidden_layer_sizes=(512, 256, 128),
    activation='relu',
    solver='adam',
    max_iter=50,
    learning_rate_init=0.001,
    early_stopping=True,
    validation_fraction=0.1,
    verbose=True
)
mlp.fit(x_train, y_train)
print("Acurácia no conjunto de teste:", mlp.score(x_test, y_test))

y_pred = mlp.predict(x_test)
print(classification_report(y_test, y_pred))

joblib.dump(mlp, 'modelo_mlp.pkl')
print("Modelo salvo como 'modelo_mlp.pkl'")