import os
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib


DATASET_PATH = "libras-ai/dataset/landmarks.csv"
MODEL_PATH = "libras-ai/models/libras_model.pkl"


def main():
    print("================================")
    print("TREINAMENTO - LIBRAS AI")
    print("================================")

    # Carrega o dataset
    df = pd.read_csv(DATASET_PATH)

    print(f"Total de amostras: {len(df)}")

    # Separa características e labels
    X = df.drop("label", axis=1)
    y = df["label"]

    print("\nClasses encontradas:")
    print(y.value_counts())

    # Divide os dados:
    # 80% para treinamento
    # 20% para teste
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print(f"\nAmostras para treinamento: {len(X_train)}")
    print(f"Amostras para teste: {len(X_test)}")

    # Cria o modelo
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    print("\nTreinando modelo...")

    model.fit(X_train, y_train)

    print("Treinamento concluído!")

    # Faz previsões
    predictions = model.predict(X_test)

    # Calcula precisão
    accuracy = accuracy_score(
        y_test,
        predictions
    )

    print(f"\nPrecisão: {accuracy * 100:.2f}%")

    print("\nRelatório de classificação:")
    print(
        classification_report(
            y_test,
            predictions
        )
    )

    # Cria pasta do modelo
    os.makedirs(
        os.path.dirname(MODEL_PATH),
        exist_ok=True
    )

    # Salva o modelo
    joblib.dump(
        model,
        MODEL_PATH
    )

    print(f"\nModelo salvo em:")
    print(MODEL_PATH)


if __name__ == "__main__":
    main()