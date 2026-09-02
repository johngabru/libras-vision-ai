import cv2
import mediapipe as mp
import joblib

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


MODEL_PATH = "libras-ai/models/hand_landmarker.task"
CLASSIFIER_PATH = "libras-ai/models/libras_model.pkl"


def main():
    # Carrega o modelo treinado
    model = joblib.load(CLASSIFIER_PATH)

    print("Modelo carregado.")

    base_options = python.BaseOptions(
        model_asset_path=MODEL_PATH
    )

    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1
    )

    detector = vision.HandLandmarker.create_from_options(options)

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Erro ao acessar a webcam.")
        return

    print("================================")
    print("LIBRAS AI - RECONHECIMENTO")
    print("================================")
    print("Pressione Q para sair.")

    timestamp = 0

    while True:
        sucesso, frame = camera.read()

        if not sucesso:
            print("Erro ao capturar imagem.")
            break

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp += 1

        result = detector.detect_for_video(
            mp_image,
            timestamp
        )

        height, width, _ = frame.shape

        if result.hand_landmarks:

            hand = result.hand_landmarks[0]

            # Desenha os pontos
            for landmark in hand:
                x = int(landmark.x * width)
                y = int(landmark.y * height)

                cv2.circle(
                    frame,
                    (x, y),
                    5,
                    (0, 255, 0),
                    -1
                )

            # Desenha as conexões
            connections = (
                mp.tasks.vision
                .HandLandmarksConnections
                .HAND_CONNECTIONS
            )

            for connection in connections:
                start = hand[connection.start]
                end = hand[connection.end]

                start_point = (
                    int(start.x * width),
                    int(start.y * height)
                )

                end_point = (
                    int(end.x * width),
                    int(end.y * height)
                )

                cv2.line(
                    frame,
                    start_point,
                    end_point,
                    (0, 255, 0),
                    2
                )

            # Converte os landmarks para o formato do modelo
            features = []

            for landmark in hand:
                features.append(landmark.x)
                features.append(landmark.y)
                features.append(landmark.z)

            # Faz a previsão
            prediction = model.predict([features])[0]

            # Probabilidades
            probabilities = model.predict_proba([features])[0]

            confidence = max(probabilities) * 100

            # Mostra o resultado
            cv2.putText(
                frame,
                f"SINAL: {prediction.upper()}",
                (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 255, 255),
                3
            )

            cv2.putText(
                frame,
                f"CONFIANCA: {confidence:.1f}%",
                (20, 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

        else:

            cv2.putText(
                frame,
                "NENHUMA MAO DETECTADA",
                (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

        cv2.imshow(
            "Libras AI - Reconhecimento",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    detector.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()