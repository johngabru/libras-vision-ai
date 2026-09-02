import csv
import os
import cv2
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


MODEL_PATH = "libras-ai/models/hand_landmarker.task"
DATASET_PATH = "libras-ai/dataset/landmarks.csv"


def main():
    sinal = input("Digite o sinal que você vai coletar: ").strip().lower()

    os.makedirs(
        os.path.dirname(DATASET_PATH),
        exist_ok=True
    )

    base_options = python.BaseOptions(
        model_asset_path=MODEL_PATH
    )

    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2
    )

    detector = vision.HandLandmarker.create_from_options(options)

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Erro ao acessar a webcam.")
        return

    arquivo_novo = not os.path.exists(DATASET_PATH)

    with open(
        DATASET_PATH,
        "a",
        newline="",
        encoding="utf-8"
    ) as arquivo:

        writer = csv.writer(arquivo)

        if arquivo_novo:
            cabecalho = ["label"]

            for i in range(21):
                cabecalho.append(f"x{i}")
                cabecalho.append(f"y{i}")
                cabecalho.append(f"z{i}")

            writer.writerow(cabecalho)

        timestamp = 0

        print("================================")
        print("COLETA DE DATASET - LIBRAS AI")
        print("================================")
        print(f"Sinal atual: {sinal}")
        print("Pressione ESPACO para salvar")
        print("Pressione Q para sair")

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

            for hand_landmarks in result.hand_landmarks:

                for landmark in hand_landmarks:
                    x = int(landmark.x * width)
                    y = int(landmark.y * height)

                    cv2.circle(
                        frame,
                        (x, y),
                        5,
                        (0, 255, 0),
                        -1
                    )

                connections = (
                    mp.tasks.vision
                    .HandLandmarksConnections
                    .HAND_CONNECTIONS
                )

                for connection in connections:
                    start = hand_landmarks[connection.start]
                    end = hand_landmarks[connection.end]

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

            cv2.putText(
                frame,
                f"Sinal: {sinal.upper()} | ESPACO = salvar | Q = sair",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.imshow(
                "Libras AI - Dataset",
                frame
            )

            tecla = cv2.waitKey(1) & 0xFF

            if tecla == ord("q"):
                break

            if tecla == 32:

                if result.hand_landmarks:
                    hand = result.hand_landmarks[0]

                    linha = [sinal]

                    for landmark in hand:
                        linha.append(landmark.x)
                        linha.append(landmark.y)
                        linha.append(landmark.z)

                    writer.writerow(linha)
                    arquivo.flush()
            
                    print(f"Amostra salva: {sinal}")

                else:
                    print("Nenhuma mão detectada.")

    camera.release()
    detector.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()