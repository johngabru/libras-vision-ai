import cv2
import mediapipe as mp

#Inicializa o Mediapipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False, 
    max_num_hands=2, 
    min_detection_confidence=0.7,
    omin_tracking_confidence=0.7
    )

#Utilitário para desenhar os pontos
mp_draw = mp.solutions.drawing_utils

camera = cv2.VideoCapture(0)

while True:
    sucesso, frame = camera.read()

    if not sucesso:
        break

   #Espelha a imagem
    frame = cv2.flip(frame, 1)

    #BGR -> RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    #Detecta as mãos
    results = hands.process(rgb)

    #Se encontrou alguma mão...
    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            #Desenha os pontos
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

    cv2.imshow("Libras AI - Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()