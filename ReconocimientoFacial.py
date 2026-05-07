#Elaboro: Daisy Montserrat Sanchez Hernandez
import cv2
import os
import numpy as np
import pandas as pd
from datetime import datetime

# Función para cargar el modelo entrenado
def cargar_modelo():
    face_recognizer = cv2.face.LBPHFaceRecognizer_create()
    face_recognizer.read('modeloLBPHFace.xml')
    return face_recognizer

# Inicialización de variables globales
dataPath = 'C:/Users/dayhe/Desktop/py/6 RECONOCIMIENTO FACIAL/Data'  
peopleList = os.listdir(dataPath)
print('Lista de personas:', peopleList)

faceClassif = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
attendance = {name: {"Asistencia": "Ausente", "Fecha": "", "Hora": ""} for name in peopleList}

def reconocimiento_facial(face_recognizer):
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise Exception("No se puede acceder a la cámara")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        auxFrame = gray.copy()

        faces = faceClassif.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            rostro = auxFrame[y:y+h, x:x+w]
            rostro = cv2.resize(rostro, (150, 150), interpolation=cv2.INTER_CUBIC)
            result = face_recognizer.predict(rostro)

            cv2.putText(frame, '{}'.format(result), (x, y-5), 1, 1.3, (255, 255, 0), 1, cv2.LINE_AA)

            if result[1] < 70:
                name = peopleList[result[0]]
                cv2.putText(frame, '{}'.format(name), (x, y-25), 2, 1.1, (0, 255, 0), 1, cv2.LINE_AA)
                now = datetime.now()
                attendance[name] = {"Asistencia": "Presente", "Fecha": now.strftime("%Y-%m-%d"), "Hora": now.strftime("%H:%M:%S")}
            else:
                cv2.putText(frame, 'Desconocido', (x, y-25), 2, 1.1, (0, 0, 255), 1, cv2.LINE_AA)

            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        cv2.imshow('frame', frame)

        k = cv2.waitKey(1)
        if k == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

def guardar_asistencia():
    df = pd.DataFrame(list(attendance.items()), columns=["Estudiante", "Datos"])
    df = df.join(pd.DataFrame(df.pop("Datos").tolist()))
    date_str = datetime.now().strftime("%Y-%m-%d")
    filename = f"asistencia_{date_str}.xlsx"
    df.to_excel(filename, index=False)
    print("Asistencia guardada en:", filename)

if __name__ == "__main__":
    modelo = cargar_modelo()
    reconocimiento_facial(modelo)
    guardar_asistencia()
