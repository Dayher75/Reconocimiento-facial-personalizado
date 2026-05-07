import cv2
import os
import numpy as np

# Ruta al directorio de datos
dataPath = 'C:/Users/dayhe/Desktop/py/6 RECONOCIMIENTO FACIAL/Data' #Ruta carpeta Data
peopleList = os.listdir(dataPath)
print('Lista de personas: ', peopleList)

labels = []
facesData = []
label = 0

# Leer las imágenes y etiquetarlas
for nameDir in peopleList:
    personPath = os.path.join(dataPath, nameDir)
    print('Leyendo las imágenes de:', personPath)

    for fileName in os.listdir(personPath):
        print('Rostros:', nameDir + '/' + fileName)
        labels.append(label)
        facesData.append(cv2.imread(os.path.join(personPath, fileName), 0))  # Leer en modo gris
    label += 1

# Comprobar que las imágenes y etiquetas se han leído correctamente
print('labels =', labels)
print('Número de etiquetas 0:', np.count_nonzero(np.array(labels) == 0))
print('Número de etiquetas 1:', np.count_nonzero(np.array(labels) == 1))

# Métodos para entrenar el reconocedor
# face_recognizer = cv2.face.EigenFaceRecognizer_create()
# face_recognizer = cv2.face.FisherFaceRecognizer_create()
face_recognizer = cv2.face.LBPHFaceRecognizer_create()

# Entrenar el reconocedor de rostros
print("Entrenando...")
face_recognizer.train(facesData, np.array(labels))

# Almacenar el modelo obtenido
# face_recognizer.write('modeloEigenFace.xml')
# face_recognizer.write('modeloFisherFace.xml')
face_recognizer.write('modeloLBPHFace.xml')
print("Modelo almacenado...")
