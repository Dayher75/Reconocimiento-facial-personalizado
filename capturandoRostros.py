#Elaboro: Daisy Montserrat Sanchez Hernandez
import cv2
import os
import numpy as np

# Ruta al directorio de datos
dataPath = 'C:/Users/dayhe/Desktop/py/6 RECONOCIMIENTO FACIAL/Data'  
peopleList = os.listdir(dataPath)
print('Lista de personas:', peopleList)

labels = []
facesData = []
label = 0

# Leer las imágenes y etiquetarlas
for nameDir in peopleList:
    personPath = os.path.join(dataPath, nameDir)
    print('Leyendo las imágenes de:', personPath)

    for fileName in os.listdir(personPath):
        if fileName.endswith('.jpg') or fileName.endswith('.png'):
            print('Rostros:', nameDir + '/' + fileName)
            imagePath = os.path.join(personPath, fileName)
            image = cv2.imread(imagePath, 0)  # Leer en modo gris
            if image is None:
                print(f"Error al leer la imagen {imagePath}")
                continue
            labels.append(label)
            facesData.append(image)
    label += 1

# Comprobar que las imágenes y etiquetas se han leído correctamente
print('labels =', labels)
print('Número de etiquetas 0:', np.count_nonzero(np.array(labels) == 0))
print('Número de etiquetas 1:', np.count_nonzero(np.array(labels) == 1))

if len(labels) > 0 and len(facesData) > 0:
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
else:
    print("No se encontraron datos de entrenamiento suficientes.")
