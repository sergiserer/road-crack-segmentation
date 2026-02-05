import os
import cv2
import matplotlib.pyplot as plt

IMG_DIR = './data/image'
MASK_DIR = './data/seg'

nombres = os.listdir(IMG_DIR)
if not nombres:
    print(" No encuentro imágenes en", IMG_DIR)
    exit()

archivo_img = nombres[0]
nombre_base = archivo_img.split('.')[0] # '001'

archivo_mask = None
for ext in ['.png', '.jpg', '.jpeg']:
    if os.path.exists(os.path.join(MASK_DIR, nombre_base + ext)):
        archivo_mask = nombre_base + ext
        break

if not archivo_mask:
    print(f" Tengo la imagen {archivo_img} pero NO encuentro su máscara en {MASK_DIR}")
    exit()

img = cv2.imread(os.path.join(IMG_DIR, archivo_img))
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # OpenCV usa BGR, pasamos a RGB
mask = cv2.imread(os.path.join(MASK_DIR, archivo_mask), cv2.IMREAD_GRAYSCALE)

print(f" Mostrando: {archivo_img} y {archivo_mask}")
fig, ax = plt.subplots(1, 2, figsize=(10, 5))
ax[0].imshow(img)
ax[0].set_title("Imagen Original")
ax[1].imshow(mask, cmap='gray')
ax[1].set_title("Máscara (Lo que la IA debe aprender)")
plt.show()