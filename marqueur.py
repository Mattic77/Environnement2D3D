import cv2
import numpy as np

# Paramètres du marqueur
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
marker_id = 0  # Choisir l'ID du marqueur
marker_size = 200  # Taille du marqueur en pixels (zone noire/blanche)
border_size = 40   # Taille de la bordure blanche autour du marqueur

# Générer le marqueur
marker_img = cv2.aruco.drawMarker(aruco_dict, marker_id, marker_size)

# Ajouter une bordure blanche
final_size = marker_size + 2 * border_size
img_with_border = 255 * np.ones((final_size, final_size), dtype=np.uint8)
img_with_border[border_size:border_size+marker_size, border_size:border_size+marker_size] = marker_img

# Sauvegarder l'image
cv2.imwrite("marqueur_aruco_bord_blanc.png", img_with_border)
print("Marqueur généré et sauvegardé sous 'marqueur_aruco_bord_blanc.png'.")

# Afficher l'image (optionnel)
cv2.imshow("Marqueur avec bord blanc", img_with_border)
cv2.waitKey(0)
cv2.destroyAllWindows()
