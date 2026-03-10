import cv2
import numpy as np
import assimp_py
import time

# --- Paramètres de calibration par défaut ---
frame_width = 640
frame_height = 480
focal_length = frame_width
center = (frame_width / 2, frame_height / 2)
camera_matrix = np.array([
    [focal_length, 0, center[0]],
    [0, focal_length, center[1]],
    [0, 0, 1]
], dtype="double")
dist_coeffs = np.zeros((4, 1))
marker_length = 0.05  # 5 cm
obj_points = np.array([
    [-marker_length / 2, marker_length / 2, 0],
    [marker_length / 2, marker_length / 2, 0],
    [marker_length / 2, -marker_length / 2, 0],
    [-marker_length / 2, -marker_length / 2, 0]
], dtype=np.float32)

# --- Charger le modèle 3D Dragon (.fbx) avec texture ---
print("Chargement du modèle 3D Dragon...")
fbx_path = "source/dinosorAnimation.fbx"
texture_path = "textures/Dragon_Bump_Col2.jpg"

# Charger la texture
texture_img = cv2.imread(texture_path)
if texture_img is None:
    print(f"ERREUR: Impossible de charger la texture: {texture_path}")
    exit()
tex_h, tex_w = texture_img.shape[:2]
print(f"Texture chargée: {tex_w}x{tex_h}")

# Charger le FBX avec assimp_py
scene = assimp_py.import_file(
    fbx_path,
    assimp_py.Process_Triangulate | assimp_py.Process_GenNormals
)

# Combiner les meshes du dragon (ignorer mesh 0 = sol/Plane)
all_verts = []
all_normals = []
all_uvs = []
all_indices = []
vertex_offset = 0

for mesh_idx in range(scene.num_meshes):
    m = scene.meshes[mesh_idx]
    if m.name == "Plane":
        continue

    v = np.array(m.vertices, dtype=np.float32).reshape(-1, 3)
    n = np.array(m.normals, dtype=np.float32).reshape(-1, 3)
    idx = np.array(m.indices, dtype=np.int32).reshape(-1, 3)

    if m.texcoords:
        uv = np.array(m.texcoords[0], dtype=np.float32).reshape(-1, 2)
    else:
        uv = np.zeros((len(v), 2), dtype=np.float32)

    all_verts.append(v)
    all_normals.append(n)
    all_uvs.append(uv)
    all_indices.append(idx + vertex_offset)
    vertex_offset += len(v)

all_verts = np.vstack(all_verts)
all_normals = np.vstack(all_normals)
all_uvs = np.vstack(all_uvs)
all_indices = np.vstack(all_indices)

print(f"Dragon chargé: {len(all_verts)} sommets, {len(all_indices)} faces")

# Simplifier le mesh pour garder de bonnes performances
MAX_TRIANGLES = 2000
if len(all_indices) > MAX_TRIANGLES:
    print(f"Simplification: {len(all_indices)} -> {MAX_TRIANGLES} faces...")
    step = len(all_indices) // MAX_TRIANGLES
    keep = np.arange(0, len(all_indices), step)[:MAX_TRIANGLES]
    all_indices = all_indices[keep]

    used_verts = np.unique(all_indices.ravel())
    vert_map = np.full(len(all_verts), -1, dtype=np.int32)
    vert_map[used_verts] = np.arange(len(used_verts), dtype=np.int32)
    all_verts = all_verts[used_verts]
    all_normals = all_normals[used_verts]
    all_uvs = all_uvs[used_verts]
    all_indices = vert_map[all_indices]

# Échantillonner la texture pour obtenir la couleur par sommet (BGR)
uv_x = np.clip((all_uvs[:, 0] * (tex_w - 1)).astype(int), 0, tex_w - 1)
uv_y = np.clip(((1.0 - all_uvs[:, 1]) * (tex_h - 1)).astype(int), 0, tex_h - 1)
vertex_colors = texture_img[uv_y, uv_x].astype(np.uint8)

vertices = all_verts
triangles = all_indices

# Calculer les normales par face
v0 = vertices[triangles[:, 0]]
v1 = vertices[triangles[:, 1]]
v2 = vertices[triangles[:, 2]]
face_normals = np.cross(v1 - v0, v2 - v0).astype(np.float32)
norms = np.linalg.norm(face_normals, axis=1, keepdims=True)
norms[norms == 0] = 1.0
face_normals /= norms

# Pré-calculer la couleur moyenne BGR par face
face_colors = np.zeros((len(triangles), 3), dtype=np.float32)
for fi in range(len(triangles)):
    face_colors[fi] = vertex_colors[triangles[fi]].mean(axis=0)

# Centrer le modèle à l'origine
centroid = vertices.mean(axis=0)
vertices -= centroid

# Mettre à l'échelle pour que le modèle tienne sur le marqueur
max_extent = np.max(np.abs(vertices))
scale = marker_length / max_extent * 0.5
vertices *= scale

# Rotation Y-up -> Z-up pour que l'objet soit debout sur le marqueur
# Ce modèle Blender est déjà Z-up, pas besoin de conversion Y->Z
# On fait juste une rotation de 180° autour de Z pour que la face regarde vers l'avant
rot_fix = np.array([
    [-1, 0, 0],
    [0, -1, 0],
    [0,  0, 1]
], dtype=np.float32)
vertices = (rot_fix @ vertices.T).T
face_normals = (rot_fix @ face_normals.T).T

print(f"Modèle prêt: {len(vertices)} sommets, {len(triangles)} faces")

# --- Initialisation ArUco ---
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
parameters = cv2.aruco.DetectorParameters()
detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Erreur: Impossible d'ouvrir la webcam.")
    exit()
print("Webcam ouverte. Appuyez sur 'q' pour quitter.")

# Direction de la lumière (en espace caméra)
light_dir = np.array([0, -0.5, -1], dtype=np.float32)
light_dir /= np.linalg.norm(light_dir)

# --- Paramètres d'animation procédurale ---
anim_start = time.time()
ROTATION_SPEED = 0.8    # rad/s - rotation sur l'axe vertical
BOB_SPEED = 2.0         # fréquence du mouvement haut/bas
BOB_AMPLITUDE = 0.003   # amplitude haut/bas (mètres)
TILT_SPEED = 1.5        # fréquence du balancement
TILT_AMPLITUDE = 0.15   # amplitude du balancement (radians)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    corners, ids, rejected = detector.detectMarkers(frame)
    detected = False
    t = time.time() - anim_start

    if ids is not None:
        for i in range(len(ids)):
            detected = True
            success, rvec, tvec = cv2.solvePnP(
                obj_points, corners[i][0], camera_matrix, dist_coeffs
            )
            if success:
                # --- Animation procédurale ---
                # Rotation autour de l'axe Z (vertical)
                angle_z = t * ROTATION_SPEED
                cz, sz = np.cos(angle_z), np.sin(angle_z)
                rot_z = np.array([
                    [cz, -sz, 0],
                    [sz,  cz, 0],
                    [0,   0,  1]
                ], dtype=np.float32)

                # Balancement latéral
                tilt = np.sin(t * TILT_SPEED) * TILT_AMPLITUDE
                ct, st = np.cos(tilt), np.sin(tilt)
                rot_tilt = np.array([
                    [1,  0,   0],
                    [0, ct, -st],
                    [0, st,  ct]
                ], dtype=np.float32)

                anim_rot = rot_z @ rot_tilt

                # Appliquer l'animation
                anim_verts = (anim_rot @ vertices.T).T
                anim_normals = (anim_rot @ face_normals.T).T

                # Mouvement haut/bas
                anim_verts[:, 2] += np.sin(t * BOB_SPEED) * BOB_AMPLITUDE

                R, _ = cv2.Rodrigues(rvec)

                # Espace caméra
                verts_cam = (R @ anim_verts.T).T + tvec.T

                # Projection
                imgpts, _ = cv2.projectPoints(
                    anim_verts, rvec, tvec, camera_matrix, dist_coeffs
                )
                imgpts = imgpts.reshape(-1, 2)

                # Tri par profondeur (painter's algorithm)
                tri_z = verts_cam[triangles, 2].mean(axis=1)
                order = np.argsort(-tri_z)

                # Éclairage
                normals_cam = (R @ anim_normals.T).T
                intensities = np.clip(np.dot(normals_cam, light_dir), 0.15, 1.0)

                # Couleurs éclairées pré-calculées
                lit_colors = (face_colors * intensities[:, np.newaxis]).astype(np.int32)
                all_pts = imgpts[triangles].astype(np.int32)

                # Dessiner les faces triées
                overlay = frame.copy()
                for idx in order:
                    color = (int(lit_colors[idx, 0]), int(lit_colors[idx, 1]), int(lit_colors[idx, 2]))
                    cv2.fillConvexPoly(overlay, all_pts[idx], color)

                cv2.addWeighted(overlay, 0.9, frame, 0.1, 0, frame)

    if not detected:
        cv2.putText(
            frame, "Marqueur non detecte", (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2
        )

    frame = cv2.flip(frame, 1)
    cv2.imshow("AR Dragon 3D Anime", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
print("Webcam arrêtée.")
