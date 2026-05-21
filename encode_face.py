import face_recognition
import numpy as np

# Lists to store encodings and names
known_encodings = []
known_names = []

# Images and corresponding names
image_files = [
    ("yash.jpg", "Yash"),
    # ("friend1.jpg", "Friend1"),
    
]

for file, name in image_files:
    image = face_recognition.load_image_file(file)
    encodings = face_recognition.face_encodings(image)

    if len(encodings) > 0:
        known_encodings.append(encodings[0])
        known_names.append(name)

# Save database
np.savez("faces_db.npz", encodings=known_encodings, names=known_names)

print("Face database saved as faces_db.npz")