import cv2
import os

def capture_face(name):
    #capture a face photo and save it to known faces
    os.makedirs("known_faces", exist_ok = True)
    cap = cv2.VideoCapture(0)

    print(f"Press SPACE to capture photo for '{name}', or 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        cv2.imshow("Capturing Photo", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord(' '):
            filepath = f"known_faces/{name}.jpg"
            cv2.imwrite(filepath, frame)
            print(f"Saved '{filepath}'")
            break

        elif key == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    person_name = input("Enter person name: ")
    capture_face(person_name)