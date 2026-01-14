import cv2
import time
from TrackingModule import HandDetector, FaceDetector, PoseDetector

# Initialize Detectors
handDetector = HandDetector()
faceDetector = FaceDetector()
poseDetector = PoseDetector()

# Capture webcam
cap = cv2.VideoCapture(0)

pTime = 0
cTime = 0

while True:
    success, img = cap.read()
    if not success:
        print("Failed to read from webcam")
        break
    
    # Process and Draw
    img = handDetector.findHands(img)
    img = faceDetector.findFace(img)
    # img = poseDetector.findPose(img)
    
    # Calculate FPS
    cTime = time.time()
    fps = 1 / (cTime - pTime)
    pTime = cTime
    
    # Display FPS
    cv2.putText(img, str(int(fps)), (10, 70), cv2.FONT_HERSHEY_PLAIN, 3, (255, 0, 255), 3)
    
    # Show the image
    cv2.imshow("Image", img)
    
    # Exit on 'q' key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
