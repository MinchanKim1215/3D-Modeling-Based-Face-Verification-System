import cv2

# 1. Cascade Classifier 불러오기
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# 2. 이미지 읽기
img = cv2.imread('carell.jpg')
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # Haar는 회색 이미지 사용

# 3. 얼굴 검출
faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=4,
    minSize=(30, 30),
    maxSize=(300, 300)
)

# 4. 얼굴 주변에 사각형 그리기
for (x, y, w, h) in faces:
    padding = 20  # 여유를 20px 늘리고
    cv2.rectangle(
        img, 
        (x - padding, y - padding), 
        (x + w + padding, y + h + padding), 
        (255, 0, 0), 
        2
    )

# 5. 결과 보여주기
cv2.imshow('Detected Faces', img)
cv2.waitKey(0)
cv2.destroyAllWindows()