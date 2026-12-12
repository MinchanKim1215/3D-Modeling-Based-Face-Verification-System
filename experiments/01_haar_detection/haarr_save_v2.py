import cv2
import time

# 1. 얼굴 인식 모델 불러오기
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# 2. 카메라 열기
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ 카메라 열기 실패")
    exit()

# 3. 자동 저장 관련 변수
last_saved = 0
interval = 1  # 초 단위 (얼굴 감지 간격)

# 4. 실시간 처리 루프
while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ 프레임 읽기 실패")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 5. 얼굴 검출
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(80, 80)
    )

    current_time = time.time()

    if len(faces) > 0 and current_time - last_saved > interval:
        filename = f"face_{int(current_time)}.jpg"
        cv2.imwrite(filename, frame)
        print(f"📸 얼굴 자동 저장: {filename}")
        last_saved = current_time

    # 6. 얼굴 박스 그리기
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    # 7. 화면 표시
    cv2.imshow("Live", frame)

    # 8. 종료 키: q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 9. 정리
cap.release()
cv2.destroyAllWindows()