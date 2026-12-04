import cv2

img = cv2.imread("bus.jpg")

if img is None:
    print("Image not found")
else:
    print("Image loaded successfully")
    print("Width :", img.shape[1])
    print("Height:", img.shape[0])

    cv2.imshow("Image", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
