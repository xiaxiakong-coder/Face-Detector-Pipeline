from face_detector import FaceDetector
import skimage

det = FaceDetector()
det.load("model.pkl")

test_image = skimage.data.astronaut()
test_image = skimage.color.rgb2gray(test_image)
test_image = skimage.transform.rescale(test_image, 0.5)
test_image = test_image[:160, 40:180]

det.test(test_image, visualize=True)

