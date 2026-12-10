from face_detector import FaceDetector
from sklearn.datasets import fetch_lfw_people
from skimage import data, color


faces = fetch_lfw_people(download_if_missing=False)
positive_patches = faces.images

imgs_to_use = ['camera', 'text', 'coins', 'moon',
               'page', 'clock', 'immunohistochemistry',
               'chelsea', 'coffee', 'hubble_deep_field']
raw_images = (getattr(data, name)() for name in imgs_to_use)
images = [color.rgb2gray(image) if image.ndim == 3 else image
          for image in raw_images]

det = FaceDetector(positive_patches)

det.train(images)
det.save("model.pkl")
print("模型已保存")