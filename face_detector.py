import matplotlib.pyplot as plt
plt.style.use('seaborn-v0_8-whitegrid')

import joblib

import numpy as np
from itertools import chain

import skimage
from skimage import data, color, feature, transform

from sklearn.datasets import fetch_lfw_people

from sklearn.feature_extraction.image import PatchExtractor

from sklearn.svm import LinearSVC

from sklearn.model_selection import GridSearchCV

class FaceDetector:
    def __init__(self, positive_patches=None):
        # 正样本为三维数组
        
        self.positive_patches = positive_patches
        if positive_patches is not None:
            self.patch_size = self.positive_patches[0].shape
        
                                 
    def train(self, negative_img):
        images = [color.rgb2gray(image) if image.ndim == 3 else image
          for image in negative_img]
        negative_patches = np.vstack([self._extract_patches(im, 1000, scale)
                             for im in images for scale in [0.5, 1.0, 2.0]])
        X_train = np.array([feature.hog(im)
                    for im in chain(self.positive_patches,
                                    negative_patches)])
        y_train = np.zeros(X_train.shape[0])
        y_train[:self.positive_patches.shape[0]] = 1
        
        # 选择支持向量机做二分类模型，用网格搜索找出LinearSVC最佳参数，并获得准确率得分

        grid = GridSearchCV(LinearSVC(), {'C': [1.0, 2.0, 4.0, 8.0]})
        grid.fit(X_train, y_train)
        
        # 用已知样本训练最佳参数模型

        self.model = grid.best_estimator_
                                 
        
    def _extract_patches(self, img, N, scale=1.0):
        extracted_patch_size = tuple((scale * np.array(self.patch_size)).astype(int))
        extractor = PatchExtractor(patch_size=extracted_patch_size,
                               max_patches=N, random_state=0)
        patches = extractor.transform(img[np.newaxis])
        if scale != 1:
            patches = np.array([transform.resize(patch, self.patch_size)
                            for patch in patches])
        return patches
    
    def test(self, img, scale=1.0, visualize=True):
        img = color.rgb2gray(img) if img.ndim == 3 else img
        indices, patches = zip(*self._sliding_window(img))
        patches_hog = np.array([feature.hog(patch) for patch in patches])
        scores = self.model.decision_function(patches_hog)
        
        mask = scores > 0
        
        h, w = self.patch_size
        boxes = np.array([[j, i, j + w, i + h] for (i, j) in indices])[mask]
        
        score_list = scores[mask]
        
        keep_idx = self._nms(boxes, score_list)
        final_boxes = boxes[keep_idx]
        
        def visualize_test():
            fig, ax = plt.subplots()
            ax.imshow(img, cmap='gray')
            ax.axis('off')

            for box in final_boxes:
                ax.add_patch(plt.Rectangle((box[0], box[1]), w, h, edgecolor='red',
                             alpha=0.3, lw=2, facecolor='none'))
            plt.show()
            
        if visualize:
            visualize_test()
        
        if final_boxes.size > 0:
            print('检测到人脸') 
            
        else:
            print('未检测到人脸')
    

    def _iou(self, boxA, boxB):
        x1 = max(boxA[0], boxB[0])
        y1 = max(boxA[1], boxB[1])
        x2 = min(boxA[2], boxB[2])
        y2 = min(boxA[3], boxB[3])
        
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
        union = areaA + areaB - inter
        return inter / union

    def _nms(self, boxes, scores, iou_thresh=0.4):
        if len(boxes) == 0:
            return []
        # 按得分降序
        order = np.argsort(scores)[::-1]
        keep = []
        while order.size > 0:
            idx = order[0]
            keep.append(idx)
            rest = order[1:]
            ious = np.array([self._iou(boxes[idx], boxes[i]) for i in rest])
            order = rest[ious <= iou_thresh]
        return keep

    def _sliding_window(self, img, istep=2, jstep=2, scale=1.0):
        Ni, Nj = (int(scale * s) for s in self.patch_size)
        for i in range(0, img.shape[0] - Ni, istep):
            for j in range(0, img.shape[1] - Nj, jstep):
                patch = img[i:i + Ni, j:j + Nj]
                if scale != 1:
                    patch = transform.resize(patch, self.patch_size)
                yield(i, j), patch  
                
    def save(self, path="model.pkl"):
        joblib.dump({"model": self.model, "patch_size": self.patch_size}, path)

    def load(self, path="model.pkl"):
        data = joblib.load(path)
        self.model = data["model"]
        self.patch_size = data["patch_size"]     