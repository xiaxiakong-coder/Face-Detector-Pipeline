# Face Detector — HOG + LinearSVC

一个基于传统计算机视觉方法的人脸检测器：**HOG 特征 + 线性 SVM + 滑动窗口 + 非极大值抑制（NMS）**。

不使用深度学习，代码量小、流程清晰，适合作为目标检测入门示例。

## 效果展示

![检测结果](assets/result.png)

> 在 `skimage.data.astronaut()` 上的检测结果，红框为检测到的人脸区域（经 NMS 去重）。

## 算法流程

1. **特征提取**：对每个图像 patch 计算 HOG（方向梯度直方图）特征
2. **二分类训练**：用 LinearSVC 区分「人脸 / 非人脸」，通过 `GridSearchCV` 在 `C ∈ {1, 2, 4, 8}` 中搜索最佳参数
3. **滑动窗口检测**：在测试图上以固定步长滑动窗口，逐窗口预测
4. **非极大值抑制（NMS）**：按得分排序，剔除与高分框 IoU > 0.4 的重复框

## 项目结构
face-detector/
├── README.md
├── requirements.txt
├── .gitignore
├── face_detector.py # FaceDetector 类（核心实现）
├── train.py # 训练脚本，保存模型到 model.pkl
├── detect.py # 推理脚本，加载模型并检测
├── notebooks/
│ └── demo.ipynb # 交互式演示（可选）
└── assets/
└── result.png # 检测结果截图


## 环境

- Python 3.8+
- numpy
- scikit-learn
- scikit-image
- matplotlib

安装依赖：

```bash
pip install -r requirements.txt
