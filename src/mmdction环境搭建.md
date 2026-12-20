# mmdction环境搭建
https://mmdetection.readthedocs.io/zh-cn/latest/get_started.html

## 安装环境
- conda env
```
conda create --name openmmlab38 python=3.8 -y
conda activate openmmlab38
```
- torch
```
pip3 install torch==1.13 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```
- 步骤 0. 使用 MIM 安装 MMEngine 和 MMCV
```
pip install pyproject

pip install -U openmim
mim install mmengine
mim install "mmcv>=2.0.0"
```
- 步骤 1. 安装 MMDetection。
方案 b：如果你将 mmdet 作为依赖或第三方 Python 包，使用 MIM 安装：
```
mim install mmdet
```

## 验证安装
为了验证 MMDetection 是否安装正确，我们提供了一些示例代码来执行模型推理。

### 步骤 1. 我们需要下载配置文件和模型权重文件。
```
mim download mmdet --config rtmdet_tiny_8xb32-300e_coco --dest .
```
下载将需要几秒钟或更长时间，这取决于你的网络环境。完成后，你会在当前文件夹中发现两个文件```rtmdet_tiny_8xb32-300e_coco.py```和```rtmdet_tiny_8xb32-300e_coco_20220902_112414-78e30dcc.pth```。

### 步骤 2. 推理验证。
- 方案 a：如果你通过源码安装的 MMDetection，那么直接运行以下命令进行验证：
```
python demo/image_demo.py demo/demo.jpg rtmdet_tiny_8xb32-300e_coco.py --weights rtmdet_tiny_8xb32-300e_coco_20220902_112414-78e30dcc.pth --device cpu
```
你会在当前文件夹中的```outputs/vis```文件夹中看到一个新的图像```demo.jpg```，图像中包含有网络预测的检测框。

- 方案 b：如果你通过```MIM```安装的```MMDetection```，那么可以打开你的```Python```解析器，复制并粘贴以下代码：
```
from mmdet.apis import init_detector, inference_detector

config_file = 'rtmdet_tiny_8xb32-300e_coco.py'
checkpoint_file = 'rtmdet_tiny_8xb32-300e_coco_20220902_112414-78e30dcc.pth'
model = init_detector(config_file, checkpoint_file, device='cpu')  # or device='cuda:0'
inference_detector(model, 'demo/demo.jpg')
```
