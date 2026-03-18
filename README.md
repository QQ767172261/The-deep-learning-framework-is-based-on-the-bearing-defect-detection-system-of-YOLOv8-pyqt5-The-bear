基于YOLOv8➕pyqt5的轴承缺陷检测系统，
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/2f09ec8871d84966be8637268a0922db.png)

内含1085张轴承缺陷数据集
包括['凹槽','凹陷','擦伤','划痕']，4类

也可自行替换模型，使用该界面做其他检测

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e91d6bf0239946e988bb60c3299467cf.png)
# ⚙️ 基于 YOLOv8 + PyQt5 的轴承缺陷检测系统 —— 
---

## 一、项目核心信息总览表

| **项目维度** | **详细描述** |
| :--- | :--- |
| **项目名称** | 轴承缺陷智能检测系统（YOLOv8 + PyQt5） |
| **核心算法** | YOLOv8 (Ultralytics) |
| **应用场景** | 工业质检、智能制造、设备维护、产线自动化监控 |
| **数据集规模** | **1085** 张高质量标注图像 |
| **检测类别** | **4类**: `凹槽`, `凹陷`, `擦伤`, `划痕` |
| **开发环境** | PyCharm/VSCode + Anaconda (Python 3.9) |
| **核心依赖** | `opencv-python`, `PyQt5`, `ultralytics`, `torch==1.9` |
| **模型性能** | 支持自定义置信度阈值、IOU阈值，实时显示目标位置、数量、置信度等 |
| **界面功能** | 图片/视频/摄像头输入、批量检测、结果表格化、模型切换、参数调节、结果保存 |

---

## 二、4类轴承缺陷定义与说明表

| **类别ID** | **英文名称** | **中文名称** | **典型特征描述** |
| :---: | :--- | :--- | :--- |
| 0 | groove | 凹槽 | 轴承表面因磨损或加工不良形成的线性或弧形凹坑，深度较明显 |
| 1 | dent | 凹陷 | 局部压痕或撞击导致的平面下陷，边缘圆润或不规则 |
| 2 | scratch | 擦伤 | 表面轻微刮蹭痕迹，通常呈细长条状，颜色略深于背景 |
| 3 | crack | 划痕 | 更严重的线性损伤，可能伴随材料撕裂或断裂风险 |

> 💡 **训练建议**：  
> - 四类缺陷形态差异大，建议使用数据增强（旋转、亮度变化、模糊）提升泛化能力。  
> - 可针对“划痕”和“擦伤”增加样本量，因其易混淆且对安全影响更大。

---

## 三、系统功能矩阵表

| **功能模块** | **子功能** | **详细描述** |
| :--- | :--- | :--- |
| **输入源支持** | 单图检测 | 选择单张图片进行缺陷识别与标注。 |
| | 批量检测 | 选择包含多张图片的文件夹，自动遍历并处理所有图片。 |
| | 视频检测 | 加载 `.mp4`, `.avi` 等格式视频，逐帧实时分析缺陷。 |
| | 摄像头检测 | 调用本地摄像头（如 webcam），进行实时流检测。 |
| **模型与参数** | 模型切换 | 通过下拉菜单选择不同的预训练模型（如 `best.pt`, `yolov8s.pt`）。 |
| | 置信度调节 | 滑动条自定义目标置信度阈值（`conf`），过滤低质量预测。 |
| | IOU阈值调节 | 滑动条自定义非极大值抑制（NMS）的IOU阈值，控制重叠框合并。 |
| **结果展示** | 实时标注 | 在原图上绘制彩色边界框和类别标签（含置信度）。 |
| | 统计面板 | 实时显示检测到的各类缺陷总数及总计数量。 |
| | 批量结果浏览 | 在表格中查看批量检测的每一张图片及其检测摘要（序号、路径、类别、置信度、坐标）。 |
| **输出与保存** | 结果保存 | 支持将标注后的图片、视频帧或整个视频保存至本地。 |
| | 数据导出 | 可选导出检测结果为文本（坐标、类别、置信度）或JSON格式。 |

---

## 四、项目交付清单表

| **文件类型** | **内容说明** |
| :--- | :--- |
| **源码文件** | `MainProgram.py` (主程序入口), `CameraTest.py`, `VideoTest.py`, `imgTest.py`, `train.py` |
| **UI资源** | `UIProgram/` 文件夹 (含 `.ui` 设计文件, `.qrc` 资源文件, 编译后的 `.py` UI文件) |
| **模型文件** | `models/best.pt` (在1085张数据集上训练好的YOLOv8模型) |
| **数据集** | `datasets/` (含1085张图片及对应的YOLO格式标注文件 `.txt`) |
| **文档** | `README.md`, `requirements.txt`, `程序运行说明文档.pdf` |
| **示例素材** | `TestFiles/` (含测试图片、视频，用于快速验证效果) |
| **训练结果** | `runs/detect/train/` (含 Precision-Recall Curve, confusion matrix, loss curves, 可视化预测图等) |
| **配置文件** | `app_settings.json` (保存用户界面配置), `Config.py` (类别名称配置) |
| **安装脚本** | `installPackages.bat` (一键安装依赖), `setup.py` (环境初始化) |

---

## 五、简易核心代码 (`MainProgram.py` 片段)

以下是一个精简但功能完整的代码框架，展示了如何集成YOLOv8模型与PyQt5界面。

```python
# MainProgram.py (简化版)
import sys
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QPushButton, QVBoxLayout, QWidget, QFileDialog, QTableWidget, QTableWidgetItem, QCheckBox, QComboBox, QDoubleSpinBox
from PyQt5.QtGui import QImage, QPixmap
from ultralytics import YOLO
import cv2

class BearingDefectApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("⚙️ 轴承缺陷检测系统")
        self.setGeometry(100, 100, 1200, 800)
        
        # 初始化UI
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.layout = QVBoxLayout(self.central_widget)
        
        self.image_label = QLabel()
        self.image_label.setFixedSize(800, 600)
        self.layout.addWidget(self.image_label)
        
        # 控制按钮
        btn_frame = QWidget()
        btn_layout = QVBoxLayout(btn_frame)
        self.btn_load = QPushButton("📂 选择图片")
        self.btn_load.clicked.connect(self.load_image)
        btn_layout.addWidget(self.btn_load)
        
        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.01, 1.0)
        self.conf_spin.setValue(0.25)
        self.conf_spin.setPrefix("置信度阈值: ")
        btn_layout.addWidget(self.conf_spin)
        
        self.iou_spin = QDoubleSpinBox()
        self.iou_spin.setRange(0.01, 1.0)
        self.iou_spin.setValue(0.45)
        self.iou_spin.setPrefix("IOU阈值: ")
        btn_layout.addWidget(self.iou_spin)
        
        self.model_combo = QComboBox()
        self.model_combo.addItems(["best.pt", "yolov8s.pt", "yolov8m.pt"])
        self.model_combo.currentTextChanged.connect(self.change_model)
        btn_layout.addWidget(self.model_combo)
        
        self.layout.addWidget(btn_frame)
        
        # 结果表格
        self.result_table = QTableWidget()
        self.result_table.setColumnCount(5)
        self.result_table.setHorizontalHeaderLabels(["序号", "文件路径", "类别", "置信度", "坐标位置"])
        self.layout.addWidget(self.result_table)
        
        # 加载预训练模型
        self.model = YOLO('models/best.pt')  # 替换为你的模型路径
        self.class_names = ['凹槽', '凹陷', '擦伤', '划痕']

    def load_image(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Open Image", "", "Images (*.png *.jpg *.bmp)")
        if file_path:
            # 读取并检测
            img = cv2.imread(file_path)
            results = self.model(img, conf=self.conf_spin.value(), iou=self.iou_spin.value())
            
            # 绘制结果
            annotated_img = results[0].plot()
            
            # 转换为QImage并显示
            h, w, ch = annotated_img.shape
            bytes_per_line = ch * w
            qt_img = QImage(annotated_img.data, w, h, bytes_per_line, QImage.Format_BGR888)
            self.image_label.setPixmap(QPixmap.fromImage(qt_img).scaled(800, 600))
            
            # 填充表格
            self.result_table.setRowCount(len(results[0].boxes))
            for i, box in enumerate(results[0].boxes):
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                xyxy = box.xyxy[0].tolist()
                
                self.result_table.setItem(i, 0, QTableWidgetItem(str(i+1)))
                self.result_table.setItem(i, 1, QTableWidgetItem(file_path))
                self.result_table.setItem(i, 2, QTableWidgetItem(self.class_names[cls_id]))
                self.result_table.setItem(i, 3, QTableWidgetItem(f"{conf:.3f}"))
                self.result_table.setItem(i, 4, QTableWidgetItem(f"xmin:{xyxy[0]:.1f}, ymin:{xyxy[1]:.1f}, xmax:{xyxy[2]:.1f}, ymax:{xyxy[3]:.1f}"))

    def change_model(self, model_name):
        self.model = YOLO(f'models/{model_name}')

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = BearingDefectApp()
    window.show()
    sys.exit(app.exec_())
```

---

## 六、快速运行指南

1.  **克隆/解压项目**到本地。
2.  **创建虚拟环境**：
    ```bash
    conda create -n bearing_detect python=3.9
    conda activate bearing_detect
    ```
3.  **安装依赖**：
    ```bash
    pip install -r requirements.txt
    ```
    或运行一键安装脚本：
    ```bash
    installPackages.bat
    ```
4.  **运行程序**：
    ```bash
    python MainProgram.py
    ```
5.  **使用**：点击界面上的按钮，选择图片、视频或开启摄像头，即可看到实时检测效果。可调整置信度、IOU阈值和模型。

---

## 七、训练结果可视化说明（示例图解读）

根据提供的截图：

- **左侧图像区**：原始轴承图像 + 绿色边界框 + “划痕 0.68” 标签 → 表示检测到一处划痕缺陷，置信度68%。
- **右侧参数面板**：
  - “用时: 0.068” → 单次检测耗时约68毫秒，满足实时性要求。
  - “目标数目: 1” → 当前图像检测到1个缺陷。
  - “类型: 划痕” → 缺陷类别。
  - “置信度: 68.50” → 最高置信度目标的值。
  - “目标位置: xmin:1164, ymin:1122, xmax:1624, ymax:1587” → 缺陷边界框坐标。
- **底部表格**：列出每张图的详细检测结果，支持排序和导出。

> ✅ **实际应用价值**：  
> - 自动统计缺陷数量、类型分布，生成结构化报告。  
> - 结合时间序列数据，追踪缺陷发展趋势。  
> - 与MES系统联动，实现质量追溯与工艺优化。

---


