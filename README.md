# AIGC 图像检测系统运行与测试交接说明

## 1. 项目简介

本项目是《数字图像处理》课程设计，主题为 **AIGC 图像检测系统**。系统基于传统数字图像处理方法，使用 **FFT 频域特征**、**LBP 纹理特征** 和 **Linear SVM** 实现真实图像 `REAL` 与 AI 生成图像 `FAKE` 的二分类检测。

当前项目已经整理为**最小可运行版本**。前端使用 Streamlit 搭建，运行后可以通过网页上传单张图片，系统会自动提取特征并输出预测结果。

本说明文件用于交接给后续负责测试实验的同学，重点说明：

- 如何安装 Python 环境；
- 如何安装项目依赖；
- 如何在 PowerShell 中运行；
- 如何在 PyCharm 中运行；
- 如何使用网页完成单张图片测试；
- 如何理解 `REAL / FAKE` 和 `score`；
- 测试实验同学需要重点检查哪些内容。

---

## 2. 项目功能

系统运行后，可以完成以下功能：

1. 进入黑底高级首页；
2. 点击“进入智能工作台”进入检测页面；
3. 上传一张 `jpg / jpeg / png` 图片；
4. 系统自动转换为 `32×32` 灰度图；
5. 自动提取 FFT 径向平均对数功率谱特征；
6. 自动提取 LBP 局部纹理特征；
7. 拼接为 `33` 维融合特征；
8. 调用已训练好的 Linear SVM 模型；
9. 输出 `REAL / FAKE` 判断结果；
10. 输出 `decision_function` 判别分数 `score`；
11. 展示上传原图、灰度图、FFT 对数功率谱图、LBP 纹理图；
12. 展示模型整体性能指标和混淆矩阵。

标签约定：

```text
0 = REAL，真实图像
1 = FAKE，AI 生成图像
```

---

## 3. 技术路线

系统处理流程如下：

```text
上传图片
    ↓
转换为 32×32 灰度图
    ↓
提取 FFT 径向平均对数功率谱特征
    ↓
提取 LBP 局部纹理特征
    ↓
拼接为 33 维融合特征
    ↓
输入 Linear SVM 模型
    ↓
输出 REAL / FAKE 与 score
```

其中：

- FFT 特征维度：`23`
- LBP 特征维度：`10`
- 融合特征维度：`33`

---

## 4. 最小项目目录结构

整理后的项目目录建议如下：

```text
DIP_homework-main-main/
│
├── app.py
├── predict_single.py
├── requirements.txt
├── 运行说明.md
│
├── src/
│   ├── fft_features.py
│   └── lbp_features.py
│
├── outputs/
│   ├── models/
│   │   └── svm_fused_linear.joblib
│   │
│   ├── reports/
│   │   └── evaluation_fused_linear.txt
│   │
│   └── figures/
│       └── confusion_matrix_fused_linear.png
│
└── _archive_unused/
```

文件作用说明：

| 文件或文件夹 | 作用 |
|---|---|
| `app.py` | Streamlit 前端入口，负责首页、工作台、图片上传、结果展示 |
| `predict_single.py` | 单张图片预测封装，负责加载模型、提取特征、输出预测结果 |
| `requirements.txt` | 项目依赖文件 |
| `src/fft_features.py` | FFT 频域特征提取代码 |
| `src/lbp_features.py` | LBP 纹理特征提取代码 |
| `outputs/models/svm_fused_linear.joblib` | 已训练好的 FFT + LBP 融合特征 Linear SVM 模型 |
| `outputs/reports/evaluation_fused_linear.txt` | 模型评估文本 |
| `outputs/figures/confusion_matrix_fused_linear.png` | 模型混淆矩阵图片 |
| `_archive_unused/` | 已归档的训练脚本、中间特征和旧文件，不参与前端运行 |

---

## 5. 运行前准备

### 5.1 安装 Python

建议安装 Python 版本：

```text
Python 3.9 ~ Python 3.11
```

建议优先使用 Python 3.10 或 Python 3.11。

检查是否已经安装 Python：

```powershell
python --version
```

如果提示版本号，例如：

```text
Python 3.10.11
```

说明 Python 可用。

如果 `python` 命令不可用，可以试：

```powershell
py --version
```

如果两个命令都不可用，需要先安装 Python。

### 5.2 Python 安装注意事项

安装 Python 时，建议勾选：

```text
Add Python to PATH
```

如果没有勾选，PowerShell 可能会出现：

```text
python 不是内部或外部命令
```

此时可以重新安装 Python，或在 PyCharm 中选择正确的 Python 解释器。

---

## 6. 环境安装方式一：Windows PowerShell

### 6.1 进入项目根目录

请先进入项目文件夹。路径根据你自己的电脑位置调整，例如：

```powershell
cd C:\Users\22462\Desktop\数字图像处理\DIP_homework-main-main
```

注意：必须进入 `DIP_homework-main-main` 这一层，也就是能看到 `app.py`、`predict_single.py`、`requirements.txt` 的目录。

### 6.2 安装依赖

执行：

```powershell
python -m pip install -r requirements.txt
```

如果 `python` 不可用，执行：

```powershell
py -m pip install -r requirements.txt
```

如果下载很慢，可以使用清华源：

```powershell
python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

或：

```powershell
py -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 6.3 启动项目

在项目根目录执行：

```powershell
python -m streamlit run app.py
```

如果 `python` 不可用，执行：

```powershell
py -m streamlit run app.py
```

启动成功后，终端会显示类似：

```text
Local URL: http://localhost:8501
```

浏览器访问：

```text
http://localhost:8501
```

---

## 7. 环境安装方式二：PyCharm 运行，推荐给测试同学

### 7.1 打开项目

1. 打开 PyCharm；
2. 点击 `Open`；
3. 选择并打开：

```text
DIP_homework-main-main
```

注意：不要打开外层杂乱文件夹，应该直接打开能看到 `app.py` 的项目根目录。

打开后，左侧结构应类似：

```text
DIP_homework-main-main
├── app.py
├── predict_single.py
├── requirements.txt
├── src
└── outputs
```

### 7.2 配置 Python 解释器

如果 PyCharm 提示未配置解释器：

1. 点击右下角或顶部提示中的 `Configure Python Interpreter`；
2. 选择本机已安装的 Python；
3. 推荐使用 Python 3.10 或 Python 3.11；
4. 等待 PyCharm 完成环境识别。

也可以手动设置：

```text
File → Settings → Project → Python Interpreter
```

然后选择已有 Python 或新建虚拟环境。

### 7.3 在 PyCharm Terminal 中安装依赖，推荐方式

点击 PyCharm 底部的 `Terminal`，执行：

```powershell
python -m pip install -r requirements.txt
```

如果 `python` 不可用，执行：

```powershell
py -m pip install -r requirements.txt
```

如果安装慢，可以执行：

```powershell
python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 7.4 在 PyCharm Terminal 中启动

继续在 Terminal 中执行：

```powershell
python -m streamlit run app.py
```

如果 `python` 不可用：

```powershell
py -m streamlit run app.py
```

浏览器打开：

```text
http://localhost:8501
```

### 7.5 使用 PyCharm 右上角运行按钮

如果希望点击绿色运行按钮启动，需要这样配置：

1. 点击右上角运行配置下拉框；
2. 点击 `Edit Configurations...`；
3. 点击左上角 `+`；
4. 选择 `Python`；
5. 配置如下：

```text
Name:
Streamlit App

Module name:
streamlit

Parameters:
run app.py

Working directory:
C:\Users\22462\Desktop\数字图像处理\DIP_homework-main-main
```

6. 点击 `Apply`；
7. 点击 `OK`；
8. 点击绿色运行按钮；
9. 浏览器访问终端显示的 `Local URL`。

特别注意：不要直接运行 `app.py`。以下方式通常不适合 Streamlit：

```powershell
python app.py
```

Streamlit 必须使用：

```powershell
python -m streamlit run app.py
```

---

## 8. 网页使用步骤

1. 启动项目后，浏览器进入黑底高级首页；
2. 点击 `进入智能工作台`；
3. 在工作台上传一张 `jpg / jpeg / png` 图片；
4. 查看预测结果：
   - `REAL`：真实图像；
   - `FAKE`：AI 生成图像；
5. 查看 `score` 判别分数；
6. 查看上传原图；
7. 查看 `32×32` 灰度图；
8. 查看 FFT 对数功率谱图；
9. 查看 LBP 纹理图；
10. 展开模型性能区域，查看 Accuracy、Precision、Recall、F1-score、完整评估文本和混淆矩阵。

---

## 9. score 判别分数说明

页面显示的是 Linear SVM 的 `decision_function` 判别分数，不是概率。

```text
score > 0：模型更偏向 FAKE，即 AI 生成图像
score < 0：模型更偏向 REAL，即真实图像
```

说明：

- `score` 绝对值越大，通常表示模型判断越明确；
- `score` 不是概率；
- 页面不显示 `AI 生成概率 xx%`；
- 不要把 `score = 2.1` 理解成 `AI 生成概率 210%` 或 `2.1%`。

---

## 10. 给测试实验同学的任务建议

测试实验同学可以重点完成以下内容：

### 10.1 功能测试

检查以下功能是否正常：

| 测试项 | 预期结果 |
|---|---|
| 页面能否打开 | 能进入首页 |
| 首页按钮是否可用 | 点击后进入智能工作台 |
| 图片上传是否可用 | 可以选择 jpg/jpeg/png |
| 上传真实图片 | 能输出 REAL 或 FAKE |
| 上传 AI 图片 | 能输出 REAL 或 FAKE |
| score 是否显示 | 能显示数值 |
| 原图是否显示 | 能显示上传图片 |
| 灰度图是否显示 | 能显示 32×32 灰度图 |
| FFT 图是否显示 | 能显示对数功率谱 |
| LBP 图是否显示 | 能显示纹理图 |
| 模型性能区是否可展开 | 能查看指标和混淆矩阵 |

### 10.2 输入格式测试

建议测试：

1. `.jpg` 图片；
2. `.jpeg` 图片；
3. `.png` 图片；
4. 较大尺寸图片；
5. 较小尺寸图片；
6. 非图像文件，例如 `.txt` 或 `.pdf`，检查系统是否拒绝上传。

### 10.3 稳定性测试

建议测试：

1. 连续上传多张图片；
2. 上传后返回首页，再重新进入工作台；
3. 刷新网页后再次上传；
4. 关闭 PowerShell 后网页是否停止；
5. 重新启动后是否正常。

### 10.4 结果记录建议

测试实验可以记录成表格：

| 编号 | 图片名称 | 图片类型 | 预测结果 | score | 是否显示四类图像 | 是否报错 | 备注 |
|---|---|---|---|---|---|---|---|
| 1 | example_real.jpg | jpg | REAL/FAKE | 待填 | 是/否 | 是/否 |  |
| 2 | example_fake.png | png | REAL/FAKE | 待填 | 是/否 | 是/否 |  |

注意：单张图片预测结果可能不一定完全符合肉眼判断，测试重点是系统功能是否完整、预测流程是否稳定、可视化是否正常。

---

## 11. 注意事项

1. 不需要 `data/raw` 原始 CIFAKE 数据集；
2. 不需要重新训练模型；
3. 不需要重新提取完整数据集特征；
4. 只需要保留 `outputs/models/svm_fused_linear.joblib`；
5. 如果移动项目文件夹，要保持 `app.py`、`predict_single.py`、`src/`、`outputs/` 的相对路径不变；
6. 请从项目根目录运行命令；
7. PowerShell 或 PyCharm Terminal 窗口不要关闭，关闭后网页服务会停止；
8. `_archive_unused/` 中的内容不参与运行，只是备份归档；
9. 如果要把项目发给队友，建议直接压缩整个 `DIP_homework-main-main` 文件夹；
10. 测试同学收到后先安装依赖，再运行前端，不需要运行训练脚本。

---

## 12. 常见问题

### 问题一：No module named streamlit

原因：当前 Python 环境没有安装 Streamlit。

解决：

```powershell
python -m pip install streamlit
```

或者直接安装全部依赖：

```powershell
python -m pip install -r requirements.txt
```

如果 `python` 不可用：

```powershell
py -m pip install -r requirements.txt
```

### 问题二：No module named sklearn

原因：当前环境没有安装 `scikit-learn`。

解决：

```powershell
python -m pip install scikit-learn
```

或重新安装全部依赖：

```powershell
python -m pip install -r requirements.txt
```

### 问题三：No module named skimage

原因：当前环境没有安装 `scikit-image`。

解决：

```powershell
python -m pip install scikit-image
```

或重新安装全部依赖：

```powershell
python -m pip install -r requirements.txt
```

### 问题四：网页打不开

请检查：

1. 终端中是否出现 `Local URL`；
2. 是否复制 `http://localhost:8501` 到浏览器；
3. PowerShell 或 PyCharm Terminal 是否还在运行；
4. 是否有其他程序占用了 8501 端口；
5. 不要关闭运行 Streamlit 的终端窗口。

如果 8501 端口被占用，可以指定其他端口：

```powershell
python -m streamlit run app.py --server.port 8502
```

然后访问：

```text
http://localhost:8502
```

### 问题五：上传后报错找不到模型

请确认模型文件存在：

```text
outputs/models/svm_fused_linear.joblib
```

并确认你是在项目根目录运行命令：

```powershell
python -m streamlit run app.py
```

不要在 `src/` 或 `outputs/` 目录中运行。

### 问题六：直接运行 app.py 不行

这是正常情况。Streamlit 项目不能直接用：

```powershell
python app.py
```

必须使用：

```powershell
python -m streamlit run app.py
```

### 问题七：PyCharm 运行按钮无效

请检查运行配置：

```text
Module name: streamlit
Parameters: run app.py
Working directory: C:\Users\22462\Desktop\数字图像处理\DIP_homework-main-main
```

如果配置为脚本运行 `app.py`，可能无法正常启动 Streamlit。

### 问题八：pip 安装依赖很慢

可以使用清华源：

```powershell
python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 问题九：上传图片后结果和预期不一致

可能原因：

1. 模型不是 100% 准确；
2. 输入图片和训练数据分布不同；
3. 单张图片的视觉判断不一定等于模型判断。

这不一定是程序错误。测试时应重点检查系统是否完整执行预测流程、是否输出结果、是否展示可视化图像。

---

## 13. 停止运行

在 PowerShell 或 PyCharm Terminal 中按：

```text
Ctrl + C
```

即可停止 Streamlit 服务。

停止后，浏览器页面将无法继续访问。需要重新运行启动命令：

```powershell
python -m streamlit run app.py
```

---

## 14. 交接检查清单

交接给测试同学前，请确认以下文件存在：

```text
app.py
predict_single.py
requirements.txt
运行说明.md
src/fft_features.py
src/lbp_features.py
outputs/models/svm_fused_linear.joblib
outputs/reports/evaluation_fused_linear.txt
outputs/figures/confusion_matrix_fused_linear.png
```

如果以上文件齐全，通常就可以完成前端运行与单张图片检测。

