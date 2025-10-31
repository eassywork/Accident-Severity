# 交通事故数据分析与预测项目环境搭建说明文档

## 1. 项目概述
本项目基于美国交通事故数据，进行多维度分析与预测，包含以下核心功能：
- 地理信息可视化：展示美国各城市交通事故分布、数量及严重程度
- 时间趋势分析：通过动态时间滑块展示交通事故数量随时间的变化趋势
- 识别事故高发时段与区域
- 气象因素分析
- 机器学习预测模型构建与评估
- 交互式仪表盘

## 2. 环境要求

### 2.1 硬件要求
- **内存**：最低8GB，推荐16GB以上（数据集较大）
- **存储**：至少2GB可用空间

### 2.2 软件要求
- **操作系统**：Windows 10/11, macOS 10.14+, 或 Ubuntu 16.04+
- **Python**：3.8 或 3.9
- 网络连接（用于下载依赖包和地理数据）

## 3. 安装步骤

### 3.1 数据准备
1. 在项目根目录下创建 `data` 文件夹
2. 将 `US_Accidents.csv` 数据文件放入 `data` 文件夹中
   - 确保文件路径为：`项目根目录/data/US_Accidents.csv`

### 安装依赖包
1. 方法一：使用 pip 安装
打开终端 / 命令提示符，进入项目根目录，执行以下命令：
bash
pip install pandas>=1.3.0
pip install geopandas>=0.10.0
pip install shapely>=1.7.0
pip install folium>=0.12.0
pip install branca>=0.4.0
pip install requests>=2.26.0
pip install plotly>=5.0.0
pip install numpy>=1.21.0

2. 方法二：使用 requirements.txt 安装
在项目根目录创建 requirements.txt 文件，内容如下：
plaintext
pandas>=1.3.0
geopandas>=0.10.0
shapely>=1.7.0
folium>=0.12.0
branca>=0.4.0
requests>=2.26.0
plotly>=5.0.0
numpy>=1.21.0
执行安装命令：
bash
pip install -r requirements.tx

## 4. 依赖包详细说明

创建 `requirements.txt` 文件，内容如下：

```
# 核心数据处理
pandas>=1.3.0
numpy>=1.21.0

# 地理信息处理与可视化
geopandas>=0.10.0
shapely>=1.7.0
folium>=0.12.0
branca>=0.4.0

# 交互式可视化
plotly>=5.0.0

# 网络请求
requests>=2.26.0

# 机器学习框架
scikit-learn>=1.0.0
xgboost>=1.5.0
tensorflow>=2.8.0

# 统计可视化
matplotlib>=3.4.0
seaborn>=0.11.0

# 不平衡数据处理
imbalanced-learn>=0.8.0

# 交互式计算环境
jupyter>=1.0.0
```

## 5. 环境验证

创建验证脚本 `check_environment.py`：

```python
import importlib
import sys

def check_package(package_name, version_attr='__version__'):
    try:
        module = importlib.import_module(package_name)
        if hasattr(module, version_attr):
            version = getattr(module, version_attr)
            print(f"✓ {package_name}: {version}")
        else:
            print(f"✓ {package_name}: 已安装（版本信息不可用）")
        return True
    except ImportError:
        print(f"✗ {package_name}: 未安装")
        return False

required_packages = [
    # 核心数据处理
    'numpy', 'pandas',
    # 地理信息处理
    'geopandas', 'shapely', 'folium', 'branca',
    # 可视化
    'plotly', 'matplotlib', 'seaborn',
    # 网络请求
    'requests',
    # 机器学习
    'sklearn', 'xgboost', 'tensorflow',
    # 不平衡数据处理
    'imblearn',
    # 交互式环境
    'jupyter'
]

print("检查环境依赖...")
all_installed = all(check_package(pkg) for pkg in required_packages)

if all_installed:
    print("\n✅ 所有依赖包已正确安装！")
else:
    print("\n❌ 部分依赖包缺失，请检查安装。")
    sys.exit(1)
```

运行验证：
```bash
python check_environment.py
```

## 6. 运行项目

### 6.1 运行地理信息仪表盘
```bash
python 地理信息仪表盘.py
```
- 运行成功后，会在当前目录生成 `地理信息仪表盘.html` 文件
- 用浏览器打开该文件即可查看美国交通事故地理分布
- 需要科学上网

### 6.2 运行时间滑块动画
```bash
python 时间滑块动画.py
```
- 运行成功后，会自动弹出浏览器显示时间趋势图
- 同时在当前目录生成 `时间滑块动画.html` 文件
- 终端会输出统计摘要信息

### 6.3 运行预测模型分析
```bash
jupyter notebook
```
- 在浏览器中打开 `预处理+气象因素分析+构建预测模型.ipynb`
- 确保内核选择正确的虚拟环境
- 按顺序运行各个代码单元格

### 6.4 运行事故高发时段与区域识别
```bash
jupyter notebook
```
- 在浏览器中打开 `事故高发时段与区域识别.ipynb`
- 确保内核选择正确的虚拟环境
- 按顺序运行各个代码单元格

### 6.5 运行交互式仪表盘
```bash
python dashboard.py
```
- 在浏览器中打开 `http://127.0.0.1:8050/`
- 选择相应的预测或者筛选功能

## 7. 项目结构说明

```
code/
├── data/
│   └── US_Accidents.csv
│   └── US_Accidents_data.csv
├── 交互式可视化/
│   └── 地理信息仪表盘.py
│   └── 时间滑块动画.py
├── 交互式仪表盘/
├── 预处理+气象因素分析+构建预测模型.ipynb
├── 事故高发时段与区域识别.ipynb
├── requirements.txt
└── README.md
```

## 8. 常见问题解决

### 8.1 数据文件相关
- **错误**：`FileNotFoundError: 请确保'US_Accidents_data.csv'文件在当前运行目录下`
- **解决**：检查 `data` 文件夹中是否存在 `US_Accidents_data.csv` 文件，路径是否正确

### 8.2 地理数据下载失败
- **错误**：`获取城市地理数据失败，将使用原始数据中的坐标`
- **解决**：检查网络连接，该错误不影响程序运行，会自动使用备选方案

### 8.3 依赖包安装问题
- **geopandas安装失败**：
  - Windows用户：先安装 [GDAL](https://gdal.org/download.html) 再安装geopandas
  - macOS用户：`brew install gdal`
  - Linux用户：`sudo apt-get install gdal-bin libgdal-dev`

- **TensorFlow安装失败**：
  - 出现AVX指令集错误时：`pip install tensorflow-cpu==2.8.0`

### 8.4 内存问题
- **问题**：处理大数据集时内存溢出
- **解决**：
  ```python
  # 在代码开头添加内存优化配置
  import pandas as pd
  pd.set_option('mode.chained_assignment', None)
  ```

### 8.5 版本冲突
- **问题**：包版本不兼容
- **解决**：
  ```bash
  # 创建新的干净环境重新安装
  conda create -n accident-analysis-clean python=3.8
  conda activate accident-analysis-clean
  pip install -r requirements.txt
  ```

### 8.6 图表显示问题
- 确保plotly版本正确，可尝试更新：`pip install --upgrade plotly`
- 生成的HTML文件可直接用浏览器打开查看

## 9. 技术支持

如遇问题，请检查：
- Python版本是否为3.8或3.9
- 所有依赖包是否成功安装
- 数据文件路径是否正确
- 系统内存是否充足