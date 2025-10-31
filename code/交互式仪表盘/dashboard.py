import dash
from dash import dcc, html, Input, Output, callback, dash_table, State, ctx
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import joblib
import pickle
import os
import sys
import base64
from datetime import datetime, timedelta
from io import StringIO

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 尝试导入自定义模块
try:
    from utils.feature_encoder import FeatureEncoder, wind_mapping, binary_features, onehot_features, target_feature
    from utils.preprocessing import preprocess_new_data
    print("✅ 成功导入自定义模块")
except ImportError as e:
    print(f"⚠️ 导入自定义模块失败: {e}")
    # 定义备用函数和类
    wind_mapping = {
        'SW': 'Southwest', 'N': 'North', 'SE': 'Southeast', 'CALM': 'CALM',
        'ESE': 'East', 'E': 'East', 'NNE': 'North', 'SSE': 'South', 
        'S': 'South', 'WSW': 'West', 'NNW': 'North', 'NW': 'Northwest',
        'ENE': 'East', 'SSW': 'South', 'VAR': 'VAR', 'W': 'West',
        'NE': 'Northeast', 'WNW': 'West', 'CLAM': 'CLAM', 'VAR': 'VAR'
    }
    
    binary_features = ['Amenity', 'Bump', 'Crossing', 'Give_Way', 
                      'Junction', 'No_Exit', 'Railway', 'Roundabout', 
                      'Station', 'Stop', 'Traffic_Calming', 'Traffic_Signal', 'Sunrise_Sunset']
    
    onehot_features = ['Weather_Category', 'Wind_Direction']
    target_feature = 'City_State'
    
    def preprocess_new_data(df, encoder, scaler):
        """改进版预处理函数 - 处理Weekday_Number缺失问题"""
        df_copy = df.copy()
        
        # 基本特征工程 - 处理Weekday_Number
        if 'Weekday_Number' not in df_copy.columns and 'Weekday_Name' in df_copy.columns:
            # 从Weekday_Name创建Weekday_Number
            weekday_mapping = {
                'Monday': 0, 'Tuesday': 1, 'Wednesday': 2, 'Thursday': 3,
                'Friday': 4, 'Saturday': 5, 'Sunday': 6
            }
            df_copy['Weekday_Number'] = df_copy['Weekday_Name'].map(weekday_mapping)
        
        if 'Weekday_Number' in df_copy.columns:
            df_copy['Is_Weekend'] = df_copy['Weekday_Number'].apply(lambda x: 1 if x in [5, 6] else 0)
        
        if 'Hour' in df_copy.columns:
            df_copy['Is_Rush_Hour'] = df_copy['Hour'].apply(lambda x: 1 if (7 <= x <= 9) or (16 <= x <= 19) else 0)
        
        # 处理时间列
        time_cols = ['Start_Time', 'End_Time']
        for col in time_cols:
            if col in df_copy.columns:
                df_copy[col] = pd.to_datetime(df_copy[col])
        
        if all(col in df_copy.columns for col in ['Start_Time', 'End_Time']):
            df_copy['Duration_Minutes'] = (df_copy['End_Time'] - df_copy['Start_Time']).dt.total_seconds() / 60
        
        # 创建城市州组合
        if all(col in df_copy.columns for col in ['City', 'State']):
            df_copy['City_State'] = df_copy['City'] + ', ' + df_copy['State']
        
        # 删除不需要的列
        deletecol = ['Start_Time', 'End_Time', 'Turning_Loop', 'Street', 'County', 
                    'Timezone', 'City', 'State', 'Weekday_Name', 'Wind_Chill(F)', 'Year']
        df_copy = df_copy.drop([col for col in deletecol if col in df_copy.columns], axis=1)
        
        # 风方向映射
        if 'Wind_Direction' in df_copy.columns:
            df_copy['Wind_Direction'] = df_copy['Wind_Direction'].map(wind_mapping)
        
        # 简化天气分类
        if 'Weather_Condition' in df_copy.columns:
            conditions = [
                ('Rain', df_copy['Weather_Condition'].str.contains('Rain|Shower|Drizzle', case=False, na=False)),
                ('Snow', df_copy['Weather_Condition'].str.contains('Snow|Sleet', case=False, na=False)),
                ('Fog', df_copy['Weather_Condition'].str.contains('Fog|Haze|Smoke|Mist', case=False, na=False)),
                ('Cloudy', df_copy['Weather_Condition'].str.contains('Cloudy', case=False, na=False)),
                ('Fair', df_copy['Weather_Condition'].str.contains('Fair|Clear', case=False, na=False)),
                ('Thunder', df_copy['Weather_Condition'].str.contains('T-Storm|Thunder', case=False, na=False))
            ]
            
            df_copy['Weather_Category'] = 'Others'
            for category, condition in conditions:
                df_copy.loc[condition, 'Weather_Category'] = category
            
            df_copy = df_copy.drop('Weather_Condition', axis=1)
        
        # 二元特征编码
        for col in binary_features:
            if col in df_copy.columns:
                if col == 'Sunrise_Sunset':
                    df_copy[col] = df_copy[col].map({'Day': 1, 'Night': 0})
                    df_copy[col] = df_copy[col].fillna(0)
                else:
                    df_copy[col] = df_copy[col].astype(int)
        
        return df_copy

# 诊断函数
def check_feature_consistency(processed_data, feature_columns):
    """检查特征一致性"""
    missing_cols = set(feature_columns) - set(processed_data.columns)
    extra_cols = set(processed_data.columns) - set(feature_columns)
    
    print(f"🔍 特征一致性检查:")
    print(f"   缺失的特征列 ({len(missing_cols)}): {missing_cols}")
    print(f"   多余的特征列 ({len(extra_cols)}): {extra_cols}")
    
    # 确保特征顺序一致
    if feature_columns is not None:
        for col in missing_cols:
            processed_data[col] = 0
            print(f"   添加缺失列: {col}")
        processed_data = processed_data[feature_columns]
    
    return processed_data

def debug_preprocess_new_data(df, encoder, scaler):
    """带调试信息的预处理函数"""
    print("=== 预处理调试信息 ===")
    print(f"📊 输入数据形状: {df.shape}")
    print(f"📊 输入数据列: {df.columns.tolist()}")
    
    df_copy = df.copy()
    
    # 检查关键特征
    key_features = ['Temperature(F)', 'Humidity(%)', 'Pressure(in)', 'Visibility(mi)', 
                   'Wind_Speed(mph)', 'Precipitation(in)', 'Start_Lat', 'Start_Lng']
    for feature in key_features:
        if feature in df_copy.columns:
            print(f"   {feature}: 范围 [{df_copy[feature].min():.2f}, {df_copy[feature].max():.2f}]")
    
    # 执行原有的预处理逻辑
    processed_data = preprocess_new_data(df_copy, encoder, scaler)
    
    print(f"📊 预处理后形状: {processed_data.shape}")
    print(f"📊 预处理后列: {processed_data.columns.tolist()}")
    
    # 检查数值特征
    numeric_features = processed_data.select_dtypes(include=[np.number]).columns
    print(f"📊 数值特征 ({len(numeric_features)}): {numeric_features.tolist()}")
    
    # 检查分类特征
    categorical_features = processed_data.select_dtypes(include=['object']).columns
    print(f"📊 分类特征 ({len(categorical_features)}): {categorical_features.tolist()}")
    
    return processed_data

def check_model_status(model, feature_columns):
    """检查模型状态"""
    print("=== 模型诊断信息 ===")
    print(f"✅ 模型已加载: {model is not None}")
    if model is not None:
        print(f"📊 模型类型: {type(model)}")
        
        # 如果是分类器，检查类别
        if hasattr(model, 'classes_'):
            print(f"📊 模型类别: {model.classes_}")
            print(f"📊 类别数量: {len(model.classes_)}")
        
        if hasattr(model, 'feature_importances_'):
            print(f"📊 特征重要性: 已计算")
    
    print(f"✅ 特征列已加载: {feature_columns is not None}")
    if feature_columns is not None:
        print(f"📊 特征列数量: {len(feature_columns)}")
        print(f"📊 前10个特征: {feature_columns[:10]}")

# 加载模型和预处理工具
model = None
encoder = None
scaler = None
feature_columns = None

try:
    # 1. 获取当前仪表盘脚本（dashboard.py）所在的目录
    current_script_path = os.path.abspath(__file__)  # dashboard.py 的绝对路径
    current_dir = os.path.dirname(current_script_path)  # 脚本所在目录（即 "交互式仪表盘/"）
    
    # 2. 拼接 models 文件夹及模型文件的路径（models 与 dashboard.py 同级）
    model_path = os.path.join(current_dir, 'models', 'accident_severity_model.pkl')
    encoder_path = os.path.join(current_dir, 'models', 'feature_encoder.pkl')
    scaler_path = os.path.join(current_dir, 'models', 'feature_scaler.pkl')
    features_path = os.path.join(current_dir, 'models', 'feature_columns.pkl')
    
    # 3. 检查文件是否存在
    if all(os.path.exists(path) for path in [model_path, encoder_path, scaler_path, features_path]):
        # 加载特征列
        with open(features_path, 'rb') as f:
            feature_columns = pickle.load(f)
        print("✅ 特征列加载成功")
        
        # 加载模型和标量器
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        
        # 加载编码器
        try:
            encoder = joblib.load(encoder_path)
            print("✅ 所有模型文件加载成功")
        except Exception as e:
            print(f"⚠️ 编码器加载失败: {e}，将使用简化预处理")
            encoder = None
        
        check_model_status(model, feature_columns)
            
    else:
        missing_files = [path for path in [model_path, encoder_path, scaler_path, features_path] if not os.path.exists(path)]
        print(f"❌ 模型文件缺失: {missing_files}")
        print("请先运行 model.py 训练模型")
        
except Exception as e:
    print(f"❌ 模型加载失败: {e}")

# 加载数据
try:
    possible_paths = ['../data/US_Accidents.csv']
    
    data_loaded = False
    for data_path in possible_paths:
        if os.path.exists(data_path):
            df = pd.read_csv(data_path)
            print(f"✅ 数据加载成功: {data_path}")
            data_loaded = True
            break
    
    if not data_loaded:
        print("❌ 未找到数据文件")
        df = pd.DataFrame()

except Exception as e:
    print(f"❌ 数据加载失败: {e}")
    df = pd.DataFrame()

# 检查原始数据分布
if len(df) > 0 and 'Severity' in df.columns:
    print("=== 原始数据分布 ===")
    severity_dist = df['Severity'].value_counts().sort_index()
    for severity, count in severity_dist.items():
        percentage = (count / len(df)) * 100
        print(f"   严重程度 {severity}: {count} 条 ({percentage:.1f}%)")

# 为了演示性能，使用数据子集
if len(df) > 10000:
    df = df.sample(10000, random_state=42)
    print("使用 10,000 条数据样本进行演示")

# 创建Dash应用
app = dash.Dash(__name__)

# 存储查询结果和预测结果的全局变量
query_results = None
prediction_results = None
current_prediction_method = None

# 存储单条记录输入值的全局变量
single_input_values = {
    'city': 'Los Angeles',
    'state': 'CA',
    'temperature': 75.0,
    'humidity': 60.0,
    'weather': 'Clear',
    'weekday': 'Monday',
    'pressure': 29.92,
    'visibility': 10.0,
    'wind_speed': 5.0,
    'precipitation': 0.0,
    'lat': 34.0522,
    'lng': -118.2437,
    'distance': 0.1,
    'wind_direction': 'N',
    'year': 2023,
    'month': 12,
    'hour': 12,
    'sunrise_sunset': 'Day',
    'amenity': False,
    'bump': False,
    'crossing': False,
    'give_way': False,
    'junction': True,
    'no_exit': False,
    'railway': False,
    'roundabout': False,
    'station': False,
    'stop': False,
    'traffic_calming': False,
    'traffic_signal': True,
    'turning_loop': False
}

# 自定义CSS样式
app.layout = html.Div([
    html.Div([
        html.H1("美国交通事故交互式分析仪表盘", 
                style={'textAlign': 'center', 'color': '#2c3e50', 'marginBottom': 30}),
        
        # 数据查询区域
        html.Div([
            html.H3("数据查询条件", style={'color': '#2c3e50', 'marginBottom': 20}),
            
            # 第一行筛选条件
            html.Div([
                html.Div([
                    html.Label("时间范围", style={'fontWeight': 'bold'}),
                    dcc.DatePickerRange(
                        id='date-picker',
                        start_date=df['Start_Time'].min() if 'Start_Time' in df.columns else '2020-01-01',
                        end_date=df['Start_Time'].max() if 'Start_Time' in df.columns else '2023-12-31',
                        display_format='YYYY-MM-DD'
                    )
                ], style={'width': '48%', 'display': 'inline-block', 'verticalAlign': 'top'}),
                
                html.Div([
                    html.Label("事故严重程度", style={'fontWeight': 'bold'}),
                    dcc.Dropdown(
                        id='severity-filter',
                        options=[{'label': f'严重程度 {i}', 'value': i} for i in sorted(df['Severity'].unique())] if 'Severity' in df.columns else [],
                        multi=True,
                        placeholder="选择严重程度"
                    )
                ], style={'width': '48%', 'display': 'inline-block', 'verticalAlign': 'top', 'marginLeft': '4%'}),
            ], style={'marginBottom': 20}),
            
            # 第二行筛选条件 - 修改城市为输入框
            html.Div([
                html.Div([
                    html.Label("州", style={'fontWeight': 'bold'}),
                    dcc.Dropdown(
                        id='state-filter',
                        options=[{'label': state, 'value': state} for state in sorted(df['State'].unique())] if 'State' in df.columns else [],
                        multi=True,
                        placeholder="选择州"
                    )
                ], style={'width': '48%', 'display': 'inline-block', 'verticalAlign': 'top'}),
                
                html.Div([
                    html.Label("城市", style={'fontWeight': 'bold'}),
                    dcc.Input(
                        id='city-filter',
                        type='text',
                        placeholder='输入城市名称，多个城市用逗号分隔',
                        style={'width': '100%', 'padding': '8px', 'border': '1px solid #ddd', 'borderRadius': '4px'}
                    )
                ], style={'width': '48%', 'display': 'inline-block', 'verticalAlign': 'top', 'marginLeft': '4%'}),
            ], style={'marginBottom': 20}),
            
            # 第三行筛选条件
            html.Div([
                html.Div([
                    html.Label("天气条件", style={'fontWeight': 'bold'}),
                    dcc.Dropdown(
                        id='weather-filter',
                        options=[{'label': weather, 'value': weather} for weather in sorted(df['Weather_Condition'].unique()[:20])] if 'Weather_Condition' in df.columns else [],
                        multi=True,
                        placeholder="选择天气条件"
                    )
                ], style={'width': '48%', 'display': 'inline-block', 'verticalAlign': 'top'}),
                
                html.Div([
                    html.Label("星期", style={'fontWeight': 'bold'}),
                    dcc.Dropdown(
                        id='weekday-filter',
                        options=[{'label': day, 'value': day} for day in sorted(df['Weekday_Name'].unique())] if 'Weekday_Name' in df.columns else [],
                        multi=True,
                        placeholder="选择星期"
                    )
                ], style={'width': '48%', 'display': 'inline-block', 'verticalAlign': 'top', 'marginLeft': '4%'}),
            ], style={'marginBottom': 20}),
            
            # 第四行筛选条件 - 数值范围
            html.Div([
                html.Div([
                    html.Label("温度范围 (°F)", style={'fontWeight': 'bold'}),
                    dcc.RangeSlider(
                        id='temperature-slider',
                        min=df['Temperature(F)'].min() if 'Temperature(F)' in df.columns else -20,
                        max=df['Temperature(F)'].max() if 'Temperature(F)' in df.columns else 120,
                        value=[df['Temperature(F)'].min() if 'Temperature(F)' in df.columns else -20, 
                              df['Temperature(F)'].max() if 'Temperature(F)' in df.columns else 120],
                        marks={i: f'{i}°F' for i in range(-20, 121, 20)},
                        tooltip={"placement": "bottom", "always_visible": True}
                    )
                ], style={'width': '48%', 'display': 'inline-block', 'verticalAlign': 'top'}),
                
                html.Div([
                    html.Label("湿度范围 (%)", style={'fontWeight': 'bold'}),
                    dcc.RangeSlider(
                        id='humidity-slider',
                        min=df['Humidity(%)'].min() if 'Humidity(%)' in df.columns else 0,
                        max=df['Humidity(%)'].max() if 'Humidity(%)' in df.columns else 100,
                        value=[df['Humidity(%)'].min() if 'Humidity(%)' in df.columns else 0, 
                              df['Humidity(%)'].max() if 'Humidity(%)' in df.columns else 100],
                        marks={i: f'{i}%' for i in range(0, 101, 20)},
                        tooltip={"placement": "bottom", "always_visible": True}
                    )
                ], style={'width': '48%', 'display': 'inline-block', 'verticalAlign': 'top', 'marginLeft': '4%'}),
            ], style={'marginBottom': 20}),
            
            # 第五行筛选条件 - 数值范围
            html.Div([
                html.Div([
                    html.Label("气压范围 (in)", style={'fontWeight': 'bold'}),
                    dcc.RangeSlider(
                        id='pressure-slider',
                        min=df['Pressure(in)'].min() if 'Pressure(in)' in df.columns else 25,
                        max=df['Pressure(in)'].max() if 'Pressure(in)' in df.columns else 35,
                        value=[df['Pressure(in)'].min() if 'Pressure(in)' in df.columns else 25, 
                              df['Pressure(in)'].max() if 'Pressure(in)' in df.columns else 35],
                        marks={i: f'{i}in' for i in range(25, 36, 2)},
                        tooltip={"placement": 'bottom', "always_visible": True}
                    )
                ], style={'width': '48%', 'display': 'inline-block', 'verticalAlign': 'top'}),
                
                html.Div([
                    html.Label("能见度范围 (mi)", style={'fontWeight': 'bold'}),
                    dcc.RangeSlider(
                        id='visibility-slider',
                        min=df['Visibility(mi)'].min() if 'Visibility(mi)' in df.columns else 0,
                        max=df['Visibility(mi)'].max() if 'Visibility(mi)' in df.columns else 15,
                        value=[df['Visibility(mi)'].min() if 'Visibility(mi)' in df.columns else 0, 
                              df['Visibility(mi)'].max() if 'Visibility(mi)' in df.columns else 15],
                        marks={i: f'{i}mi' for i in range(0, 16, 3)},
                        tooltip={"placement": "bottom", "always_visible": True}
                    )
                ], style={'width': '48%', 'display': 'inline-block', 'verticalAlign': 'top', 'marginLeft': '4%'}),
            ], style={'marginBottom': 20}),
            
            # 第六行筛选条件
            html.Div([
                html.Div([
                    html.Label("风向", style={'fontWeight': 'bold'}),
                    dcc.Dropdown(
                        id='wind-direction-filter',
                        options=[{'label': direction, 'value': direction} for direction in sorted(df['Wind_Direction'].unique())] if 'Wind_Direction' in df.columns else [],
                        multi=True,
                        placeholder="选择风向"
                    )
                ], style={'width': '48%', 'display': 'inline-block', 'verticalAlign': 'top'}),
                
                html.Div([
                    html.Label("风冷温度范围 (°F)", style={'fontWeight': 'bold'}),
                    dcc.RangeSlider(
                        id='wind-chill-slider',
                        min=df['Wind_Chill(F)'].min() if 'Wind_Chill(F)' in df.columns else -20,
                        max=df['Wind_Chill(F)'].max() if 'Wind_Chill(F)' in df.columns else 120,
                        value=[df['Wind_Chill(F)'].min() if 'Wind_Chill(F)' in df.columns else -20, 
                              df['Wind_Chill(F)'].max() if 'Wind_Chill(F)' in df.columns else 120],
                        marks={i: f'{i}°F' for i in range(-20, 121, 20)},
                        tooltip={"placement": "bottom", "always_visible": True}
                    )
                ], style={'width': '48%', 'display': 'inline-block', 'verticalAlign': 'top', 'marginLeft': '4%'}),
            ], style={'marginBottom': 20}),
            
            # 查询按钮
            html.Div([
                html.Button('查询数据', id='query-button', n_clicks=0,
                           style={'backgroundColor': '#3498db', 'color': 'white', 'padding': '10px 20px', 
                                  'border': 'none', 'borderRadius': '5px', 'cursor': 'pointer', 'marginRight': '10px'}),
                html.Button('导出查询结果', id='export-query-button', n_clicks=0,
                           style={'backgroundColor': '#27ae60', 'color': 'white', 'padding': '10px 20px', 
                                  'border': 'none', 'borderRadius': '5px', 'cursor': 'pointer'}),
                dcc.Download(id="download-query")
            ], style={'marginTop': 20, 'textAlign': 'center'}),
        ], style={'border': '1px solid #bdc3c7', 'padding': 20, 'borderRadius': 10, 'marginBottom': 30}),
        
        # 查询结果显示区域
        html.Div([
            html.H3("查询结果", style={'color': '#2c3e50', 'marginBottom': 20}),
            html.Div(id='query-status-info', style={'marginBottom': 20, 'padding': 15, 
                                                   'backgroundColor': '#e8f4fd', 'borderRadius': 5}),
            
            # 图表展示区
            html.Div([
                html.Div([
                    dcc.Graph(id='time-trend-chart')
                ], style={'width': '48%', 'display': 'inline-block'}),
                
                html.Div([
                    dcc.Graph(id='severity-pie-chart')
                ], style={'width': '48%', 'display': 'inline-block', 'marginLeft': '4%'}),
            ]),
            
            # 地理分布数据统计
            html.Div([
                html.H4("事故地理分布统计", style={'textAlign': 'center', 'marginBottom': 20, 'color': '#2c3e50'}),
                html.Div(id='geo-stats-content')
            ], style={'marginTop': 30}),
            
            html.Div([
                dcc.Graph(id='weather-impact-chart')
            ], style={'marginTop': 30}),
            
            # 数据表格
            html.Div([
                html.H3("查询数据预览", style={'color': '#2c3e50'}),
                dash_table.DataTable(
                    id='data-table',
                    columns=[{"name": i, "id": i} for i in ['Start_Time', 'City', 'State', 'Severity', 'Weather_Condition', 'Temperature(F)']],
                    page_size=10,
                    style_cell={'textAlign': 'left', 'padding': '10px'},
                    style_header={'backgroundColor': '#3498db', 'color': 'white', 'fontWeight': 'bold'},
                    style_data={'border': '1px solid #f0f0f0'},
                    style_cell_conditional=[
                        {'if': {'column_id': 'Start_Time'}, 'width': '150px'},
                        {'if': {'column_id': 'City'}, 'width': '120px'},
                        {'if': {'column_id': 'State'}, 'width': '80px'},
                        {'if': {'column_id': 'Severity'}, 'width': '80px'},
                        {'if': {'column_id': 'Temperature(F)'}, 'width': '100px'},
                    ]
                )
            ], style={'marginTop': 30, 'padding': 20, 'backgroundColor': '#f8f9fa', 'borderRadius': 10}),
        ], style={'border': '1px solid #bdc3c7', 'padding': 20, 'borderRadius': 10, 'marginBottom': 30}),
        
        # 预测功能区 - 完全独立于查询
        html.Div([
            html.H3("事故严重程度预测", style={'color': '#2c3e50', 'marginBottom': 20}),
            
            # 模型状态显示
            html.Div([
                html.H4("模型状态", style={'color': '#2c3e50', 'marginBottom': 10}),
                html.Div(id='model-status-display', style={
                    'padding': '10px', 
                    'borderRadius': '5px', 
                    'marginBottom': '20px',
                    'backgroundColor': '#e8f4fd'
                })
            ]),
            
            # 预测方式选择
            html.Div([
                html.Label("选择预测方式", style={'fontWeight': 'bold', 'marginBottom': '10px'}),
                dcc.RadioItems(
                    id='prediction-method',
                    options=[
                        {'label': '📊 批量预测 - 使用完整数据集', 'value': 'batch_full'},
                        {'label': '📁 批量预测 - 上传CSV文件', 'value': 'batch_upload'},
                        {'label': '🎯 单条记录预测 - 手动输入', 'value': 'single_input'}
                    ],
                    value='batch_full',
                    labelStyle={'display': 'block', 'marginBottom': '8px', 'padding': '5px'}
                )
            ], style={'marginBottom': 20}),
            
            # 批量预测 - 完整数据集
            html.Div(id='batch-full-section', style={'marginBottom': 20}),
            
            # 批量预测 - 上传文件
            html.Div(id='batch-upload-section', style={'marginBottom': 20}),
            
            # 单条记录预测 - 手动输入
            html.Div(id='single-input-section', style={'marginBottom': 20}),
            
            # 上传文件组件
            dcc.Upload(
                id='upload-data',
                children=html.Div([
                    '📁 拖放或点击选择CSV文件',
                    html.Br(),
                    html.Span('文件应包含必要的特征列', style={'fontSize': '12px', 'color': '#666'})
                ]),
                style={
                    'width': '100%', 'height': '80px', 'lineHeight': '25px',
                    'borderWidth': '2px', 'borderStyle': 'dashed', 'borderColor': '#3498db',
                    'borderRadius': '5px', 'textAlign': 'center', 'padding': '10px',
                    'margin': '10px 0', 'backgroundColor': '#f8f9fa'
                },
                multiple=False
            ),
            html.Div(id='upload-filename', style={'marginTop': 10}),
            
            # 预测按钮
            html.Div([
                html.Button('运行预测', id='predict-button', n_clicks=0,
                           style={'backgroundColor': '#3498db', 'color': 'white', 'padding': '10px 20px', 
                                  'border': 'none', 'borderRadius': '5px', 'cursor': 'pointer', 'marginRight': '10px'}),
                html.Button('导出预测结果', id='export-prediction-button', n_clicks=0,
                           style={'backgroundColor': '#27ae60', 'color': 'white', 'padding': '10px 20px', 
                                  'border': 'none', 'borderRadius': '5px', 'cursor': 'pointer'}),
                dcc.Download(id="download-prediction")
            ], style={'marginBottom': 20}),
            
            html.Div(id='prediction-results', style={'marginTop': 20})
        ], style={'border': '1px solid #bdc3c7', 'padding': 20, 'borderRadius': 10, 'marginBottom': 30}),
    ], style={'maxWidth': '1200px', 'margin': '0 auto', 'padding': 20})
])

# 模型状态显示回调
@app.callback(
    Output('model-status-display', 'children'),
    [Input('prediction-method', 'value')]
)
def update_model_status(prediction_method):
    status_elements = []
    
    if model is None:
        status_elements.append(html.Span("❌ 模型未加载", style={'color': 'red', 'fontWeight': 'bold'}))
        status_elements.append(html.Br())
        status_elements.append(html.Span("请先运行 model.py 训练模型", style={'color': '#666'}))
    else:
        status_elements.append(html.Span("✅ 模型已加载", style={'color': 'green', 'fontWeight': 'bold'}))
        status_elements.append(html.Br())
        
        if hasattr(model, 'classes_'):
            status_elements.append(html.Span(f"支持预测的严重程度: {list(model.classes_)}", style={'color': '#666'}))
            status_elements.append(html.Br())
        
        if feature_columns is not None:
            status_elements.append(html.Span(f"特征数量: {len(feature_columns)}", style={'color': '#666'}))
    
    return status_elements

# 动态显示预测方式对应的输入界面
@app.callback(
    [Output('batch-full-section', 'children'),
     Output('batch-upload-section', 'children'),
     Output('single-input-section', 'children'),
     Output('upload-data', 'style')],
    [Input('prediction-method', 'value')]
)
def update_prediction_interface(prediction_method):
    batch_full_content = html.Div([
        html.Label("使用完整数据集进行批量预测", style={'fontWeight': 'bold', 'color': '#3498db'}),
        html.P("将使用数据集中随机选择的1000条记录进行预测", style={'color': '#666', 'fontSize': '14px'})
    ]) if prediction_method == 'batch_full' else html.Div()
    
    batch_upload_content = html.Div([
        html.Label("上传CSV文件进行批量预测", style={'fontWeight': 'bold', 'color': '#3498db'}),
        html.Div([
            html.H5("📋 CSV文件要求:", style={'marginBottom': '10px'}),
            html.Ul([
                html.Li("包含所有必要的特征列"),
                html.Li("格式与原始数据集一致"),
                html.Li("支持UTF-8编码"),
                html.Li("建议不超过10,000条记录")
            ])
        ], style={'marginTop': '15px', 'padding': '10px', 'backgroundColor': '#fff3cd', 'borderRadius': '5px'})
    ]) if prediction_method == 'batch_upload' else html.Div()
    
    # 单条记录输入界面 - 使用独立的回调处理
    single_input_content = html.Div([
        html.Label("手动输入单条记录进行预测", style={'fontWeight': 'bold', 'color': '#3498db'}),
        
        # 基本信息 - 第一行
        html.Div([
            html.Div([
                html.Label("城市 *", style={'fontWeight': 'bold'}),
                dcc.Input(
                    id='single-city', 
                    type='text', 
                    placeholder='例如: Los Angeles',
                    value=single_input_values['city'],
                    style={'width': '100%', 'padding': '8px', 'border': '1px solid #ddd', 'borderRadius': '4px'}
                )
            ], style={'width': '48%', 'display': 'inline-block', 'verticalAlign': 'top'}),
            
            html.Div([
                html.Label("州 *", style={'fontWeight': 'bold'}),
                dcc.Input(
                    id='single-state', 
                    type='text', 
                    placeholder='例如: CA',
                    value=single_input_values['state'],
                    style={'width': '100%', 'padding': '8px', 'border': '1px solid #ddd', 'borderRadius': '4px'}
                )
            ], style={'width': '48%', 'display': 'inline-block', 'verticalAlign': 'top', 'marginLeft': '4%'}),
        ], style={'marginBottom': '15px'}),
        
        # 地理位置 - 第二行
        html.Div([
            html.Div([
                html.Label("纬度 (Start_Lat) *", style={'fontWeight': 'bold'}),
                dcc.Input(
                    id='single-lat', 
                    type='number', 
                    placeholder='例如: 34.0522',
                    value=single_input_values['lat'],
                    style={'width': '100%', 'padding': '8px', 'border': '1px solid #ddd', 'borderRadius': '4px'}
                )
            ], style={'width': '32%', 'display': 'inline-block', 'verticalAlign': 'top'}),
            
            html.Div([
                html.Label("经度 (Start_Lng) *", style={'fontWeight': 'bold'}),
                dcc.Input(
                    id='single-lng', 
                    type='number', 
                    placeholder='例如: -118.2437',
                    value=single_input_values['lng'],
                    style={'width': '100%', 'padding': '8px', 'border': '1px solid #ddd', 'borderRadius': '4px'}
                )
            ], style={'width': '32%', 'display': 'inline-block', 'verticalAlign': 'top', 'marginLeft': '2%'}),
            
            html.Div([
                html.Label("距离 (Distance(mi))", style={'fontWeight': 'bold'}),
                dcc.Input(
                    id='single-distance', 
                    type='number', 
                    placeholder='默认: 0.1',
                    value=single_input_values['distance'],
                    style={'width': '100%', 'padding': '8px', 'border': '1px solid #ddd', 'borderRadius': '4px'}
                )
            ], style={'width': '32%', 'display': 'inline-block', 'verticalAlign': 'top', 'marginLeft': '2%'}),
        ], style={'marginBottom': '15px'}),
        
        # 天气和时间信息 - 第三行
        html.Div([
            html.Div([
                html.Label("天气条件 *", style={'fontWeight': 'bold'}),
                dcc.Dropdown(
                    id='single-weather',
                    options=[
                        {'label': 'Clear', 'value': 'Clear'},
                        {'label': 'Cloudy', 'value': 'Cloudy'},
                        {'label': 'Rain', 'value': 'Rain'},
                        {'label': 'Snow', 'value': 'Snow'},
                        {'label': 'Fog', 'value': 'Fog'},
                        {'label': 'Thunderstorm', 'value': 'Thunderstorm'}
                    ],
                    value=single_input_values['weather'],
                    placeholder="选择天气条件",
                    style={'border': '1px solid #ddd'}
                )
            ], style={'width': '48%', 'display': 'inline-block', 'verticalAlign': 'top'}),
            
            html.Div([
                html.Label("星期 *", style={'fontWeight': 'bold'}),
                dcc.Dropdown(
                    id='single-weekday',
                    options=[
                        {'label': '星期一', 'value': 'Monday'},
                        {'label': '星期二', 'value': 'Tuesday'},
                        {'label': '星期三', 'value': 'Wednesday'},
                        {'label': '星期四', 'value': 'Thursday'},
                        {'label': '星期五', 'value': 'Friday'},
                        {'label': '星期六', 'value': 'Saturday'},
                        {'label': '星期日', 'value': 'Sunday'}
                    ],
                    value=single_input_values['weekday'],
                    placeholder="选择星期",
                    style={'border': '1px solid #ddd'}
                )
            ], style={'width': '48%', 'display': 'inline-block', 'verticalAlign': 'top', 'marginLeft': '4%'}),
        ], style={'marginBottom': '15px'}),
        
        # 数值特征 - 第四行
        html.Div([
            html.Div([
                html.Label("温度 (°F) *", style={'fontWeight': 'bold'}),
                dcc.Input(
                    id='single-temperature', 
                    type='number', 
                    placeholder='例如: 75',
                    value=single_input_values['temperature'],
                    style={'width': '100%', 'padding': '8px', 'border': '1px solid #ddd', 'borderRadius': '4px'}
                )
            ], style={'width': '32%', 'display': 'inline-block', 'verticalAlign': 'top'}),
            
            html.Div([
                html.Label("湿度 (%) *", style={'fontWeight': 'bold'}),
                dcc.Input(
                    id='single-humidity', 
                    type='number', 
                    placeholder='例如: 60',
                    value=single_input_values['humidity'],
                    style={'width': '100%', 'padding': '8px', 'border': '1px solid #ddd', 'borderRadius': '4px'}
                )
            ], style={'width': '32%', 'display': 'inline-block', 'verticalAlign': 'top', 'marginLeft': '2%'}),
            
            html.Div([
                html.Label("气压 (in) *", style={'fontWeight': 'bold'}),
                dcc.Input(
                    id='single-pressure', 
                    type='number', 
                    placeholder='例如: 29.92',
                    value=single_input_values['pressure'],
                    style={'width': '100%', 'padding': '8px', 'border': '1px solid #ddd', 'borderRadius': '4px'}
                )
            ], style={'width': '32%', 'display': 'inline-block', 'verticalAlign': 'top', 'marginLeft': '2%'}),
        ], style={'marginBottom': '15px'}),
        
        # 数值特征 - 第五行
        html.Div([
            html.Div([
                html.Label("能见度 (mi) *", style={'fontWeight': 'bold'}),
                dcc.Input(
                    id='single-visibility', 
                    type='number', 
                    placeholder='例如: 10',
                    value=single_input_values['visibility'],
                    style={'width': '100%', 'padding': '8px', 'border': '1px solid #ddd', 'borderRadius': '4px'}
                )
            ], style={'width': '32%', 'display': 'inline-block', 'verticalAlign': 'top'}),
            
            html.Div([
                html.Label("风速 (mph)", style={'fontWeight': 'bold'}),
                dcc.Input(
                    id='single-wind-speed', 
                    type='number', 
                    placeholder='默认: 5',
                    value=single_input_values['wind_speed'],
                    style={'width': '100%', 'padding': '8px', 'border': '1px solid #ddd', 'borderRadius': '4px'}
                )
            ], style={'width': '32%', 'display': 'inline-block', 'verticalAlign': 'top', 'marginLeft': '2%'}),
            
            html.Div([
                html.Label("降水量 (in)", style={'fontWeight': 'bold'}),
                dcc.Input(
                    id='single-precipitation', 
                    type='number', 
                    placeholder='默认: 0',
                    value=single_input_values['precipitation'],
                    style={'width': '100%', 'padding': '8px', 'border': '1px solid #ddd', 'borderRadius': '4px'}
                )
            ], style={'width': '32%', 'display': 'inline-block', 'verticalAlign': 'top', 'marginLeft': '2%'}),
        ], style={'marginBottom': '15px'}),
        
        # 时间和风向 - 第六行
        html.Div([
            html.Div([
                html.Label("年份 (Year)", style={'fontWeight': 'bold'}),
                dcc.Input(
                    id='single-year', 
                    type='number', 
                    placeholder=f'默认: {datetime.now().year}',
                    value=single_input_values['year'],
                    style={'width': '100%', 'padding': '8px', 'border': '1px solid #ddd', 'borderRadius': '4px'}
                )
            ], style={'width': '24%', 'display': 'inline-block', 'verticalAlign': 'top'}),
            
            html.Div([
                html.Label("月份 (Month)", style={'fontWeight': 'bold'}),
                dcc.Input(
                    id='single-month', 
                    type='number', 
                    placeholder=f'默认: {datetime.now().month}',
                    value=single_input_values['month'],
                    style={'width': '100%', 'padding': '8px', 'border': '1px solid #ddd', 'borderRadius': '4px'}
                )
            ], style={'width': '24%', 'display': 'inline-block', 'verticalAlign': 'top', 'marginLeft': '1%'}),
            
            html.Div([
                html.Label("小时 (Hour)", style={'fontWeight': 'bold'}),
                dcc.Input(
                    id='single-hour', 
                    type='number', 
                    placeholder=f'默认: {datetime.now().hour}',
                    value=single_input_values['hour'],
                    style={'width': '100%', 'padding': '8px', 'border': '1px solid #ddd', 'borderRadius': '4px'}
                )
            ], style={'width': '24%', 'display': 'inline-block', 'verticalAlign': 'top', 'marginLeft': '1%'}),
            
            html.Div([
                html.Label("风向 (Wind_Direction)", style={'fontWeight': 'bold'}),
                dcc.Dropdown(
                    id='single-wind-direction',
                    options=[
                        {'label': '北 (N)', 'value': 'N'},
                        {'label': '南 (S)', 'value': 'S'},
                        {'label': '东 (E)', 'value': 'E'},
                        {'label': '西 (W)', 'value': 'W'},
                        {'label': '东北 (NE)', 'value': 'NE'},
                        {'label': '西北 (NW)', 'value': 'NW'},
                        {'label': '东南 (SE)', 'value': 'SE'},
                        {'label': '西南 (SW)', 'value': 'SW'},
                        {'label': '北北东 (NNE)', 'value': 'NNE'},
                        {'label': '东北东 (ENE)', 'value': 'ENE'},
                        {'label': '东东南 (ESE)', 'value': 'ESE'},
                        {'label': '南南东 (SSE)', 'value': 'SSE'},
                        {'label': '南南西 (SSW)', 'value': 'SSW'},
                        {'label': '西西南 (WSW)', 'value': 'WSW'},
                        {'label': '西西北 (WNW)', 'value': 'WNW'},
                        {'label': '北北西 (NNW)', 'value': 'NNW'},
                        {'label': '平静 (CALM)', 'value': 'CALM'},
                        {'label': '多变 (VAR)', 'value': 'VAR'}
                    ],
                    value=single_input_values['wind_direction'],
                    style={'border': '1px solid #ddd'}
                )
            ], style={'width': '24%', 'display': 'inline-block', 'verticalAlign': 'top', 'marginLeft': '1%'}),
        ], style={'marginBottom': '15px'}),
        
        # 白天/夜晚选择 - 第七行
        html.Div([
            html.Div([
                html.Label("白天/夜晚 (Sunrise_Sunset)", style={'fontWeight': 'bold'}),
                dcc.RadioItems(
                    id='single-sunrise-sunset',
                    options=[
                        {'label': '白天 (Day)', 'value': 'Day'},
                        {'label': '夜晚 (Night)', 'value': 'Night'}
                    ],
                    value=single_input_values['sunrise_sunset'],
                    labelStyle={'display': 'inline-block', 'marginRight': '15px'}
                )
            ], style={'width': '100%', 'display': 'inline-block', 'verticalAlign': 'top'}),
        ], style={'marginBottom': '15px'}),
        
        # 基础设施特征 - 第八行 (TRUE/FALSE 选择)
        html.Div([
            html.Label("基础设施特征 (请选择相关设施)", style={'fontWeight': 'bold', 'marginBottom': '10px'}),
            
            html.Div([
                # 第一列
                html.Div([
                    dcc.Checklist(
                        id='single-amenity',
                        options=[{'label': '便利设施 (Amenity)', 'value': 'TRUE'}],
                        value=['TRUE'] if single_input_values['amenity'] else [],
                        labelStyle={'display': 'block'}
                    ),
                    dcc.Checklist(
                        id='single-bump',
                        options=[{'label': '减速带 (Bump)', 'value': 'TRUE'}],
                        value=['TRUE'] if single_input_values['bump'] else [],
                        labelStyle={'display': 'block'}
                    ),
                    dcc.Checklist(
                        id='single-crossing',
                        options=[{'label': '交叉口 (Crossing)', 'value': 'TRUE'}],
                        value=['TRUE'] if single_input_values['crossing'] else [],
                        labelStyle={'display': 'block'}
                    ),
                    dcc.Checklist(
                        id='single-give-way',
                        options=[{'label': '让行标志 (Give_Way)', 'value': 'TRUE'}],
                        value=['TRUE'] if single_input_values['give_way'] else [],
                        labelStyle={'display': 'block'}
                    ),
                ], style={'width': '19%', 'display': 'inline-block', 'verticalAlign': 'top'}),
                
                # 第二列
                html.Div([
                    dcc.Checklist(
                        id='single-junction',
                        options=[{'label': '路口 (Junction)', 'value': 'TRUE'}],
                        value=['TRUE'] if single_input_values['junction'] else [],
                        labelStyle={'display': 'block'}
                    ),
                    dcc.Checklist(
                        id='single-no-exit',
                        options=[{'label': '无出口 (No_Exit)', 'value': 'TRUE'}],
                        value=['TRUE'] if single_input_values['no_exit'] else [],
                        labelStyle={'display': 'block'}
                    ),
                    dcc.Checklist(
                        id='single-railway',
                        options=[{'label': '铁路 (Railway)', 'value': 'TRUE'}],
                        value=['TRUE'] if single_input_values['railway'] else [],
                        labelStyle={'display': 'block'}
                    ),
                    dcc.Checklist(
                        id='single-roundabout',
                        options=[{'label': '环岛 (Roundabout)', 'value': 'TRUE'}],
                        value=['TRUE'] if single_input_values['roundabout'] else [],
                        labelStyle={'display': 'block'}
                    ),
                ], style={'width': '19%', 'display': 'inline-block', 'verticalAlign': 'top', 'marginLeft': '1%'}),
                
                # 第三列
                html.Div([
                    dcc.Checklist(
                        id='single-station',
                        options=[{'label': '车站 (Station)', 'value': 'TRUE'}],
                        value=['TRUE'] if single_input_values['station'] else [],
                        labelStyle={'display': 'block'}
                    ),
                    dcc.Checklist(
                        id='single-stop',
                        options=[{'label': '停车标志 (Stop)', 'value': 'TRUE'}],
                        value=['TRUE'] if single_input_values['stop'] else [],
                        labelStyle={'display': 'block'}
                    ),
                    dcc.Checklist(
                        id='single-traffic-calming',
                        options=[{'label': '交通稳静化 (Traffic_Calming)', 'value': 'TRUE'}],
                        value=['TRUE'] if single_input_values['traffic_calming'] else [],
                        labelStyle={'display': 'block'}
                    ),
                    dcc.Checklist(
                        id='single-traffic-signal',
                        options=[{'label': '交通信号灯 (Traffic_Signal)', 'value': 'TRUE'}],
                        value=['TRUE'] if single_input_values['traffic_signal'] else [],
                        labelStyle={'display': 'block'}
                    ),
                ], style={'width': '19%', 'display': 'inline-block', 'verticalAlign': 'top', 'marginLeft': '1%'}),
                
                # 第四列
                html.Div([
                    dcc.Checklist(
                        id='single-turning-loop',
                        options=[{'label': '转向环路 (Turning_Loop)', 'value': 'TRUE'}],
                        value=['TRUE'] if single_input_values['turning_loop'] else [],
                        labelStyle={'display': 'block'}
                    ),
                ], style={'width': '19%', 'display': 'inline-block', 'verticalAlign': 'top', 'marginLeft': '1%'}),
                
            ], style={'padding': '10px', 'backgroundColor': '#f8f9fa', 'borderRadius': '5px'}),
        ], style={'marginBottom': '15px'}),
        
        html.Div([
            html.Label("备注:", style={'fontWeight': 'bold', 'color': '#666'}),
            html.P("带 * 的字段为必填项，其他字段有默认值", style={'fontSize': '12px', 'color': '#999', 'margin': '5px 0'})
        ])
    ]) if prediction_method == 'single_input' else html.Div()
    
    # 控制上传组件的显示
    upload_style = {
        'width': '100%', 'height': '80px', 'lineHeight': '25px',
        'borderWidth': '2px', 'borderStyle': 'dashed', 'borderColor': '#3498db',
        'borderRadius': '5px', 'textAlign': 'center', 'padding': '10px',
        'margin': '10px 0', 'backgroundColor': '#f8f9fa'
    }
    
    if prediction_method != 'batch_upload':
        upload_style['display'] = 'none'
    
    return batch_full_content, batch_upload_content, single_input_content, upload_style

# 单条记录输入值的更新回调 - 只在单条记录界面显示时工作
@app.callback(
    [Output('single-city', 'value'),
     Output('single-state', 'value'),
     Output('single-temperature', 'value'),
     Output('single-humidity', 'value'),
     Output('single-weather', 'value'),
     Output('single-weekday', 'value'),
     Output('single-pressure', 'value'),
     Output('single-visibility', 'value'),
     Output('single-wind-speed', 'value'),
     Output('single-precipitation', 'value'),
     Output('single-lat', 'value'),
     Output('single-lng', 'value'),
     Output('single-distance', 'value'),
     Output('single-wind-direction', 'value'),
     Output('single-year', 'value'),
     Output('single-month', 'value'),
     Output('single-hour', 'value'),
     Output('single-sunrise-sunset', 'value'),
     Output('single-amenity', 'value'),
     Output('single-bump', 'value'),
     Output('single-crossing', 'value'),
     Output('single-give-way', 'value'),
     Output('single-junction', 'value'),
     Output('single-no-exit', 'value'),
     Output('single-railway', 'value'),
     Output('single-roundabout', 'value'),
     Output('single-station', 'value'),
     Output('single-stop', 'value'),
     Output('single-traffic-calming', 'value'),
     Output('single-traffic-signal', 'value'),
     Output('single-turning-loop', 'value')],
    [Input('single-city', 'value'),
     Input('single-state', 'value'),
     Input('single-temperature', 'value'),
     Input('single-humidity', 'value'),
     Input('single-weather', 'value'),
     Input('single-weekday', 'value'),
     Input('single-pressure', 'value'),
     Input('single-visibility', 'value'),
     Input('single-wind-speed', 'value'),
     Input('single-precipitation', 'value'),
     Input('single-lat', 'value'),
     Input('single-lng', 'value'),
     Input('single-distance', 'value'),
     Input('single-wind-direction', 'value'),
     Input('single-year', 'value'),
     Input('single-month', 'value'),
     Input('single-hour', 'value'),
     Input('single-sunrise-sunset', 'value'),
     Input('single-amenity', 'value'),
     Input('single-bump', 'value'),
     Input('single-crossing', 'value'),
     Input('single-give-way', 'value'),
     Input('single-junction', 'value'),
     Input('single-no-exit', 'value'),
     Input('single-railway', 'value'),
     Input('single-roundabout', 'value'),
     Input('single-station', 'value'),
     Input('single-stop', 'value'),
     Input('single-traffic-calming', 'value'),
     Input('single-traffic-signal', 'value'),
     Input('single-turning-loop', 'value')],
    prevent_initial_call=False
)
def update_single_input_values(city, state, temperature, humidity, weather, weekday,
                              pressure, visibility, wind_speed, precipitation,
                              lat, lng, distance, wind_direction, year, month, hour,
                              sunrise_sunset, amenity, bump, crossing, give_way, junction,
                              no_exit, railway, roundabout, station, stop, traffic_calming,
                              traffic_signal, turning_loop):
    # 更新全局变量中的值
    global single_input_values
    
    # 获取触发回调的组件ID
    triggered_id = ctx.triggered_id if ctx.triggered_id else None
    
    if triggered_id:
        print(f"📝 更新单条记录输入值: {triggered_id}")
        # 只更新被修改的值
        if city is not None:
            single_input_values['city'] = city
        if state is not None:
            single_input_values['state'] = state
        if temperature is not None:
            single_input_values['temperature'] = temperature
        if humidity is not None:
            single_input_values['humidity'] = humidity
        if weather is not None:
            single_input_values['weather'] = weather
        if weekday is not None:
            single_input_values['weekday'] = weekday
        if pressure is not None:
            single_input_values['pressure'] = pressure
        if visibility is not None:
            single_input_values['visibility'] = visibility
        if wind_speed is not None:
            single_input_values['wind_speed'] = wind_speed
        if precipitation is not None:
            single_input_values['precipitation'] = precipitation
        if lat is not None:
            single_input_values['lat'] = lat
        if lng is not None:
            single_input_values['lng'] = lng
        if distance is not None:
            single_input_values['distance'] = distance
        if wind_direction is not None:
            single_input_values['wind_direction'] = wind_direction
        if year is not None:
            single_input_values['year'] = year
        if month is not None:
            single_input_values['month'] = month
        if hour is not None:
            single_input_values['hour'] = hour
        if sunrise_sunset is not None:
            single_input_values['sunrise_sunset'] = sunrise_sunset
        
        # 处理布尔值
        single_input_values['amenity'] = bool(amenity and 'TRUE' in amenity)
        single_input_values['bump'] = bool(bump and 'TRUE' in bump)
        single_input_values['crossing'] = bool(crossing and 'TRUE' in crossing)
        single_input_values['give_way'] = bool(give_way and 'TRUE' in give_way)
        single_input_values['junction'] = bool(junction and 'TRUE' in junction)
        single_input_values['no_exit'] = bool(no_exit and 'TRUE' in no_exit)
        single_input_values['railway'] = bool(railway and 'TRUE' in railway)
        single_input_values['roundabout'] = bool(roundabout and 'TRUE' in roundabout)
        single_input_values['station'] = bool(station and 'TRUE' in station)
        single_input_values['stop'] = bool(stop and 'TRUE' in stop)
        single_input_values['traffic_calming'] = bool(traffic_calming and 'TRUE' in traffic_calming)
        single_input_values['traffic_signal'] = bool(traffic_signal and 'TRUE' in traffic_signal)
        single_input_values['turning_loop'] = bool(turning_loop and 'TRUE' in turning_loop)
    
    # 返回当前值（保持界面同步）
    return (
        single_input_values['city'],
        single_input_values['state'],
        single_input_values['temperature'],
        single_input_values['humidity'],
        single_input_values['weather'],
        single_input_values['weekday'],
        single_input_values['pressure'],
        single_input_values['visibility'],
        single_input_values['wind_speed'],
        single_input_values['precipitation'],
        single_input_values['lat'],
        single_input_values['lng'],
        single_input_values['distance'],
        single_input_values['wind_direction'],
        single_input_values['year'],
        single_input_values['month'],
        single_input_values['hour'],
        single_input_values['sunrise_sunset'],
        ['TRUE'] if single_input_values['amenity'] else [],
        ['TRUE'] if single_input_values['bump'] else [],
        ['TRUE'] if single_input_values['crossing'] else [],
        ['TRUE'] if single_input_values['give_way'] else [],
        ['TRUE'] if single_input_values['junction'] else [],
        ['TRUE'] if single_input_values['no_exit'] else [],
        ['TRUE'] if single_input_values['railway'] else [],
        ['TRUE'] if single_input_values['roundabout'] else [],
        ['TRUE'] if single_input_values['station'] else [],
        ['TRUE'] if single_input_values['stop'] else [],
        ['TRUE'] if single_input_values['traffic_calming'] else [],
        ['TRUE'] if single_input_values['traffic_signal'] else [],
        ['TRUE'] if single_input_values['turning_loop'] else []
    )

# 上传文件处理回调
@app.callback(
    Output('upload-filename', 'children'),
    Input('upload-data', 'contents'),
    State('upload-data', 'filename')
)
def update_upload_status(contents, filename):
    if contents is not None:
        return html.Div([
            html.Span("✅ ", style={'color': 'green'}),
            html.Span(f"已上传: {filename}"),
            html.Br(),
            html.Span("点击'运行预测'按钮开始预测", style={'color': '#666', 'fontSize': '12px'})
        ], style={'color': 'green'})
    return html.Div(["📁 等待文件上传..."], style={'color': 'gray'})

# 查询回调函数 - 更新图表和表格
@app.callback(
    [Output('time-trend-chart', 'figure'),
     Output('severity-pie-chart', 'figure'),
     Output('weather-impact-chart', 'figure'),
     Output('data-table', 'data'),
     Output('query-status-info', 'children'),
     Output('geo-stats-content', 'children')],
    [Input('query-button', 'n_clicks')],
    [State('date-picker', 'start_date'),
     State('date-picker', 'end_date'),
     State('severity-filter', 'value'),
     State('state-filter', 'value'),
     State('city-filter', 'value'),  # 现在这是输入框
     State('weather-filter', 'value'),
     State('weekday-filter', 'value'),
     State('temperature-slider', 'value'),
     State('humidity-slider', 'value'),
     State('pressure-slider', 'value'),
     State('visibility-slider', 'value'),
     State('wind-direction-filter', 'value'),
     State('wind-chill-slider', 'value')]
)
def update_query_results(n_clicks, start_date, end_date, severity_filter, state_filter, city_input, 
                 weather_filter, weekday_filter, temperature_range, humidity_range, 
                 pressure_range, visibility_range, wind_direction_filter, wind_chill_range):
    global query_results
    
    if n_clicks == 0 or len(df) == 0:
        empty_fig = go.Figure()
        empty_fig.update_layout(title="请点击查询按钮查看数据", 
                               xaxis_title="", yaxis_title="",
                               annotations=[dict(text="点击上方查询按钮", showarrow=False)])
        empty_data = []
        status_msg = html.Div("请设置查询条件后点击查询按钮", style={'color': '#666'})
        empty_stats = html.Div("请先查询数据以显示地理统计")
        return empty_fig, empty_fig, empty_fig, empty_data, status_msg, empty_stats
    
    filtered_df = df.copy()
    
    # 应用筛选条件
    if start_date and end_date and 'Start_Time' in filtered_df.columns:
        filtered_df = filtered_df[(filtered_df['Start_Time'] >= start_date) & 
                                 (filtered_df['Start_Time'] <= end_date)]
    
    if severity_filter and 'Severity' in filtered_df.columns:
        filtered_df = filtered_df[filtered_df['Severity'].isin(severity_filter)]
    
    if state_filter and 'State' in filtered_df.columns:
        filtered_df = filtered_df[filtered_df['State'].isin(state_filter)]
    
    # 修改：处理城市输入框
    if city_input and 'City' in filtered_df.columns:
        # 分割输入的城市名称（支持多个城市，用逗号分隔）
        city_list = [city.strip() for city in city_input.split(',') if city.strip()]
        filtered_df = filtered_df[filtered_df['City'].isin(city_list)]
    
    if weather_filter and 'Weather_Condition' in filtered_df.columns:
        filtered_df = filtered_df[filtered_df['Weather_Condition'].isin(weather_filter)]
    
    if weekday_filter and 'Weekday_Name' in filtered_df.columns:
        filtered_df = filtered_df[filtered_df['Weekday_Name'].isin(weekday_filter)]
    
    if temperature_range and 'Temperature(F)' in filtered_df.columns:
        filtered_df = filtered_df[
            (filtered_df['Temperature(F)'] >= temperature_range[0]) & 
            (filtered_df['Temperature(F)'] <= temperature_range[1])
        ]
    
    if humidity_range and 'Humidity(%)' in filtered_df.columns:
        filtered_df = filtered_df[
            (filtered_df['Humidity(%)'] >= humidity_range[0]) & 
            (filtered_df['Humidity(%)'] <= humidity_range[1])
        ]
    
    if pressure_range and 'Pressure(in)' in filtered_df.columns:
        filtered_df = filtered_df[
            (filtered_df['Pressure(in)'] >= pressure_range[0]) & 
            (filtered_df['Pressure(in)'] <= pressure_range[1])
        ]
    
    if visibility_range and 'Visibility(mi)' in filtered_df.columns:
        filtered_df = filtered_df[
            (filtered_df['Visibility(mi)'] >= visibility_range[0]) & 
            (filtered_df['Visibility(mi)'] <= visibility_range[1])
        ]
    
    if wind_direction_filter and 'Wind_Direction' in filtered_df.columns:
        filtered_df = filtered_df[filtered_df['Wind_Direction'].isin(wind_direction_filter)]
    
    if wind_chill_range and 'Wind_Chill(F)' in filtered_df.columns:
        filtered_df = filtered_df[
            (filtered_df['Wind_Chill(F)'] >= wind_chill_range[0]) & 
            (filtered_df['Wind_Chill(F)'] <= wind_chill_range[1])
        ]
    
    # 保存查询结果
    query_results = filtered_df.copy()
    
    if len(filtered_df) == 0:
        empty_fig = go.Figure()
        empty_fig.update_layout(title="查询结果为空", 
                               annotations=[dict(text="请调整查询条件", showarrow=False)])
        empty_data = []
        status_msg = html.Div("⚠️ 查询条件导致无数据，请调整查询条件", style={'color': 'orange'})
        empty_stats = html.Div("无数据可显示地理统计")
        return empty_fig, empty_fig, empty_fig, empty_data, status_msg, empty_stats
    
    # 生成基础图表
    figures = []
    
    # 时间趋势图
    try:
        time_df = filtered_df.copy()
        time_df['Start_Time'] = pd.to_datetime(time_df['Start_Time'])
        time_df['Date'] = time_df['Start_Time'].dt.date
        time_trend = time_df.groupby(['Date', 'Severity']).size().reset_index(name='Count')
        
        time_fig = px.line(time_trend, x='Date', y='Count', color='Severity',
                          title='事故数量时间趋势', template='plotly_white')
        figures.append(time_fig)
    except Exception as e:
        empty_fig = go.Figure()
        empty_fig.update_layout(title="时间趋势图生成错误")
        figures.append(empty_fig)
    
    # 严重程度饼图
    try:
        severity_counts = filtered_df['Severity'].value_counts().reset_index()
        severity_fig = px.pie(severity_counts, values='count', names='Severity',
                             title='事故严重程度分布', template='plotly_white')
        figures.append(severity_fig)
    except Exception as e:
        empty_fig = go.Figure()
        empty_fig.update_layout(title="饼图生成错误")
        figures.append(empty_fig)
    
    # 天气影响图
    try:
        if 'Weather_Condition' in filtered_df.columns and 'Severity' in filtered_df.columns:
            weather_impact = filtered_df.groupby('Weather_Condition').agg({
                'Severity': 'mean',
                'Start_Time': 'count'
            }).rename(columns={'Start_Time': 'Count'}).reset_index()
            weather_impact = weather_impact[weather_impact['Count'] > 5].head(15)
            
            weather_fig = px.bar(weather_impact, x='Weather_Condition', y='Severity',
                                title='不同天气条件下的平均严重程度', template='plotly_white')
            weather_fig.update_layout(xaxis_tickangle=45)
            figures.append(weather_fig)
        else:
            weather_fig = go.Figure()
            weather_fig.update_layout(title="缺少天气或严重程度数据")
            figures.append(weather_fig)
    except Exception as e:
        empty_fig = go.Figure()
        empty_fig.update_layout(title="天气影响图生成错误")
        figures.append(empty_fig)
    
    # 表格数据
    try:
        table_columns = ['Start_Time', 'City', 'State', 'Severity', 'Weather_Condition', 'Temperature(F)']
        available_columns = [col for col in table_columns if col in filtered_df.columns]
        table_data = filtered_df[available_columns].head(10).to_dict('records')
    except Exception as e:
        table_data = []
    
    # 状态信息
    status_msg = html.Div([
        html.Span(f"✅ 查询成功 | ", style={'fontWeight': 'bold', 'color': 'green'}),
        html.Span(f"查询到 {len(filtered_df)} 条记录"),
        html.Br(),
        html.Span("点击'导出查询结果'按钮可下载查询数据", style={'color': '#666', 'fontSize': '14px'})
    ])
    
    # 地理分布数据统计
    try:
        if 'Start_Lat' in filtered_df.columns and 'Start_Lng' in filtered_df.columns:
            # 移除无效的经纬度
            valid_coords = filtered_df[
                (filtered_df['Start_Lat'].between(-90, 90)) & 
                (filtered_df['Start_Lng'].between(-180, 180))
            ]
            
            if len(valid_coords) == 0:
                stats_content = html.Div("无有效的经纬度数据")
            else:
                # 州级统计
                state_stats = valid_coords['State'].value_counts().head(10).reset_index()
                state_stats.columns = ['State', 'count']
                
                # 城市统计
                city_stats = valid_coords.groupby(['City', 'State']).size().reset_index(name='count').nlargest(10, 'count')
                
                # 严重程度统计
                severity_stats = valid_coords['Severity'].value_counts().reset_index()
                severity_stats.columns = ['Severity', 'count']
                
                stats_content = html.Div([
                    html.Div([
                        html.Div([
                            html.H6("事故最多的前10个州", style={'marginBottom': 10}),
                            dash_table.DataTable(
                                data=state_stats.to_dict('records'),
                                columns=[{"name": "州", "id": "State"}, {"name": "事故数量", "id": "count"}],
                                style_cell={'textAlign': 'center', 'padding': '5px'},
                                style_header={'backgroundColor': '#3498db', 'color': 'white', 'fontWeight': 'bold'}
                            )
                        ], style={'width': '48%', 'display': 'inline-block', 'verticalAlign': 'top'}),
                        
                        html.Div([
                            html.H6("严重程度分布", style={'marginBottom': 10}),
                            dash_table.DataTable(
                                data=severity_stats.to_dict('records'),
                                columns=[{"name": "严重程度", "id": "Severity"}, {"name": "数量", "id": "count"}],
                                style_cell={'textAlign': 'center', 'padding': '5px'},
                                style_header={'backgroundColor': '#e74c3c', 'color': 'white', 'fontWeight': 'bold'}
                            )
                        ], style={'width': '48%', 'display': 'inline-block', 'verticalAlign': 'top', 'marginLeft': '4%'}),
                    ]),
                    
                    # 城市级统计
                    html.Div([
                        html.H6("事故最多的前10个城市", style={'marginTop': 20, 'marginBottom': 10}),
                        dash_table.DataTable(
                            data=city_stats.to_dict('records'),
                            columns=[{"name": "城市", "id": "City"}, {"name": "州", "id": "State"}, {"name": "事故数量", "id": "count"}],
                            style_cell={'textAlign': 'center', 'padding': '5px'},
                            style_header={'backgroundColor': '#27ae60', 'color': 'white', 'fontWeight': 'bold'},
                            style_data={'whiteSpace': 'normal', 'height': 'auto'}
                        )
                    ]),
                    
                    # 汇总统计
                    html.Div([
                        html.H6("地理分布汇总", style={'marginTop': 20, 'marginBottom': 10}),
                        html.Div([
                            html.Div([
                                html.P(f"总事故数: {len(valid_coords)}", 
                                      style={'fontWeight': 'bold', 'color': '#2c3e50'}),
                                html.P(f"涉及州数: {valid_coords['State'].nunique()}"),
                                html.P(f"涉及城市数: {valid_coords['City'].nunique()}"),
                            ], style={'width': '32%', 'display': 'inline-block', 'verticalAlign': 'top', 
                                     'padding': '10px', 'backgroundColor': '#f8f9fa', 'borderRadius': '5px'}),
                            
                            html.Div([
                                html.P(f"平均纬度: {valid_coords['Start_Lat'].mean():.4f}", 
                                      style={'fontWeight': 'bold', 'color': '#2c3e50'}),
                                html.P(f"平均经度: {valid_coords['Start_Lng'].mean():.4f}"),
                                html.P(f"经纬度范围: {valid_coords['Start_Lat'].max()-valid_coords['Start_Lat'].min():.2f}° × {valid_coords['Start_Lng'].max()-valid_coords['Start_Lng'].min():.2f}°"),
                            ], style={'width': '32%', 'display': 'inline-block', 'verticalAlign': 'top', 'marginLeft': '2%',
                                     'padding': '10px', 'backgroundColor': '#f8f9fa', 'borderRadius': '5px'}),
                            
                            html.Div([
                                html.P("数据质量", style={'fontWeight': 'bold', 'color': '#2c3e50'}),
                                html.P(f"有效坐标: {len(valid_coords)}"),
                                html.P(f"无效坐标: {len(filtered_df) - len(valid_coords)}"),
                            ], style={'width': '32%', 'display': 'inline-block', 'verticalAlign': 'top', 'marginLeft': '2%',
                                     'padding': '10px', 'backgroundColor': '#f8f9fa', 'borderRadius': '5px'}),
                        ])
                    ])
                ], style={'padding': '20px', 'backgroundColor': '#f8f9fa', 'borderRadius': '10px'})
        else:
            stats_content = html.Div("缺少经纬度数据")
            
    except Exception as e:
        stats_content = html.Div(f"地理统计生成错误: {str(e)}")
    
    return *figures, table_data, status_msg, stats_content

# 预测回调 - 处理所有三种预测方式
@app.callback(
    Output('prediction-results', 'children'),
    [Input('predict-button', 'n_clicks')],
    [State('prediction-method', 'value'),
     State('upload-data', 'contents')]
)
def run_prediction(n_clicks, prediction_method, upload_contents):
    global prediction_results, current_prediction_method, single_input_values
    
    if n_clicks == 0:
        return html.Div("请选择预测方式并点击运行预测按钮")
    
    if model is None:
        return html.Div([
            html.H4("❌ 模型未加载", style={'color': 'red'}),
            html.P("请先运行 model.py 训练模型并确保模型文件在 models/ 目录中")
        ])
    
    # 添加模型诊断
    print("\n" + "="*50)
    print("🚀 开始预测流程 - 诊断信息")
    print("="*50)
    
    print("=== 模型诊断信息 ===")
    print(f"✅ 模型已加载: {model is not None}")
    if model is not None:
        print(f"📊 模型类型: {type(model)}")
        
        # 如果是分类器，检查类别
        if hasattr(model, 'classes_'):
            print(f"📊 模型类别: {model.classes_}")
            print(f"📊 类别数量: {len(model.classes_)}")
    
    print(f"✅ 特征列已加载: {feature_columns is not None}")
    if feature_columns is not None:
        print(f"📊 特征列数量: {len(feature_columns)}")
        print(f"📊 前10个特征: {feature_columns[:10]}")
    
    try:
        # 根据预测方式获取数据
        current_prediction_method = prediction_method
        
        if prediction_method == 'batch_full':
            # 使用完整数据集
            prediction_df = df.copy()
            if len(prediction_df) > 1000:
                prediction_df = prediction_df.sample(1000, random_state=42)
            data_source = "完整数据集（1000条样本）"
            print(f"📁 数据源: {data_source}")
            print(f"📊 输入数据形状: {prediction_df.shape}")
            
        elif prediction_method == 'batch_upload':
            # 处理上传的文件
            if upload_contents is None:
                return html.Div([
                    html.H4("❌ 未上传文件", style={'color': 'red'}),
                    html.P("请先上传CSV文件")
                ])
            
            content_type, content_string = upload_contents.split(',')
            decoded = base64.b64decode(content_string)
            prediction_df = pd.read_csv(StringIO(decoded.decode('utf-8')))
            data_source = f"上传文件（{len(prediction_df)}条记录）"
            print(f"📁 数据源: {data_source}")
            print(f"📊 输入数据形状: {prediction_df.shape}")
            
        elif prediction_method == 'single_input':
            # 使用全局变量中的用户输入值
            print("📊 使用用户输入的单条记录数据")
            print(f"城市: {single_input_values['city']}")
            print(f"温度: {single_input_values['temperature']}")
            print(f"天气: {single_input_values['weather']}")
            
            # 星期名称到数字的映射
            weekday_mapping = {
                'Monday': 0, 'Tuesday': 1, 'Wednesday': 2, 'Thursday': 3,
                'Friday': 4, 'Saturday': 5, 'Sunday': 6
            }
            weekday_number = weekday_mapping.get(single_input_values['weekday'], 0)
            
            prediction_df = pd.DataFrame({
                'City': [single_input_values['city']],
                'State': [single_input_values['state']],
                'Temperature(F)': [float(single_input_values['temperature'])],
                'Humidity(%)': [float(single_input_values['humidity'])],
                'Weather_Condition': [single_input_values['weather']],
                'Weekday_Name': [single_input_values['weekday']],
                'Weekday_Number': [weekday_number],
                'Pressure(in)': [float(single_input_values['pressure'])],
                'Visibility(mi)': [float(single_input_values['visibility'])],
                'Wind_Speed(mph)': [float(single_input_values['wind_speed'])],
                'Precipitation(in)': [float(single_input_values['precipitation'])],
                'Start_Lat': [float(single_input_values['lat'])],
                'Start_Lng': [float(single_input_values['lng'])],
                'Distance(mi)': [float(single_input_values['distance'])],
                'Wind_Direction': [single_input_values['wind_direction']],
                'Year': [int(single_input_values['year'])],
                'Month': [int(single_input_values['month'])],
                'Hour': [int(single_input_values['hour'])],
                'Amenity': [single_input_values['amenity']],
                'Bump': [single_input_values['bump']],
                'Crossing': [single_input_values['crossing']],
                'Give_Way': [single_input_values['give_way']],
                'Junction': [single_input_values['junction']],
                'No_Exit': [single_input_values['no_exit']],
                'Railway': [single_input_values['railway']],
                'Roundabout': [single_input_values['roundabout']],
                'Station': [single_input_values['station']],
                'Stop': [single_input_values['stop']],
                'Traffic_Calming': [single_input_values['traffic_calming']],
                'Traffic_Signal': [single_input_values['traffic_signal']],
                'Turning_Loop': [single_input_values['turning_loop']],
                'Sunrise_Sunset': [single_input_values['sunrise_sunset']],
                'Start_Time': [datetime.now().strftime('%Y-%m-%d %H:%M:%S')],
                'End_Time': [(datetime.now() + timedelta(minutes=30)).strftime('%Y-%m-%d %H:%M:%S')],
                'Wind_Chill(F)': [float(single_input_values['temperature'])],
                'Street': ['Unknown'],
                'County': ['Unknown'],
                'Timezone': ['US/Eastern'],
                'Country': ['US']
            })
            data_source = f"手动输入单条记录 - {single_input_values['city']}, {single_input_values['state']}"
            print(f"📁 数据源: {data_source}")
            print(f"📊 输入数据形状: {prediction_df.shape}")
            print(f"📊 单条记录特征:")
            for col, value in prediction_df.iloc[0].items():
                print(f"   {col}: {value}")
        
        else:
            return html.Div("❌ 未知的预测方式")
        
        if len(prediction_df) == 0:
            return html.Div("❌ 没有数据可用于预测")
        
        # 预处理数据 - 使用调试版本
        print("\n=== 数据预处理 ===")
        processed_data = debug_preprocess_new_data(prediction_df, encoder, scaler)
        
        # 特征一致性检查
        print("\n=== 特征一致性检查 ===")
        if feature_columns is not None:
            processed_data = check_feature_consistency(processed_data, feature_columns)
            print(f"📊 最终输入模型的形状: {processed_data.shape}")
        else:
            print("❌ 特征列为空，跳过一致性检查")
        
        # 进行预测
        print("\n=== 模型预测 ===")
        predictions = model.predict(processed_data)
        
        # 分析预测结果
        unique_predictions, counts = np.unique(predictions, return_counts=True)
        prediction_distribution = dict(zip(unique_predictions, counts))
        print(f"📊 预测结果分布: {prediction_distribution}")
        
        # 保存预测结果 - 每次都重新赋值，避免重复使用
        prediction_results = prediction_df.copy()
        prediction_results['预测严重程度'] = predictions
        
        # 使用0-3的严重程度标签（从轻微到非常严重）
        severity_labels = {0: '轻微 0', 1: '一般 1', 2: '严重 2', 3: '非常严重 3'}
        prediction_results['预测严重程度标签'] = prediction_results['预测严重程度'].map(severity_labels)
        
        print("✅ 预测完成")
        print("="*50 + "\n")
        
        # 单条记录的特殊显示
        if prediction_method == 'single_input':
            severity_label = severity_labels.get(predictions[0], '未知')
            severity_color = {
                '轻微 0': '#27ae60',
                '一般 1': '#f39c12', 
                '严重 2': '#e74c3c',
                '非常严重 3': '#c0392b'
            }.get(severity_label, '#666')
            
            return html.Div([
                html.H4(f"✅ 预测完成", style={'color': '#27ae60', 'marginBottom': 15}),
                html.Div([
                    html.Div([
                        html.H2(f"预测结果: {severity_label}", 
                               style={'color': severity_color, 'textAlign': 'center', 'margin': '20px 0'}),
                        html.Div([
                            html.P(f"📍 地点: {single_input_values['city']}, {single_input_values['state']}"),
                            html.P(f"🌤️ 天气: {single_input_values['weather']}"),
                            html.P(f"📅 星期: {single_input_values['weekday']} (编码: {weekday_number})"),
                            html.P(f"🌡️ 温度: {single_input_values['temperature']}°F"),
                            html.P(f"💧 湿度: {single_input_values['humidity']}%"),
                            html.P(f"📊 气压: {single_input_values['pressure']} in"),
                            html.P(f"👁️ 能见度: {single_input_values['visibility']} mi"),
                            html.P(f"📍 坐标: ({single_input_values['lat']}, {single_input_values['lng']})")
                        ], style={'textAlign': 'left', 'padding': '15px', 'backgroundColor': '#f8f9fa', 'borderRadius': '5px'})
                    ], style={'textAlign': 'center'})
                ]),
                html.Hr(),
                html.P("点击'导出预测结果'按钮可保存此预测记录", style={'color': '#666', 'textAlign': 'center'})
            ])
        
        # 批量预测的显示
        pred_counts = pd.Series(predictions).value_counts().sort_index()
        
        results = []
        total_accidents = len(predictions)
        for severity, count in pred_counts.items():
            percentage = (count / total_accidents) * 100
            results.append(html.Div([
                html.Span(f"{severity_labels.get(severity, severity)}: ", 
                         style={'fontWeight': 'bold', 'color': '#2c3e50'}),
                html.Span(f"{count} 起事故 ({percentage:.1f}%)")
            ], style={'margin': '5px 0'}))
        
        # 创建分布图
        dist_fig = px.pie(
            values=pred_counts.values, 
            names=[severity_labels.get(s, s) for s in pred_counts.index],
            title="预测严重程度分布"
        )
        
        return html.Div([
            html.H4(f"✅ 预测结果 (基于 {data_source}, 共 {total_accidents} 条记录)", 
                   style={'color': '#27ae60', 'marginBottom': 15}),
            html.Div(results, style={'marginBottom': 15}),
            dcc.Graph(figure=dist_fig),
            html.Hr(),
            html.H5("预测数据预览"),
            dash_table.DataTable(
                data=prediction_results[['City', 'State', 'Weather_Condition', '预测严重程度标签']].head(10).to_dict('records'),
                columns=[{"name": i, "id": i} for i in ['City', 'State', 'Weather_Condition', '预测严重程度标签']],
                page_size=5,
                style_cell={'textAlign': 'left', 'padding': '5px'},
                style_header={'backgroundColor': '#3498db', 'color': 'white', 'fontWeight': 'bold'}
            )
        ])
        
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"❌ 预测出错: {str(e)}")
        print(f"详细错误: {error_details}")
        
        return html.Div([
            html.H4("❌ 预测出错", style={'color': 'red'}),
            html.P(f"错误信息: {str(e)}"),
            html.Details([
                html.Summary("查看详细错误信息"),
                html.Pre(error_details, style={
                    'backgroundColor': '#f8f9fa', 
                    'padding': '10px', 
                    'borderRadius': '5px',
                    'overflowX': 'auto',
                    'fontSize': '12px'
                })
            ]),
            html.P("请确保数据包含所有必要的特征列")
        ])

# 导出查询结果回调
@app.callback(
    Output("download-query", "data"),
    Input("export-query-button", "n_clicks"),
    prevent_initial_call=True
)
def export_query_results(n_clicks):
    global query_results
    
    if query_results is None:
        return dash.no_update
    
    # 创建CSV文件
    csv_string = query_results.to_csv(index=False, encoding='utf-8')
    
    # 返回下载文件
    return dict(content=csv_string, filename="交通事故查询结果.csv")

# 导出预测结果回调
@app.callback(
    Output("download-prediction", "data"),
    Input("export-prediction-button", 'n_clicks'),
    prevent_initial_call=True
)
def export_prediction_results(n_clicks):
    global prediction_results
    
    if prediction_results is None:
        return dash.no_update
    
    # 创建CSV文件
    csv_string = prediction_results.to_csv(index=False, encoding='utf-8')
    
    # 返回下载文件
    return dict(content=csv_string, filename="事故严重程度预测结果.csv")

def export_to_html():
    """将Dash应用导出为静态HTML文件"""
    import os
    from dash import Dash
    
    print("🔄 正在导出为HTML文件...")
    
    try:
        # 创建新的简化HTML内容
        html_content = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>美国交通事故交互式分析仪表盘 - 静态版</title>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        .container {
            max-width: 1400px;
            margin: 0 auto;
        }
        .header {
            background: white;
            padding: 30px;
            border-radius: 15px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.1);
            margin-bottom: 30px;
            text-align: center;
        }
        .header h1 {
            color: #2c3e50;
            margin-bottom: 10px;
            font-size: 2.5em;
        }
        .header p {
            color: #7f8c8d;
            font-size: 1.1em;
        }
        .warning {
            background: #fff3cd;
            border: 1px solid #ffeaa7;
            color: #856404;
            padding: 20px;
            border-radius: 10px;
            margin-bottom: 30px;
            text-align: center;
        }
        .features {
            background: white;
            padding: 30px;
            border-radius: 15px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.1);
            margin-bottom: 30px;
        }
        .features h2 {
            color: #2c3e50;
            margin-bottom: 20px;
            text-align: center;
        }
        .feature-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 20px;
        }
        .feature-card {
            background: #f8f9fa;
            padding: 20px;
            border-radius: 10px;
            border-left: 4px solid #3498db;
        }
        .feature-card h3 {
            color: #2c3e50;
            margin-bottom: 10px;
        }
        .instructions {
            background: white;
            padding: 30px;
            border-radius: 15px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.1);
        }
        .instructions h2 {
            color: #2c3e50;
            margin-bottom: 20px;
            text-align: center;
        }
        .code-block {
            background: #2c3e50;
            color: white;
            padding: 15px;
            border-radius: 8px;
            font-family: 'Courier New', monospace;
            margin: 10px 0;
            overflow-x: auto;
        }
        .footer {
            text-align: center;
            color: white;
            padding: 20px;
            margin-top: 30px;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🚗 美国交通事故交互式分析仪表盘</h1>
            <p>基于机器学习的数据分析与预测系统</p>
        </div>
        
        <div class="warning">
            <h3>⚠️ 注意：这是静态介绍页面</h3>
            <p>要使用完整的交互式功能，请运行Python应用</p>
        </div>
        
        <div class="features">
            <h2>📊 系统功能特性</h2>
            <div class="feature-grid">
                <div class="feature-card">
                    <h3>🔍 数据查询分析</h3>
                    <p>• 多条件组合查询</p>
                    <p>• 时间趋势分析</p>
                    <p>• 地理分布统计</p>
                    <p>• 天气影响分析</p>
                </div>
                <div class="feature-card">
                    <h3>🤖 智能预测</h3>
                    <p>• 事故严重程度预测</p>
                    <p>• 批量数据预测</p>
                    <p>• 单条记录预测</p>
                    <p>• 机器学习模型</p>
                </div>
                <div class="feature-card">
                    <h3>📈 可视化展示</h3>
                    <p>• 交互式图表</p>
                    <p>• 实时数据更新</p>
                    <p>• 多维度分析</p>
                    <p>• 数据导出功能</p>
                </div>
            </div>
        </div>
        
        <div class="instructions">
            <h2>🚀 如何启动完整应用</h2>
            <div class="code-block">
                # 在命令行中运行：<br>
                python dashboard.py
            </div>
            <p>启动后访问: <strong>http://127.0.0.1:8050</strong></p>
            
            <h3 style="margin-top: 30px;">📋 系统要求</h3>
            <ul style="margin-left: 20px; margin-top: 10px;">
                <li>Python 3.7+</li>
                <li>Dash, Plotly, Pandas, Scikit-learn</li>
                <li>US_Accidents.csv 数据集</li>
                <li>训练好的机器学习模型</li>
            </ul>
            
            <h3 style="margin-top: 30px;">🔧 主要技术栈</h3>
            <ul style="margin-left: 20px; margin-top: 10px;">
                <li>Dash - 交互式Web框架</li>
                <li>Plotly - 数据可视化</li>
                <li>Scikit-learn - 机器学习</li>
                <li>Pandas - 数据处理</li>
                <li>Joblib - 模型序列化</li>
            </ul>
        </div>
    </div>
    
</body>
</html>
        """
        
        # 保存HTML文件
        with open('交互式仪表盘.html', 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        print("✅ 成功导出为 交互式仪表盘.html")
        print("📁 文件位置: " + os.path.abspath('交互式仪表盘.html'))
        print("💡 这是一个静态介绍页面，要使用完整功能请运行: python dashboard.py")
        
    except Exception as e:
        print(f"❌ 导出失败: {e}")

# 在文件末尾添加
if __name__ == '__main__':
    # 检查是否要导出HTML
    import sys
    if '--export' in sys.argv or '--html' in sys.argv:
        export_to_html()
    else:
        print("🚀 启动交通事故分析仪表盘...")
        print("📊 访问地址: http://127.0.0.1:8050")
        print("🔍 诊断信息将在控制台显示")
        print("💡 要导出为HTML，请使用: python your_script.py --export")
        app.run(debug=True, port=8050)

