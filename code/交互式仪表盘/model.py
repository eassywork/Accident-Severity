import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import  MinMaxScaler,OneHotEncoder,StandardScaler
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import xgboost as xgb
import joblib
import pickle
import os
import sys



# 读取数据
file_path = "../data/US_Accidents.csv"
data2 = pd.read_csv( file_path)


# 数据处理
data2['Is_Weekend'] = data2['Weekday_Number'].apply(lambda x: 1 if x in [5, 6] else 0)
data2['Is_Rush_Hour'] = data2['Hour'].apply(lambda x: 1 if (7 <= x <= 9) or (16 <= x <= 19) else 0)
data2['Start_Time'] = pd.to_datetime(data2['Start_Time'])
data2['End_Time'] = pd.to_datetime(data2['End_Time'])
data2['Duration_Minutes'] = (data2['End_Time'] - data2['Start_Time']).dt.total_seconds() / 60
data2['City_State'] = data2['City'] + ', ' + data2['State']
deletecol= ['Start_Time','End_Time'	,'Turning_Loop','Street','County','Timezone','City','State','Weekday_Name']
data2= data2.drop(deletecol, axis=1)
wind_mapping = {
    'SW': 'Southwest',
    'N': 'North',
    'SE': 'Southeast',
    'CALM': 'CALM',
    'ESE': 'East',
    'E': 'East', 
    'NNE': 'North',
    'SSE': 'South', 
    'S': 'South',
    'WSW': 'West',
    'NNW': 'North',
    'NW': 'Northwest',
    'ENE': 'East',
    'SSW': 'South', 
    'VAR': 'VAR',
    'W': 'West',
    'NE': 'Northeast',
    'WNW': 'West' ,
    'CLAM':'CLAM',
    'VAR':'VAR'
}
data2['Wind_Direction'] = data2['Wind_Direction'].map(wind_mapping)

data2['Weather_Category'] = np.where(
    data2['Weather_Condition'].str.contains('Tornado|Squalls|N/A Precipitation|Showers in the Vicinity', case=False, na=False),
    'SpecialWeather',
    np.where(
        data2['Weather_Condition'].str.contains('T-Storm|Thunder', case=False, na=False),
        'Thunder',
        np.where(
            data2['Weather_Condition'].str.contains('Dust|Sand', case=False, na=False),
            'Dust',
            np.where(
                data2['Weather_Condition'].str.contains('Freezing|Wintry Mix', case=False, na=False),
                'FreezingRain',
                np.where(
                   data2['Weather_Condition'].str.contains('Rain|Shower|Drizzle', case=False, na=False),
                    'Rain',
                    np.where(
                        data2['Weather_Condition'].str.contains('Snow|Sleet', case=False, na=False),
                        'Snow',
                        np.where(
                            data2['Weather_Condition'].str.contains('Fog|Haze|Smoke|Mist', case=False, na=False),
                            'Fog',
                            np.where(
                                data2['Weather_Condition'].str.contains('Cloudy', case=False, na=False),
                                'Cloudy',
                                np.where(
                                    data2['Weather_Condition'].str.contains('Fair|Clear', case=False, na=False),
                                    'Fair',
                                    'Others'
                                )
                            )
                        )
                    )
                )
            )
        )
    )
)

data2= data2.drop('Weather_Condition', axis=1)

cols=['Wind_Chill(F)','Year']
data2= data2.drop(cols, axis=1)

# 特征转换
df= data2.copy()
features_to_scale = ['Start_Lat','Start_Lng','Distance(mi)', 'Temperature(F)', 'Humidity(%)', 'Pressure(in)', 'Visibility(mi)',
                     'Wind_Speed(mph)', 'Precipitation(in)','Month','Hour','Weekday_Number','Duration_Minutes']
df_subset = df[features_to_scale]

scaler = MinMaxScaler()
df_scaled = scaler.fit_transform(df_subset)

df[features_to_scale] = pd.DataFrame(df_scaled, columns=features_to_scale, index=df.index)

categorical_cols = df.select_dtypes(exclude=['number']).columns

# 二元编码特征列表
binary_features = ['Amenity', 'Bump', 'Crossing', 'Give_Way', 
                  'Junction', 'No_Exit', 'Railway', 'Roundabout', 
                  'Station', 'Stop', 'Traffic_Calming', 'Traffic_Signal', 'Sunrise_Sunset']

# 独热编码特征列表
onehot_features = ['Weather_Category', 'Wind_Direction']

# 目标编码特征
target_feature = 'City_State'

class FeatureEncoder(BaseEstimator, TransformerMixin):
    """特征编码器，统一处理各种编码方式"""
    
    def __init__(self):
        self.onehot_encoder = OneHotEncoder(sparse_output=False, drop='first')
        self.city_state_map = None
        
    def fit(self, X, y=None):
        self.onehot_encoder.fit(X[onehot_features])
        if y is not None and target_feature in X.columns:
            self.city_state_map = X.groupby(target_feature)[y.name].mean().to_dict()
        
        return self

    def transform(self, X):
        X_copy = X.copy()
        
        # 处理二元编码
        for col in binary_features:
            if col == 'Sunrise_Sunset':
                # 特殊处理Day/Night
                X_copy[col] = X_copy[col].map({'Day': 1, 'Night': 0})
            else:
                # 处理True/False
                X_copy[col] = X_copy[col].astype(int)
        
        # 处理独热编码
        onehot_encoded = self.onehot_encoder.transform(X_copy[onehot_features])
        onehot_df = pd.DataFrame(
            onehot_encoded,
            columns=self.onehot_encoder.get_feature_names_out(onehot_features),
            index=X_copy.index
        )
        X_copy = X_copy.drop(onehot_features, axis=1)
        X_copy = pd.concat([X_copy, onehot_df], axis=1)
        
        # 处理目标编码
        if self.city_state_map is not None and target_feature in X_copy.columns:
            # 对于训练集中未出现的城市，使用整体均值
            overall_mean = np.mean(list(self.city_state_map.values()))
            X_copy[target_feature] = X_copy[target_feature].map(
                lambda x: self.city_state_map.get(x, overall_mean)
            )
        
        return X_copy
    

encoder = FeatureEncoder()
encoder.fit(df, df['Severity'])
df = encoder.transform(df)

# 建立XGBoost模型
df1 = df[df['Source'] == 'Source2']  
df1=df1.drop('Source', axis=1)

# 定义映射规则，确保所有模型后续使用统一的标签
severity_mapping = {1: 0, 2: 1, 3: 2, 4: 3}
df1['Severity'] = df1['Severity'].map(severity_mapping)

# 划分特征和目标变量（目标变量使用映射后的 Severity_mapped）
X = df1.drop(['Severity'], axis=1)  # 移除原始标签和映射标签列
y = df1['Severity']  # 目标变量为 0-3 的标签

# 划分训练集和测试集（stratify=y 确保训练/测试集标签分布与原数据一致）
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 区分数值型和分类型特征
numeric_features = X.select_dtypes(include=['int64', 'float64']).columns
categorical_features = X.select_dtypes(include=['object', 'category']).columns

# 创建预处理管道
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),  # 数值特征标准化
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)  # 分类特征独热编码
    ])

# 创建XGBoost模型管道
xgb_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', xgb.XGBClassifier(
        n_estimators=100,
        max_depth=8,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric='mlogloss',
        use_label_encoder=False,
        objective='multi:softmax',
        num_class=4
    ))
])

# 计算类别权重来处理不平衡
from collections import Counter
class_counts = Counter(y_train)
total_samples = sum(class_counts.values())
class_weights = {cls: total_samples / (len(class_counts) * count) 
                for cls, count in class_counts.items()}


# 为每个样本计算权重
sample_weights = np.array([class_weights[cls] for cls in y_train])

# 训练模型（通过管道传递样本权重）
xgb_pipeline.fit(
    X_train, 
    y_train,
    classifier__sample_weight=sample_weights  # 传递样本权重处理不平衡
)

# 预测
xgb_y_pred = xgb_pipeline.predict(X_test)

current_file_path = os.path.abspath(__file__)
dashboard_dir = os.path.dirname(current_file_path)
sys.path.append(dashboard_dir)
model_dir = os.path.join(dashboard_dir, 'models')
os.makedirs(model_dir, exist_ok=True)
joblib.dump(xgb_pipeline, os.path.join(model_dir, 'accident_severity_model.pkl'))
joblib.dump(encoder, os.path.join(model_dir, 'feature_encoder.pkl'))
joblib.dump(scaler, os.path.join(model_dir, 'feature_scaler.pkl'))

# 保存特征列名
with open(os.path.join(model_dir, 'feature_columns.pkl'), 'wb') as f:
    pickle.dump(list(X.columns), f)

# 打印保存路径，确认层级结构正确
print(f"模型已保存到：{model_dir}")

