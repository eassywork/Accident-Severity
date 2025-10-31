# utils/feature_encoder.py
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder

# 定义全局的wind_mapping
wind_mapping = {
    'SW': 'Southwest', 'N': 'North', 'SE': 'Southeast', 'CALM': 'CALM',
    'ESE': 'East', 'E': 'East', 'NNE': 'North', 'SSE': 'South', 
    'S': 'South', 'WSW': 'West', 'NNW': 'North', 'NW': 'Northwest',
    'ENE': 'East', 'SSW': 'South', 'VAR': 'VAR', 'W': 'West',
    'NE': 'Northeast', 'WNW': 'West', 'CLAM': 'CLAM', 'VAR': 'VAR'
}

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
        if onehot_features[0] in X.columns:
            self.onehot_encoder.fit(X[onehot_features])
        if y is not None and target_feature in X.columns:
            self.city_state_map = X.groupby(target_feature)[y.name].mean().to_dict()
        return self

    def transform(self, X):
        X_copy = X.copy()
        
        # 处理二元编码
        for col in binary_features:
            if col in X_copy.columns:
                if col == 'Sunrise_Sunset':
                    # 特殊处理Day/Night
                    X_copy[col] = X_copy[col].map({'Day': 1, 'Night': 0})
                    # 处理可能的NaN值
                    X_copy[col] = X_copy[col].fillna(0)
                else:
                    # 处理True/False
                    X_copy[col] = X_copy[col].astype(int)
        
        # 处理独热编码
        if onehot_features[0] in X_copy.columns:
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
            overall_mean = np.mean(list(self.city_state_map.values())) if self.city_state_map else 0
            X_copy[target_feature] = X_copy[target_feature].map(
                lambda x: self.city_state_map.get(x, overall_mean)
            )
        
        return X_copy