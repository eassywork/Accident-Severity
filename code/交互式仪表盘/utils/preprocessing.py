# utils/preprocessing.py
import pandas as pd
import numpy as np

# 定义全局的wind_mapping（与model.py中一致）
wind_mapping = {
    'SW': 'Southwest', 'N': 'North', 'SE': 'Southeast', 'CALM': 'CALM',
    'ESE': 'East', 'E': 'East', 'NNE': 'North', 'SSE': 'South', 
    'S': 'South', 'WSW': 'West', 'NNW': 'North', 'NW': 'Northwest',
    'ENE': 'East', 'SSW': 'South', 'VAR': 'VAR', 'W': 'West',
    'NE': 'Northeast', 'WNW': 'West', 'CLAM': 'CLAM', 'VAR': 'VAR'
}

def preprocess_new_data(df, encoder, scaler):
    """预处理新数据以匹配训练数据格式"""
    df_copy = df.copy()
    
    # 应用与训练时完全相同的预处理步骤
    df_copy['Is_Weekend'] = df_copy['Weekday_Number'].apply(lambda x: 1 if x in [5, 6] else 0)
    df_copy['Is_Rush_Hour'] = df_copy['Hour'].apply(lambda x: 1 if (7 <= x <= 9) or (16 <= x <= 19) else 0)
    df_copy['Start_Time'] = pd.to_datetime(df_copy['Start_Time'])
    df_copy['End_Time'] = pd.to_datetime(df_copy['End_Time'])
    df_copy['Duration_Minutes'] = (df_copy['End_Time'] - df_copy['Start_Time']).dt.total_seconds() / 60
    df_copy['City_State'] = df_copy['City'] + ', ' + df_copy['State']
    
    # 删除列（与训练时一致）
    deletecol = ['Start_Time','End_Time','Turning_Loop','Street','County','Timezone','City','State','Weekday_Name']
    df_copy = df_copy.drop([col for col in deletecol if col in df_copy.columns], axis=1)
    
    # 应用相同的特征工程
    if 'Wind_Direction' in df_copy.columns:
        df_copy['Wind_Direction'] = df_copy['Wind_Direction'].map(wind_mapping)
    
    # 天气分类（与训练时完全一致）
    if 'Weather_Condition' in df_copy.columns:
        df_copy['Weather_Category'] = np.where(
            df_copy['Weather_Condition'].str.contains('Tornado|Squalls|N/A Precipitation|Showers in the Vicinity', case=False, na=False),
            'SpecialWeather',
            np.where(
                df_copy['Weather_Condition'].str.contains('T-Storm|Thunder', case=False, na=False),
                'Thunder',
                np.where(
                    df_copy['Weather_Condition'].str.contains('Dust|Sand', case=False, na=False),
                    'Dust',
                    np.where(
                        df_copy['Weather_Condition'].str.contains('Freezing|Wintry Mix', case=False, na=False),
                        'FreezingRain',
                        np.where(
                           df_copy['Weather_Condition'].str.contains('Rain|Shower|Drizzle', case=False, na=False),
                            'Rain',
                            np.where(
                                df_copy['Weather_Condition'].str.contains('Snow|Sleet', case=False, na=False),
                                'Snow',
                                np.where(
                                    df_copy['Weather_Condition'].str.contains('Fog|Haze|Smoke|Mist', case=False, na=False),
                                    'Fog',
                                    np.where(
                                        df_copy['Weather_Condition'].str.contains('Cloudy', case=False, na=False),
                                        'Cloudy',
                                        np.where(
                                            df_copy['Weather_Condition'].str.contains('Fair|Clear', case=False, na=False),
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
        df_copy = df_copy.drop('Weather_Condition', axis=1)
    
    # 删除不需要的列
    cols_to_drop = ['Wind_Chill(F)', 'Year']
    df_copy = df_copy.drop([col for col in cols_to_drop if col in df_copy.columns], axis=1)
    
    # 特征缩放
    features_to_scale = ['Start_Lat','Start_Lng','Distance(mi)', 'Temperature(F)', 'Humidity(%)', 'Pressure(in)', 
                        'Visibility(mi)', 'Wind_Speed(mph)', 'Precipitation(in)','Month','Hour','Weekday_Number','Duration_Minutes']
    
    # 只缩放存在的特征
    existing_features = [f for f in features_to_scale if f in df_copy.columns]
    if existing_features:
        df_scaled = scaler.transform(df_copy[existing_features])
        df_copy[existing_features] = pd.DataFrame(df_scaled, columns=existing_features, index=df_copy.index)
    
    # 特征编码
    df_copy = encoder.transform(df_copy)
    
    return df_copy