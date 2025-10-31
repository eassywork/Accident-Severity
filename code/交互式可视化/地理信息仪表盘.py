import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from branca.colormap import LinearColormap
import folium
import requests
from io import StringIO

# 1. 定义美国州全称与两字母简称的完整映射表（覆盖所有美国州/地区）
STATE_FULL_TO_ABBR = {
    'ALABAMA': 'AL', 'ALASKA': 'AK', 'ARIZONA': 'AZ', 'ARKANSAS': 'AR', 'CALIFORNIA': 'CA',
    'COLORADO': 'CO', 'CONNECTICUT': 'CT', 'DELAWARE': 'DE', 'FLORIDA': 'FL', 'GEORGIA': 'GA',
    'HAWAII': 'HI', 'IDAHO': 'ID', 'ILLINOIS': 'IL', 'INDIANA': 'IN', 'IOWA': 'IA',
    'KANSAS': 'KS', 'KENTUCKY': 'KY', 'LOUISIANA': 'LA', 'MAINE': 'ME', 'MARYLAND': 'MD',
    'MASSACHUSETTS': 'MA', 'MICHIGAN': 'MI', 'MINNESOTA': 'MN', 'MISSISSIPPI': 'MS', 'MISSOURI': 'MO',
    'MONTANA': 'MT', 'NEBRASKA': 'NE', 'NEVADA': 'NV', 'NEW HAMPSHIRE': 'NH', 'NEW JERSEY': 'NJ',
    'NEW MEXICO': 'NM', 'NEW YORK': 'NY', 'NORTH CAROLINA': 'NC', 'NORTH DAKOTA': 'ND', 'OHIO': 'OH',
    'OKLAHOMA': 'OK', 'OREGON': 'OR', 'PENNSYLVANIA': 'PA', 'RHODE ISLAND': 'RI', 'SOUTH CAROLINA': 'SC',
    'SOUTH DAKOTA': 'SD', 'TENNESSEE': 'TN', 'TEXAS': 'TX', 'UTAH': 'UT', 'VERMONT': 'VT',
    'VIRGINIA': 'VA', 'WASHINGTON': 'WA', 'WEST VIRGINIA': 'WV', 'WISCONSIN': 'WI', 'WYOMING': 'WY',
    'PUERTO RICO': 'PR', 'DISTRICT OF COLUMBIA': 'DC', 'GUAM': 'GU', 'NORTHERN MARIANA ISLANDS': 'MP',
    'AMERICAN SAMOA': 'AS', 'U.S. VIRGIN ISLANDS': 'VI'
}

# 2. 获取外部美国城市地理数据（包含城市、州和准确坐标，并统一State为两字母简称）
def get_us_cities_geodata():
    """获取包含城市、州（两字母简称）和准确坐标的美国城市地理数据"""
    url = "https://raw.githubusercontent.com/plotly/datasets/master/us-cities-top-1k.csv"
    
    try:
        response = requests.get(url)
        response.raise_for_status()  # 检查请求是否成功
        cities_df = pd.read_csv(StringIO(response.text))
        
        # 核心步骤：统一State格式为大写两字母简称
        # 1. 先将原始State列转为大写（处理小写/混合大小写场景）
        cities_df['State'] = cities_df['State'].str.upper()
        # 2. 将州全称映射为两字母简称（若原始为全称），非全称则保留原值
        cities_df['State'] = cities_df['State'].map(STATE_FULL_TO_ABBR).fillna(cities_df['State'])
        
        # 重命名列以便后续合并
        cities_df = cities_df.rename(columns={
            'City': 'City',
            'State': 'State',
            'lat': 'City_Lat',
            'lon': 'City_Lng'
        })
        
        # 确保城市和州的组合唯一
        cities_df = cities_df.drop_duplicates(subset=['City', 'State'])
        
        return cities_df
    except Exception as e:
        print(f"获取城市地理数据失败，将使用原始数据中的坐标: {e}")
        return None

# 3. 主逻辑：数据读取、清洗、合并与地图生成
if __name__ == "__main__":
    # 获取外部城市地理数据（已统一State格式）
    us_cities = get_us_cities_geodata()

    # 读取事故数据
    try:
        file_path = "../data/US_Accidents.csv"
        df = pd.read_csv( file_path)
    except FileNotFoundError:
        raise FileNotFoundError("请确保'US_Accidents.csv'文件在当前运行目录下")

    # 数据清洗 - 移除缺失值，确保包含必要列
    required_columns = ['Start_Lat', 'Start_Lng', 'Start_Time', 'Severity', 'City', 'State']
    if not set(required_columns).issubset(df.columns):
        missing = [col for col in required_columns if col not in df.columns]
        raise ValueError(f"数据集中缺少必要的列: {missing}")
    df = df.dropna(subset=required_columns)

    # 统一事故数据的State格式（避免大小写不匹配）
    df['State'] = df['State'].str.upper()

    # 按城市和州分组统计（处理同名城市问题）
    city_stats = df.groupby(['City', 'State']).agg({
        'Severity': ['count', 'mean']  # 事故数量和平均严重程度
    }).reset_index()
    city_stats.columns = ['City', 'State', 'Accident_Count', 'Avg_Severity']

    # 合并外部城市地理数据（坐标准确性优先）
    if us_cities is not None:
        city_stats = pd.merge(
            city_stats, 
            us_cities[['City', 'State', 'City_Lat', 'City_Lng']],
            on=['City', 'State'],
            how='left'
        )
        
        # 处理未匹配到的城市（使用事故平均坐标作为 fallback）
        missing_coords = city_stats['City_Lat'].isna() | city_stats['City_Lng'].isna()
        if missing_coords.any():
            
            fallback_coords = df.groupby(['City', 'State']).agg({
                'Start_Lat': 'mean',
                'Start_Lng': 'mean'
            }).reset_index()
            fallback_coords = fallback_coords.rename(columns={
                'Start_Lat': 'City_Lat',
                'Start_Lng': 'City_Lng'
            })
            
            # 填充缺失坐标
            city_stats = city_stats.drop(columns=['City_Lat', 'City_Lng'])
            city_stats = pd.merge(city_stats, fallback_coords, on=['City', 'State'], how='left')
    else:
        # 无外部数据时，直接使用事故平均坐标
        coords = df.groupby(['City', 'State']).agg({
            'Start_Lat': 'mean',
            'Start_Lng': 'mean'
        }).reset_index()
        coords = coords.rename(columns={
            'Start_Lat': 'City_Lat',
            'Start_Lng': 'City_Lng'
        })
        city_stats = pd.merge(city_stats, coords, on=['City', 'State'], how='left')

    # 移除仍缺少坐标的记录
    city_stats = city_stats.dropna(subset=['City_Lat', 'City_Lng'])

    # 创建地理数据框
    geometry = [Point(lon, lat) for lon, lat in zip(city_stats['City_Lng'], city_stats['City_Lat'])]
    gdf = gpd.GeoDataFrame(city_stats, geometry=geometry, crs="EPSG:4326")  # WGS84坐标

    # 地图基础参数
    center_lat, center_lon = 39.8283, -98.5795  # 美国地理中心
    min_lat, max_lat = 24.3963, 49.3843        # 美国南北边界
    min_lon, max_lon = -125.0, -66.9345        # 美国东西边界
    tile_url = 'https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png'
    tile_attr = '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'

    # 创建地图
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=4,
        tiles=tile_url,
        attr=tile_attr,
        max_zoom=16,
        min_lat=min_lat,
        max_lat=max_lat,
        min_lon=min_lon,
        max_lon=max_lon,
    )

    # 颜色映射（平均事故严重程度）
    colormap = LinearColormap(
        colors=['green', 'yellow', 'orange', 'red'],
        vmin=city_stats['Avg_Severity'].min(),
        vmax=city_stats['Avg_Severity'].max()
    )
    colormap.caption = '平均事故严重程度'
    colormap.add_to(m)

    # 点大小计算（按事故数量缩放）
    max_count = city_stats['Accident_Count'].max()
    size_scale = 30 / max_count  # 最大点半径为30

    # 添加城市标记
    for _, row in gdf.iterrows():
        radius = max(3, row['Accident_Count'] * size_scale)  # 最小半径3，避免过小不可见
        folium.CircleMarker(
            location=[row['City_Lat'], row['City_Lng']],
            radius=radius,
            color=colormap(row['Avg_Severity']),
            fill=True,
            fill_color=colormap(row['Avg_Severity']),
            fill_opacity=0.7,
            weight=1,
            popup=f"""
                城市: {row['City']}, {row['State']}<br>
                事故数量: {row['Accident_Count']}<br>
                平均严重程度: {row['Avg_Severity']:.2f}
            """
        ).add_to(m)

    # 添加点大小说明图例
    folium.map.Marker(
        [min_lat, max_lon], 
        icon=folium.DivIcon(
            html=f"""
            <div style="background-color: white; padding: 5px; border: 1px solid grey; border-radius: 3px;">
                <p><strong>点大小表示:</strong><br>
                城市事故数量<br>
                点越大，事故越多</p>
            </div>
            """
        )
    ).add_to(m)

    # 保存地图
    m.save("地理信息仪表盘.html")
    print("地图已保存为地理信息仪表盘.html")