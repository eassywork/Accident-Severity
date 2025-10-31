import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

# 读取数据
file_path = "../data/US_Accidents.csv"
df = pd.read_csv( file_path)

# 数据预处理
df['Date'] = pd.to_datetime(df['Year'].astype(str) + '-' + df['Month'].astype(str) + '-01')
monthly_accidents = df.groupby(['Year', 'Month', 'Date']).size().reset_index(name='Accident_Count')

# 创建连续的时间序列
monthly_accidents = monthly_accidents.sort_values('Date')
monthly_accidents['Time_Index'] = range(1, len(monthly_accidents) + 1)

# 创建月份名称
month_names = {
    1: 'Jan', 2: 'Feb', 3: 'Mar', 4: 'Apr', 5: 'May', 6: 'Jun',
    7: 'Jul', 8: 'Aug', 9: 'Sep', 10: 'Oct', 11: 'Nov', 12: 'Dec'
}
monthly_accidents['Month_Name'] = monthly_accidents['Month'].map(month_names)
monthly_accidents['Year_Month'] = monthly_accidents['Year'].astype(str) + '-' + monthly_accidents['Month_Name']

# 计算移动平均线（3个月）
monthly_accidents['Moving_Avg_3M'] = monthly_accidents['Accident_Count'].rolling(window=3, min_periods=1).mean()

# 创建基础图表
fig = go.Figure()

# 添加主线条
fig.add_trace(go.Scatter(
    x=monthly_accidents['Time_Index'],
    y=monthly_accidents['Accident_Count'],
    mode='lines',
    name='事故数量',
    line=dict(color='blue', width=3),
    hovertemplate='<b>%{text}</b><br>事故数量: %{y:,}<extra></extra>',
    text=monthly_accidents['Year_Month']
))

# 添加移动平均线
fig.add_trace(go.Scatter(
    x=monthly_accidents['Time_Index'],
    y=monthly_accidents['Moving_Avg_3M'],
    mode='lines',
    name='3个月移动平均',
    line=dict(color='red', width=2, dash='dash'),
    hovertemplate='<b>%{text}</b><br>移动平均: %{y:,.1f}<extra></extra>',
    text=monthly_accidents['Year_Month']
))

# 创建动画帧
frames = []
for i in range(1, len(monthly_accidents) + 1):
    frames.append(go.Frame(
        data=[
            go.Scatter(
                x=monthly_accidents['Time_Index'][:i],
                y=monthly_accidents['Accident_Count'][:i],
                mode='lines+markers',
                marker=dict(size=10, color='blue'),
                line=dict(color='blue', width=3)
            ),
            go.Scatter(
                x=monthly_accidents['Time_Index'][:i],
                y=monthly_accidents['Moving_Avg_3M'][:i],
                mode='lines',
                line=dict(color='red', width=2, dash='dash')
            )
        ],
        name=f"frame_{i}"
    ))

fig.frames = frames

# 添加动画控件
fig.update_layout(
    updatemenus=[dict(
        type="buttons",
        buttons=[dict(label="播放",
                     method="animate",
                     args=[None, {"frame": {"duration": 800, "redraw": True},
                                 "fromcurrent": True, "transition": {"duration": 300}}])]
    )],
    title='📊 美国交通事故数量连续时间变化趋势 (2021-2022)',
    xaxis_title='时间',
    yaxis_title='事故数量',
    hovermode='x unified',
    showlegend=True,
    font=dict(size=12, family="Arial"),
    plot_bgcolor='rgba(240,240,240,0.8)',
    paper_bgcolor='white',
    height=600
)

# 设置x轴刻度
fig.update_xaxes(
    tickvals=monthly_accidents['Time_Index'],
    ticktext=monthly_accidents['Year_Month'],
    tickangle=45
)

# 显示图表
fig.show()

# 保存为HTML文件
html_filename = "时间滑块动画.html"
fig.write_html(html_filename)
print(f"时间滑块动画已保存为: {html_filename}")

# 打印详细统计信息
print("\n📈 详细统计摘要:")
print("=" * 40)
print(f"总时间段: {len(monthly_accidents)} 个月")
print(f"总事故数: {monthly_accidents['Accident_Count'].sum():,.0f}")
print(f"月平均事故数: {monthly_accidents['Accident_Count'].mean():,.0f}")
print(f"月事故数标准差: {monthly_accidents['Accident_Count']}")