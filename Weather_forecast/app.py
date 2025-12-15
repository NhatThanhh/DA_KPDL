import streamlit as st
import pandas as pd
from datetime import timedelta, datetime
from forecast_model import forecast_3_days, preprocess_meteo_data
import joblib
import plotly.graph_objects as go

# ============================
# CONFIG
# ============================
st.set_page_config(page_title="Weather Forecast", layout="wide")

# CSS for styling
st.markdown("""
<style>

.stApp {
    background: linear-gradient(180deg,  #4C88B2 0%, #3A6D9F 100%) !important;
    display: flex;
    justify-content: center;
    align-items: center;
    height: 100vh;  /* Đảm bảo chiều cao của trang là 100% của cửa sổ */
}
.appview-container, .main, .block-container {
    background: transparent !important;
}
            
#current-weather {
            display: flex;
            flex-direction: column;
            justify-content: center;
            align-items: center;
            text-align: center;
            height: 100%;  /* Đảm bảo chiều cao thẻ div đủ để căn giữa */
    }
.day-card {
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    background-color: rgba(240, 240, 240, 0.2);  /* Độ trong suốt của nền thẻ */
    padding: 0px;  /* Giảm padding để thẻ gọn hơn */
    margin: 0 auto;
    border-radius: 10px;  /* Giảm bo góc */
    text-align: center;
    box-shadow: 0 2px 5px rgba(0, 0, 0, 0.1);  /* Giảm độ mờ của bóng đổ */
    width: 100%;  /* Giảm chiều rộng để thẻ nhỏ gọn */
    margin-bottom: 8px;  /* Giảm khoảng cách giữa các thẻ */
    font-size: 25px;
}
       
# /* Styling for the weather cards */
.card {
    background: #ffffff10;
    padding: 14px;
    border-radius: 14px;
    text-align: center;
    backdrop-filter: blur(6px);
    border: 1px solid #ffffff30;
}

.card {
    display: inline-block;
    text-align: center;
    width: 120px;  /* Đặt độ rộng của mỗi thẻ */
    padding: 5px;
    margin-right: 10px;
    margin-bottom: 10px;
    background-color: rgba(240, 240, 240, 0.4);  /* Độ trong suốt của nền thẻ */
    border-radius: 10px;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.1);
    min-width: 120px;
    flex-shrink: 0;
    line-height: 1.2;  /* Giảm khoảng cách dòng giữa các phần tử */
}

.card p {
    margin: 0;  /* Loại bỏ margin mặc định giữa các thẻ p */
    padding: 0;  /* Loại bỏ padding mặc định giữa các thẻ p */
}

.card h2 {
    margin: 4px 0;  /* Điều chỉnh khoảng cách trên và dưới của các thẻ h2 */
    padding: 0;
}

.card h4 {
    margin: 4px 0;  /* Điều chỉnh khoảng cách trên và dưới của các thẻ h4 */
    padding: 0;
}
.dataframe {
    width: 100%;
    border-collapse: collapse;
}

.dataframe th, .dataframe td {
    border: 1px solid #ddd;
    padding: 8px;
    text-align: center;
}

.dataframe th {
    background-color: rgba(242, 242, 242, 0.7);  /* Nền tiêu đề có độ trong suốt */
    color: #333;
    font-weight: bold;
}
.dataframe tr{
    font-weight: bold;
                
}
.dataframe tr:nth-child(even) {
    background-color: rgba(249, 249, 249, 0.2);  /* Nền cho dòng chẵn có độ trong suốt */
    font-weight: bold;
}     
.stSelectbox > div > div {
    background-color: rgba(58, 109, 159, 0.8) !important;
}
</style>
""", unsafe_allow_html=True)

# Vị trí và tọa độ của các tỉnh thành
locations = {
    "Hồ Chí Minh": {"latitude": 10.8231, "longitude": 106.6297},
    "Hà Nội": {"latitude": 21.0285, "longitude": 105.8542},
    "Đà Nẵng": {"latitude": 16.0471, "longitude": 108.2068},
    "Cần Thơ": {"latitude": 10.0457, "longitude": 105.7469},
    "Hải Phòng": {"latitude": 20.8449, "longitude": 106.6881},
    "Bình Dương": {"latitude": 10.9810, "longitude": 106.6296},
    "An Giang": {"latitude": 10.4707, "longitude": 105.0890},
    "Bà Rịa-Vũng Tàu": {"latitude": 10.3558, "longitude": 107.1030},
    "Bắc Giang": {"latitude": 21.2765, "longitude": 106.1951},
    "Bắc Kạn": {"latitude": 22.1615, "longitude": 105.8397},
    "Bạc Liêu": {"latitude": 9.2921, "longitude": 105.7102},
    "Bến Tre": {"latitude": 10.2407, "longitude": 106.3840},
    "Bình Định": {"latitude": 13.7793, "longitude": 109.1904},
    "Bình Phước": {"latitude": 11.5585, "longitude": 106.9684},
    "Bình Thuận": {"latitude": 10.9399, "longitude": 108.1085},
    "Cao Bằng": {"latitude": 22.6628, "longitude": 106.2871},
    "Cần Thơ": {"latitude": 10.0457, "longitude": 105.7469},
    "Đắk Lắk": {"latitude": 12.7273, "longitude": 108.1370},
    "Đắk Nông": {"latitude": 12.2287, "longitude": 107.6997},
    "Điện Biên": {"latitude": 21.1043, "longitude": 103.0207},
    "Đồng Nai": {"latitude": 10.9813, "longitude": 106.8030},
    "Đồng Tháp": {"latitude": 10.3020, "longitude": 105.6333},
    "Gia Lai": {"latitude": 13.9980, "longitude": 108.0115},
    "Hà Giang": {"latitude": 22.1500, "longitude": 104.9800},
    "Hậu Giang": {"latitude": 9.7574, "longitude": 105.3850},
    "Hòa Bình": {"latitude": 20.7992, "longitude": 105.3378},
    "Hưng Yên": {"latitude": 20.9113, "longitude": 106.0449},
    "Khánh Hòa": {"latitude": 12.2380, "longitude": 109.1967},
    "Kiên Giang": {"latitude": 10.0142, "longitude": 104.2544},
    "Kon Tum": {"latitude": 14.4049, "longitude": 108.0082},
    "Lai Châu": {"latitude": 22.3628, "longitude": 103.8330},
    "Lâm Đồng": {"latitude": 11.9420, "longitude": 108.4599},
    "Lào Cai": {"latitude": 22.4708, "longitude": 103.9573},
    "Long An": {"latitude": 10.5512, "longitude": 106.4435},
    "Nam Định": {"latitude": 20.4144, "longitude": 106.1643},
    "Nghệ An": {"latitude": 19.2657, "longitude": 105.6869},
    "Ninh Bình": {"latitude": 20.2580, "longitude": 105.9748},
    "Ninh Thuận": {"latitude": 11.5970, "longitude": 108.9320},
    "Phú Thọ": {"latitude": 21.3511, "longitude": 105.2135},
    "Phú Yên": {"latitude": 13.0890, "longitude": 109.3074},
    "Quảng Bình": {"latitude": 17.4834, "longitude": 106.5992},
    "Quảng Nam": {"latitude": 15.5800, "longitude": 108.2291},
    "Quảng Ngãi": {"latitude": 15.1383, "longitude": 108.7983},
    "Quảng Ninh": {"latitude": 20.9606, "longitude": 107.2840},
    "Sóc Trăng": {"latitude": 9.5960, "longitude": 105.9694},
    "Sơn La": {"latitude": 21.0324, "longitude": 103.9091},
    "Tây Ninh": {"latitude": 11.5589, "longitude": 106.1246},
    "Thái Bình": {"latitude": 20.4486, "longitude": 106.3457},
    "Thái Nguyên": {"latitude": 21.5959, "longitude": 105.8542},
    "Thanh Hóa": {"latitude": 19.8067, "longitude": 105.7707},
    "Tiền Giang": {"latitude": 10.4333, "longitude": 106.3441},
    "Trà Vinh": {"latitude": 9.9333, "longitude": 106.3364},
    "Tuyên Quang": {"latitude": 21.8200, "longitude": 105.2324},
    "Vĩnh Long": {"latitude": 10.2535, "longitude": 105.9712},
    "Vĩnh Phúc": {"latitude": 21.3083, "longitude": 105.5519},
    "Yên Bái": {"latitude": 21.7235, "longitude": 104.9475},
}



# Dropdown để chọn thành phố
city = st.selectbox("", list(locations.keys()))

# Lấy vĩ độ và kinh độ tương ứng
latitude = locations[city]["latitude"]
longitude = locations[city]["longitude"]

# ============================
# CACHED LOADERS
# ============================
@st.cache_data
def load_and_process_data(latitude, longitude):
    df_raw, df_scaled, last_time = preprocess_meteo_data(latitude, longitude)  # Truyền latitude, longitude vào
    last_time = df_raw["date"].iloc[-1]  # Sử dụng giá trị thời gian cuối cùng từ df_raw
    return df_raw, df_scaled, last_time

@st.cache_data
def load_forecast(df_scaled, last_time):
    """Load the weather forecast for the next 7 days."""
    return forecast_3_days(df_scaled, last_time)

# ============================
# LOAD DATA
# ============================
df_raw, df_scaled, last_time = load_and_process_data(latitude, longitude)
forecast_df = load_forecast(df_scaled, last_time)

# ============================
# PREP DATA
# ============================
forecast_df["date"] = forecast_df["datetime"].dt.date
forecast_df["hour"] = forecast_df["datetime"].dt.strftime("%H:%M")
days = sorted(forecast_df["date"].unique())

# Lưu ngày đã chọn trong session state
if "selected_day" not in st.session_state:
    st.session_state.selected_day = days[0]

# ============================
# ICON FUNCTION
# ============================
def get_icon(prob):
    """Trả về biểu tượng thời tiết dựa trên xác suất mưa."""
    if prob < 0.1:
        return "☀️"
    elif prob < 0.3:
        return "🌤️"
    elif prob < 0.5:
        return "⛅"
    elif prob < 0.9:
        return "🌧️"
    else:
        return "⛈️"

# ============================
# HEADER — CURRENT WEATHER
# ============================
# ============================
# ============================
# Lấy giờ và ngày hiện tại
# ============================
current_time = datetime.now()  # Lấy thời gian hiện tại
current_date = current_time.strftime("%Y-%m-%d")  # Định dạng ngày theo định dạng "YYYY-MM-DD"
current_hour = current_time.strftime("%H")  # Định dạng giờ theo định dạng "HH"

# ============================
# Lọc dữ liệu dự báo theo ngày và giờ hiện tại
# ============================
selected = st.session_state.selected_day  # Ngày đã chọn
today_df = forecast_df[forecast_df["date"] == selected].reset_index(drop=True)

# Lọc dữ liệu theo giờ hiện tại (chỉ xét giờ, bỏ qua phút và giây)
current_hour_data = today_df[today_df["hour"].str[:2] == current_hour].reset_index(drop=True)

# Kiểm tra nếu có dữ liệu cho giờ hiện tại
if not current_hour_data.empty:
    current_temp = round(current_hour_data.loc[0]["temperature"])  # Làm tròn nhiệt độ thành số nguyên
    rain_prob_now = current_hour_data.loc[0, "rain_prob"]
    wind_speed_now = round(current_hour_data.loc[0, "wind"], 2) # Làm tròn gió thành số nguyên
    humidity_now = round(current_hour_data.loc[0, "humidity"])  # Làm tròn độ ẩm thành số nguyên
    pressure_now = round(current_hour_data.loc[0, "pressure"])  # Làm tròn áp suất thành số nguyên
    icon_now = get_icon(rain_prob_now)
else:
    current_temp = None
    rain_prob_now = None
    wind_speed_now = None
    humidity_now = None
    pressure_now = None
    icon_now = None

# ============================
# Hàm lấy icon phù hợp với các chỉ số
# ============================
def get_weather_icon(value, value_type="temperature"):
    """Trả về icon phù hợp với từng chỉ số."""
    if value_type == "temperature":
        # Nếu nhiệt độ lớn hơn 30°C, biểu tượng mặt trời, nhỏ hơn 0°C thì bông tuyết
        if value > 30:
            return "🌞"  # Nhiệt độ cao, mặt trời
        elif value < 0:
            return "❄️"  # Nhiệt độ thấp, bông tuyết
        else:
            return "🌤️"  # Nhiệt độ bình thường, mặt trời nhẹ

    elif value_type == "rain_prob":
        if value >= 80:
            return "⛈️"  # Mưa lớn
        elif value >= 40:
            return "🌧️"  # Mưa vừa
        else:
            return "🌦️"  # Mưa nhỏ hoặc không mưa

    elif value_type == "wind":
        return "💨"  # Biểu tượng gió

    elif value_type == "humidity":
        return "💧"  # Biểu tượng độ ẩm

    elif value_type == "pressure":
        return "🌀"  # Biểu tượng áp suất

    return "🌍"  # Mặc định nếu không xác định được
# ============================
# Hiển thị thông tin thời tiết theo giờ hiện tại
# ============================
if current_temp is not None:
    # Lấy các icon cho từng chỉ số
    temp_icon = get_weather_icon(current_temp, "temperature")
    rain_icon = get_weather_icon(rain_prob_now, "rain_prob")
    wind_icon = get_weather_icon(wind_speed_now, "wind")
    humidity_icon = get_weather_icon(humidity_now, "humidity")
    pressure_icon = get_weather_icon(pressure_now, "pressure")
    
    st.markdown(f"""
    <div style="display: flex; flex-direction: column; align-items: center; text-align: center;">
        <h1 style="font-size: 80px; margin-bottom:-10px;"> {temp_icon}{current_temp}°C</h1>
        <p style="font-size:18px;"> {wind_icon} Gió: {wind_speed_now} km/h </p>
        <p style="font-size:18px;"> {humidity_icon} Độ ẩm: {humidity_now}% </p>
        <p style="font-size:18px;">  {pressure_icon} Áp suất: {pressure_now} hPa </p>
        <p style="font-size:18px;"> {rain_icon} Khả năng có mưa: {rain_prob_now * 100:.1f}% </p>
    </div>
    """, unsafe_allow_html=True)
else:
    st.write("Không có dữ liệu thời tiết cho giờ hiện tại.")

st.markdown("---")

st.markdown("""
    <div style="text-align: center; font-size: 30px; font-weight: bold;">
        DỰ BÁO THỜI TIẾT 3 NGÀY TỚI
    </div>
""", unsafe_allow_html=True)

cols = st.columns(3)

for i, day in enumerate(days):
    day_df = forecast_df[forecast_df["date"] == day]
    
    # Tính nhiệt độ cao nhất và thấp nhất trong ngày
    max_temp = round(day_df["temperature"].max(), 1)  # Nhiệt độ cao nhất
    min_temp = round(day_df["temperature"].min(), 1)  # Nhiệt độ thấp nhất
    
    # Tính xác suất mưa trung bình cho ngày đó
    avg_rain = round(day_df["rain_prob"].mean() * 100, 1)
    icon = get_icon(day_df["rain_prob"].mean())

    with cols[i]:
        # Cập nhật phần hiển thị với căn giữa
        st.markdown(f"""
        <div class="day-card">
            <p style="margin-left: 15px; font-size: 60px">{icon}</p>
            <p style = "font-weight: bold">{day}</p>
            <p class="temperature">Nhiệt độ cao nhất: {max_temp}°C</p>
            <p class="temperature">Nhiệt độ thấp nhất: {min_temp}°C</p>
            <p style="opacity:0.7;">🌧 {avg_rain}%</p>
        </div>
        """, unsafe_allow_html=True)
        
        if st.button(f"Xem", key=f"btn_{i}"):
            st.session_state.selected_day = day
            st.rerun()

st.markdown("---")




# ============================
# HOURLY DETAILS
# ============================
st.markdown(f"""
    <div style="text-align: center; font-size: 30px; font-weight: bold;">
        DỰ BÁO THỜI TIẾT NGÀY {selected}
    </div>
""", unsafe_allow_html=True)

# Tạo phần cuộn ngang cho giờ
st.markdown('<div class="scrollable-container">', unsafe_allow_html=True)

# Dòng đầu tiên chứa 12 cột
hour_cols_1 = st.columns(12)
first_12_1 = today_df.head(12)

for i, row in first_12_1.iterrows():
    with hour_cols_1[i]:
        st.markdown(f"""
        <div class="card">
            <p><b>{row['hour']}</b></p>
            <h4 style="margin-left: 25px;">{get_icon(row['rain_prob'])}</h4>
            <p style="margin:2px 0;"><b>{round(row['temperature'])}°C</b></p>
            <p style="opacity:0.7;">🌧 {int(row['rain_prob']*100)}%</p>
        </div>
        """, unsafe_allow_html=True)

# Dòng thứ hai chứa 12 cột tiếp theo
hour_cols_2 = st.columns(12)
first_12_2 = today_df[12:24]

for i, row in first_12_2.iterrows():
    with hour_cols_2[i % 12]:
        st.markdown(f"""
        <div class="card">
            <p><b>{row['hour']}</b></p>
            <h4 style="margin-left: 25px; ">{get_icon(row['rain_prob'])}</h4>
            <p style="margin:2px 0;"><b>{round(row['temperature'])}°C</b></p>
            <p style="opacity:0.7;">🌧 {int(row['rain_prob']*100)}%</p>
        </div>
        """, unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)  # Kết thúc div cuộn ngang

st.markdown("---")
# Biểu đồ nhiệt độ Hiển thị biểu đồ nhiệt độ trong suốt
st.markdown(f"""
    <div style="text-align: center; font-size: 30px; font-weight: bold;">
        BIỂU ĐỒ NHIỆT 24 GIỜ {selected}
    </div>
""", unsafe_allow_html=True)

# Tạo biểu đồ đường với Plotly
fig = go.Figure()

# Thêm đường cho nhiệt độ
fig.add_trace(go.Scatter(
    x=today_df["datetime"],  # Trục X là thời gian
    y=today_df["temperature"],  # Trục Y là nhiệt độ
    mode='lines+markers',  # Vẽ đường và thêm các điểm dữ liệu
    name='Temperature',
    line=dict(color='white', width=2),  # Đặt màu và độ dày của đường
    marker=dict(color='white', size=6)  # Đặt màu và kích thước của các điểm dữ liệu
))

# Thiết lập tiêu đề và nhãn trục
fig.update_layout(
    title="",
    xaxis_title="Thời gian",
    yaxis_title="Nhiệt độ (°C)",
    title_font=dict(size=16, color='white'),
    xaxis=dict(tickformat="%H:%M", tickangle=45, tickfont=dict(size=10, color='white')),
    yaxis=dict(tickfont=dict(size=12, color='white')),
    plot_bgcolor='rgba(0,0,0,0)',  # Nền trong suốt
    paper_bgcolor='rgba(0,0,0,0)',  # Nền toàn bộ biểu đồ trong suốt
    font=dict(color='white'),
)

# Hiển thị biểu đồ trong Streamlit
st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# Loại bỏ cột 'date' và 'hour'
today_df = today_df.drop(columns=['date', 'hour'])

# Đưa cột 'datetime' lên đầu bảng
cols = ['datetime'] + [col for col in today_df.columns if col != 'datetime']
today_df = today_df[cols]

today_df = today_df.rename(columns={
    'datetime': 'Thời gian',
    'temperature': 'Nhiệt độ (°C)',
    'humidity': 'Độ ẩm (%)',
    'pressure': 'Áp suất (kPa)',
    'wind': 'Gió (m/s)',
    'dewPoint': 'Điểm sương (°C)',
    'rainfall': 'Trạng thái mưa',
    'rain_prob': 'Xác suất mưa (%)',
})

# Làm tròn các giá trị số trong DataFrame đến 2 chữ số thập phân
numeric_columns = ['Nhiệt độ (°C)', 'Độ ẩm (%)', 'Áp suất (kPa)', 'Gió (m/s)', 'Điểm sương (°C)', 'Trạng thái mưa', 'Xác suất mưa (%)']
today_df[numeric_columns] = today_df[numeric_columns].round(2)

# Chuyển đổi bảng DataFrame thành HTML
html_table = today_df.to_html(index=False)

# Hiển thị bảng với CSS đã áp dụng
st.markdown(html_table, unsafe_allow_html=True)
