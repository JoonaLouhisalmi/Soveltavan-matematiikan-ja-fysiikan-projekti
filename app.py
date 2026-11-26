import numpy as np
import pandas as pd
import streamlit as st
from scipy.signal import butter, filtfilt
import folium
from streamlit_folium import st_folium


# Alipäästösuodatin
def butter_lowpass_filter(data, cutoff, fs, nyq, order):
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype="low", analog=False)
    y = filtfilt(b, a, data)
    return y


url = "https://raw.githubusercontent.com/JoonaLouhisalmi/Soveltavan-matematiikan-ja-fysiikan-projekti/main/data/"

df = pd.read_csv(url + "Linear%20Accelerometer.csv")
df_loc = pd.read_csv(url + "Location.csv")

# Oman mittauksen rajaus: GPS-sijainti hyppeli ensimmäisten sekuntien aikana.
# Käytetään samaa aikaväliä sekä matkalle että askelmäärälle.
df_loc = df_loc[df_loc["Time (s)"] >= 7].sort_values("Time (s)")
alkuaika = df_loc["Time (s)"].min()
loppuaika = df_loc["Time (s)"].max()
df = df[df["Time (s)"].between(alkuaika, loppuaika)].copy()


# Suodatetaan valittu kiihtyvyyskomponentti.
t = df["Time (s)"]
s = df["Y (m/s^2)"]

T = np.max(t) - np.min(t)
n = len(t)
f_s = n / T
nyq = f_s / 2
order = 3
cutoff = 1 / 0.4

df["acc_filt"] = butter_lowpass_filter(s, cutoff, f_s, nyq, order)


# Yksi askeljakso ylittää nollan kahdesti.
nollat_ylitykset = 0

for i in range(n - 1):
    if df["acc_filt"].iloc[i] / df["acc_filt"].iloc[i + 1] < 0:
        nollat_ylitykset = nollat_ylitykset + 1

askeleet_suodatus = int(nollat_ylitykset / 2)


# Koko mittauksen Fourier-muunnos ja tehospektri.
N = len(s)
time_interval = np.max(t) - np.min(t)
dt = time_interval / (N - 1)

fourier = np.fft.fft(s, N)
psd = fourier * np.conj(fourier) / N
freq = np.fft.fftfreq(N, dt)
L = np.arange(1, np.floor(N / 2), dtype=int)

# Askelmäärä = mittausaika kertaa hallitseva taajuus.
f_max = freq[L][psd[L].real == np.max(psd[L].real)]
askeleet_fourier = time_interval * f_max

# Tehospektritiheys.
spektri = pd.DataFrame({
    "Taajuus (Hz)": freq[L],
    "Tehospektritiheys ((m/s²)²/Hz)": 2 * dt * psd[L].real
})


# Peräkkäisten GPS-pisteiden etäisyys Haversinen kaavalla.
R = 6371000
lat = np.radians(df_loc["Latitude (°)"])
lon = np.radians(df_loc["Longitude (°)"])

lat_prev = lat.shift(1)
lon_prev = lon.shift(1)

dlat = lat - lat_prev
dlon = lon - lon_prev
a = (
    np.sin(dlat / 2) ** 2
    + np.cos(lat_prev) * np.cos(lat) * np.sin(dlon / 2) ** 2
)
c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

distance = R * c
df_loc["total_distance"] = np.cumsum(distance)
matka_m = df_loc["total_distance"].max()

# Tunnusluvut samalta mittausjaksolta.
keskinopeus = df_loc["Velocity (m/s)"].mean()
askelpituus_cm = matka_m / askeleet_suodatus * 100


# Tulokset ja kuvaajat Streamlitissä.
st.title("Päivän liikunta")

st.write("Askelmäärä suodatetusta kiihtyvyydestä:", askeleet_suodatus)
st.write("Askelmäärä Fourier-analyysillä:", round(askeleet_fourier[0]))
st.write("Keskinopeus:", round(keskinopeus, 2), "m/s")
st.write("Kuljettu matka:", round(matka_m), "m")
st.write("Keskimääräinen askelpituus:", round(askelpituus_cm, 1), "cm")

st.subheader("Suodatettu Y-kiihtyvyys")
st.write("Valitsin Y-komponentin, koska askelten huiput erottuivat siinä selkeimmin.")
st.line_chart(
    df,
    x="Time (s)",
    y="acc_filt",
    x_label="Aika (s)",
    y_label="Kiihtyvyys (m/s²)"
)

st.subheader("Y-komponentin tehospektritiheys")
st.line_chart(
    spektri[spektri["Taajuus (Hz)"] <= 10],
    x="Taajuus (Hz)",
    y="Tehospektritiheys ((m/s²)²/Hz)"
)
st.write(
    "Fourier-arvio käyttää koko mittaukselle yhtä hallitsevaa taajuutta. "
    "Mittauksessa askelrytmi vaihtui, mikä selittää menetelmien välistä eroa."
)

# Kartan keskitys ja reitin piirto.
st.subheader("Reitti kartalla")

start_lat = df_loc["Latitude (°)"].mean()
start_long = df_loc["Longitude (°)"].mean()

kartta = folium.Map(location=[start_lat, start_long], zoom_start=14)
folium.PolyLine(
    df_loc[["Latitude (°)", "Longitude (°)"]],
    color="blue",
    weight=3.5,
    opacity=1
).add_to(kartta)

st_folium(kartta, width=900, height=650)