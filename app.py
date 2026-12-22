
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Wi-Fi Network Simulator",
    page_icon="📡",
    layout="wide"
)

st.title("Wi-Fi Network Planning Simulator")

st.write(
    "Model wireless signal coverage and explore "
    "different router configurations."
)

# ==========================================
# SIDEBAR SETTINGS
# ==========================================

st.sidebar.header("Building Settings")

room_width = st.sidebar.slider(
    "Building width (meters)", 5, 50, 20
)

room_height = st.sidebar.slider(
    "Building height (meters)", 5, 40, 15
)

st.sidebar.header("Wireless Settings")

frequency = st.sidebar.selectbox(
    "Frequency",
    [2400, 5000],
    format_func=lambda x: f"{x / 1000:.1f} GHz"
)

transmit_power = st.sidebar.slider(
    "Router transmit power (dBm)",
    5, 30, 20
)

path_loss_exponent = st.sidebar.slider(
    "Path-loss exponent",
    2.0, 4.0, 3.5, 0.1
)

threshold = st.sidebar.slider(
    "Coverage threshold (dBm)",
    -90, -40, -70
)

# ==========================================
# ROUTER SETTINGS
# ==========================================

st.sidebar.header("Router Configuration")

router_count = st.sidebar.slider(
    "Number of routers",
    1, 3, 2
)

router_positions = []

for i in range(router_count):

    st.sidebar.subheader(f"Router {i + 1}")

    col1, col2 = st.sidebar.columns(2)

    with col1:
        rx = st.number_input(
            f"X position {i + 1}",
            min_value=0.0,
            max_value=float(room_width),
            value=float(room_width * (i + 1) / (router_count + 1)),
            key=f"router_x_{i}"
        )

    with col2:
        ry = st.number_input(
            f"Y position {i + 1}",
            min_value=0.0,
            max_value=float(room_height),
            value=float(room_height / 2),
            key=f"router_y_{i}"
        )

    router_positions.append((rx, ry))

# ==========================================
# SIGNAL CALCULATION
# ==========================================

x = np.linspace(0, room_width, 200)
y = np.linspace(0, room_height, 150)

X, Y = np.meshgrid(x, y)

reference_loss = (
    20 * np.log10(frequency) - 27.55
)

router_signals = []

for rx, ry in router_positions:

    distance = np.sqrt(
        (X - rx) ** 2 +
        (Y - ry) ** 2
    )

    distance = np.maximum(distance, 1)

    path_loss = (
        reference_loss
        + 10 * path_loss_exponent
        * np.log10(distance)
    )

    received_power = transmit_power - path_loss

    router_signals.append(received_power)

# Strongest available router signal
combined_signal = np.maximum.reduce(router_signals)

coverage = np.mean(
    combined_signal >= threshold
) * 100

# ==========================================
# RESULTS
# ==========================================

st.header("Simulation Results")

col1, col2, col3 = st.columns(3)

col1.metric("Coverage", f"{coverage:.2f}%")

col2.metric(
    "Uncovered Area",
    f"{100 - coverage:.2f}%"
)

col3.metric(
    "Number of Routers",
    router_count
)

# ==========================================
# FLOOR PLAN VISUALIZATION
# ==========================================

st.header("Signal Strength Floor Plan")

fig, ax = plt.subplots(figsize=(11, 7))

heatmap = ax.imshow(
    combined_signal,
    extent=[
        0, room_width,
        0, room_height
    ],
    origin="lower",
    cmap="RdYlGn",
    vmin=-90,
    vmax=-30,
    aspect="equal"
)

ax.contour(
    X, Y,
    combined_signal,
    levels=[threshold],
    colors="black",
    linewidths=1.5
)

for i, (rx, ry) in enumerate(router_positions):

    ax.scatter(
        rx, ry,
        marker="^",
        s=180,
        color="blue",
        edgecolors="white",
        label=f"Router {i + 1}",
        zorder=5
    )

ax.set_xlim(0, room_width)
ax.set_ylim(0, room_height)

ax.set_xlabel("Width (meters)")
ax.set_ylabel("Height (meters)")
ax.set_title("Predicted Wi-Fi Signal Strength")

ax.legend(loc="upper right")

colorbar = fig.colorbar(
    heatmap,
    ax=ax,
    pad=0.04
)

colorbar.set_label("Received Signal Strength (dBm)")

st.pyplot(fig)

plt.close(fig)

st.caption(
    "Initial prototype: this version models free-space "
    "indoor propagation without walls or interference."
)
