
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from streamlit_drawable_canvas import st_canvas
from PIL import Image
from io import BytesIO

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Wi-Fi Network Simulator",
    page_icon="📡",
    layout="wide"
)

st.title("Wi-Fi Network Planning Simulator")
st.write("Drag routers or enter their coordinates manually.")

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
    "Router transmit power (dBm)", 5, 30, 20
)

path_loss_exponent = st.sidebar.slider(
    "Path-loss exponent", 2.0, 4.0, 3.5, 0.1
)

threshold = st.sidebar.slider(
    "Coverage threshold (dBm)", -90, -40, -70
)

router_count = st.sidebar.slider(
    "Number of routers", 1, 3, 2
)

# ==========================================
# CANVAS DIMENSIONS
# ==========================================

max_width = 800
max_height = 600

scale = min(
    max_width / room_width,
    max_height / room_height
)

canvas_width = int(room_width * scale)
canvas_height = int(room_height * scale)

marker_size = 28
margin = marker_size / 2 + 2

# ==========================================
# SESSION STATE
# ==========================================

if "router_positions" not in st.session_state:
    st.session_state.router_positions = [
        (room_width / 3, room_height / 2),
        (2 * room_width / 3, room_height / 2),
        (room_width / 2, room_height / 2)
    ]

if "canvas_version" not in st.session_state:
    st.session_state.canvas_version = 0

positions = list(st.session_state.router_positions)

while len(positions) < router_count:
    positions.append((room_width / 2, room_height / 2))

positions = positions[:router_count]

positions = [
    (
        float(np.clip(rx, 0, room_width)),
        float(np.clip(ry, 0, room_height))
    )
    for rx, ry in positions
]

st.session_state.router_positions = positions

# ==========================================
# MANUAL COORDINATE CONTROLS
# ==========================================

st.sidebar.header("Manual Router Positions")

manual_positions = []

for i, (rx, ry) in enumerate(positions):

    st.sidebar.subheader(f"Router {i + 1}")

    x_key = f"manual_x_{i}_{room_width}_{room_height}_{st.session_state.canvas_version}"
    y_key = f"manual_y_{i}_{room_width}_{room_height}_{st.session_state.canvas_version}"

    # Initialize controls from the current router positions
    if x_key not in st.session_state:
        st.session_state[x_key] = rx

    if y_key not in st.session_state:
        st.session_state[y_key] = ry

    col1, col2 = st.sidebar.columns(2)

    with col1:
        new_x = st.number_input(
            "X (meters)",
            min_value=0.0,
            max_value=float(room_width),
            step=0.5,
            key=x_key
        )

    with col2:
        new_y = st.number_input(
            "Y (meters)",
            min_value=0.0,
            max_value=float(room_height),
            step=0.5,
            key=y_key
        )

    manual_positions.append((new_x, new_y))

# Apply manual changes
if any(
    np.linalg.norm(np.array(new) - np.array(old)) > 0.001
    for new, old in zip(manual_positions, positions)
):
    st.session_state.router_positions = manual_positions
    st.session_state.canvas_version += 1
    st.rerun()

positions = list(st.session_state.router_positions)

# ==========================================
# SIGNAL CALCULATION
# ==========================================

x = np.linspace(0, room_width, 200)
y = np.linspace(0, room_height, 150)

X, Y = np.meshgrid(x, y)

reference_loss = 20 * np.log10(frequency) - 27.55

router_signals = []

for rx, ry in positions:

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

combined_signal = np.maximum.reduce(router_signals)

coverage = np.mean(
    combined_signal >= threshold
) * 100

# ==========================================
# GENERATE HEATMAP IMAGE
# ==========================================

fig, ax = plt.subplots(
    figsize=(
        canvas_width / 100,
        canvas_height / 100
    ),
    dpi=100
)

fig.subplots_adjust(
    left=0,
    right=1,
    top=1,
    bottom=0
)

ax.imshow(
    combined_signal,
    extent=[0, room_width, 0, room_height],
    origin="lower",
    cmap="RdYlGn",
    vmin=-90,
    vmax=-30,
    aspect="auto"
)

ax.contour(
    X,
    Y,
    combined_signal,
    levels=[threshold],
    colors="black",
    linewidths=1.5
)

ax.add_patch(
    Rectangle(
        (0.05, 0.05),
        room_width - 0.1,
        room_height - 0.1,
        linewidth=2.5,
        edgecolor="black",
        facecolor="none",
        zorder=10
    )
)

ax.set_xlim(0, room_width)
ax.set_ylim(0, room_height)
ax.axis("off")

buffer = BytesIO()

fig.savefig(
    buffer,
    format="png",
    dpi=100,
    pad_inches=0
)

plt.close(fig)

buffer.seek(0)

background_image = Image.open(buffer).convert("RGB")

# ==========================================
# CREATE ROUTER OBJECTS
# ==========================================

router_objects = []

for rx, ry in positions:

    center_x = rx / room_width * canvas_width

    center_y = (
        room_height - ry
    ) / room_height * canvas_height

    center_x = np.clip(
        center_x,
        margin,
        canvas_width - margin
    )

    center_y = np.clip(
        center_y,
        margin,
        canvas_height - margin
    )

    router_objects.append({
        "type": "Rect",
        "left": center_x - marker_size / 2,
        "top": center_y - marker_size / 2,
        "width": marker_size,
        "height": marker_size,
        "fill": "#1565C0",
        "stroke": "#FFFFFF",
        "strokeWidth": 3,
        "hasControls": False,
        "lockScalingX": True,
        "lockScalingY": True,
        "lockRotation": True,
        "selectable": True,
        "evented": True
    })

initial_drawing = {
    "objects": router_objects
}

# ==========================================
# INTERACTIVE FLOOR PLAN
# ==========================================

st.header("Interactive Floor Plan")

st.write(
    "Select the edit toggle, click a blue router, "
    "and drag it to a new position."
)

canvas_result = st_canvas(
    fill_color="rgba(21, 101, 192, 0.8)",
    stroke_width=2,
    stroke_color="#FFFFFF",
    background_image=background_image,
    background_image_fit="stretch",
    update_streamlit=True,
    height=canvas_height,
    width=canvas_width,
    drawing_mode="freedraw",
    initial_drawing=initial_drawing,
    key=(
        f"router_canvas_{room_width}_"
        f"{room_height}_{router_count}_"
        f"{st.session_state.canvas_version}"
    )
)

# ==========================================
# READ DRAGGED ROUTER POSITIONS
# ==========================================

if canvas_result.json_data is not None:

    objects = canvas_result.json_data.get("objects", [])

    updated_positions = []

    for obj in objects:

        if obj.get("type", "").lower() != "rect":
            continue

        center_x = (
            obj["left"]
            + obj["width"] * obj.get("scaleX", 1) / 2
        )

        center_y = (
            obj["top"]
            + obj["height"] * obj.get("scaleY", 1) / 2
        )

        # Keep the entire router inside the building
        center_x = np.clip(
            center_x,
            margin,
            canvas_width - margin
        )

        center_y = np.clip(
            center_y,
            margin,
            canvas_height - margin
        )

        rx = center_x / canvas_width * room_width

        ry = room_height - (
            center_y / canvas_height * room_height
        )

        updated_positions.append((float(rx), float(ry)))

    if len(updated_positions) == router_count:

        changed = any(
            np.linalg.norm(
                np.array(new) - np.array(old)
            ) > 0.01
            for new, old in zip(updated_positions, positions)
        )

        if changed:

            st.session_state.router_positions = updated_positions

            # Rebuild the canvas with the new heatmap
            st.session_state.canvas_version += 1

            st.rerun()

# ==========================================
# RESULTS
# ==========================================

st.header("Simulation Results")

col1, col2, col3 = st.columns(3)

col1.metric("Coverage", f"{coverage:.2f}%")
col2.metric("Uncovered Area", f"{100 - coverage:.2f}%")
col3.metric("Number of Routers", router_count)

st.subheader("Router Positions")

for i, (rx, ry) in enumerate(positions):
    st.write(
        f"Router {i + 1}: "
        f"X = {rx:.2f} m, Y = {ry:.2f} m"
    )

st.caption(
    "Current model: simplified indoor path-loss model. "
    "Walls, materials, shadowing, and interference "
    "will be integrated in later development stages."
)
