
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from streamlit_drawable_canvas import st_canvas
from PIL import Image
from io import BytesIO

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Wi-Fi Network Planning Simulator",
    page_icon="📶",
    layout="wide"
)

st.title("Wi-Fi Network Planning and Optimization Simulator")

st.write(
    "An interactive simulator for exploring Wi-Fi coverage, "
    "router placement, and wireless network performance."
)

# ============================================================
# SIDEBAR SETTINGS
# ============================================================

st.sidebar.header("Building Settings")

room_width = st.sidebar.slider(
    "Building width (meters)",
    5.0, 50.0, 20.0, 1.0
)

room_height = st.sidebar.slider(
    "Building height (meters)",
    5.0, 40.0, 15.0, 1.0
)

st.sidebar.header("Wi-Fi Settings")

frequency = st.sidebar.selectbox(
    "Frequency",
    [2400, 5000],
    format_func=lambda x: f"{x / 1000:.1f} GHz"
)

transmit_power = st.sidebar.slider(
    "Transmit power (dBm)",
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

router_count = st.sidebar.slider(
    "Number of routers",
    1, 3, 2
)

# ============================================================
# CANVAS DIMENSIONS
# ============================================================

max_width = 800
max_height = 600

scale = min(
    max_width / room_width,
    max_height / room_height
)

canvas_width = int(room_width * scale)
canvas_height = int(room_height * scale)

marker_size = 28
marker_radius = marker_size / 2

# Plot margins must match the coordinate conversion below.
plot_left = 0.11
plot_right = 0.93
plot_bottom = 0.12
plot_top = 0.88

plot_pixel_left = plot_left * canvas_width
plot_pixel_right = plot_right * canvas_width
plot_pixel_top = (1 - plot_top) * canvas_height
plot_pixel_bottom = (1 - plot_bottom) * canvas_height

plot_pixel_width = plot_pixel_right - plot_pixel_left
plot_pixel_height = plot_pixel_bottom - plot_pixel_top

pixels_per_meter_x = plot_pixel_width / room_width
pixels_per_meter_y = plot_pixel_height / room_height

# ============================================================
# FLOOR PLAN WALLS
# Coordinates are normalized to the building dimensions.
# ============================================================

normalized_walls = [
    (0.00, 0.65, 0.32, 0.65),
    (0.43, 0.65, 0.70, 0.65),
    (0.81, 0.65, 1.00, 0.65),

    (0.00, 0.35, 0.19, 0.35),
    (0.31, 0.35, 0.55, 0.35),
    (0.67, 0.35, 1.00, 0.35),

    (0.32, 0.65, 0.32, 1.00),
    (0.70, 0.65, 0.70, 1.00),

    (0.19, 0.00, 0.19, 0.35),
    (0.55, 0.00, 0.55, 0.35),
    (0.70, 0.00, 0.70, 0.35)
]

wall_segments = [
    (
        x1 * room_width,
        y1 * room_height,
        x2 * room_width,
        y2 * room_height
    )
    for x1, y1, x2, y2 in normalized_walls
]

# ============================================================
# SESSION STATE
# ============================================================

if "router_positions" not in st.session_state:
    st.session_state.router_positions = [
        (room_width / 3, room_height / 2),
        (2 * room_width / 3, room_height / 2),
        (room_width / 2, room_height / 2)
    ]

if "canvas_version" not in st.session_state:
    st.session_state.canvas_version = 0

# Keep the requested number of routers.
positions = list(st.session_state.router_positions)

while len(positions) < router_count:
    positions.append((room_width / 2, room_height / 2))

positions = positions[:router_count]

# Keep routers inside the exterior building boundary.
positions = [
    (
        float(np.clip(x, 0, room_width)),
        float(np.clip(y, 0, room_height))
    )
    for x, y in positions
]

st.session_state.router_positions = positions

# ============================================================
# MANUAL ROUTER POSITION CONTROLS
# ============================================================

st.sidebar.header("Manual Router Positions")

manual_positions = []

for i in range(router_count):

    current_x, current_y = st.session_state.router_positions[i]

    st.sidebar.subheader(f"Router {i + 1}")

    col1, col2 = st.sidebar.columns(2)

    with col1:
        new_x = st.number_input(
            "X position (m)",
            min_value=0.0,
            max_value=float(room_width),
            value=float(np.clip(current_x, 0, room_width)),
            step=0.1,
            key=f"x_{i}_{room_width}_{room_height}_{st.session_state.canvas_version}"
        )

    with col2:
        new_y = st.number_input(
            "Y position (m)",
            min_value=0.0,
            max_value=float(room_height),
            value=float(np.clip(current_y, 0, room_height)),
            step=0.1,
            key=f"y_{i}_{room_width}_{room_height}_{st.session_state.canvas_version}"
        )

    manual_positions.append((new_x, new_y))

if manual_positions != st.session_state.router_positions:
    st.session_state.router_positions = manual_positions
    st.session_state.canvas_version += 1
    st.rerun()

# ============================================================
# SIGNAL CALCULATION
# ============================================================

grid_x = 200
grid_y = 150

x = np.linspace(0, room_width, grid_x)
y = np.linspace(0, room_height, grid_y)

X, Y = np.meshgrid(x, y)

reference_loss = 20 * np.log10(frequency) - 27.55

router_signals = []

for rx, ry in st.session_state.router_positions:

    distance = np.maximum(
        np.sqrt((X - rx) ** 2 + (Y - ry) ** 2),
        1
    )

    path_loss = (
        reference_loss
        + 10 * path_loss_exponent * np.log10(distance)
    )

    received_power = transmit_power - path_loss

    router_signals.append(received_power)

combined_signal = np.maximum.reduce(router_signals)

coverage = np.mean(combined_signal >= threshold) * 100
uncovered = 100 - coverage

# ============================================================
# CREATE FLOOR PLAN AND HEATMAP
# ============================================================

fig = plt.figure(
    figsize=(canvas_width / 100, canvas_height / 100),
    dpi=100
)

ax = fig.add_axes([
    plot_left,
    plot_bottom,
    plot_right - plot_left,
    plot_top - plot_bottom
])

heatmap = ax.imshow(
    combined_signal,
    extent=[0, room_width, 0, room_height],
    origin="lower",
    cmap="RdYlGn",
    vmin=-100,
    vmax=-30,
    aspect="auto"
)

# Coverage threshold contour.
ax.contour(
    X,
    Y,
    combined_signal,
    levels=[threshold],
    colors="black",
    linewidths=1.5
)

# Interior walls.
for x1, y1, x2, y2 in wall_segments:
    ax.plot(
        [x1, x2],
        [y1, y2],
        color="#222222",
        linewidth=3,
        solid_capstyle="butt",
        zorder=5
    )

# Exterior building outline.
ax.add_patch(
    Rectangle(
        (0, 0),
        room_width,
        room_height,
        fill=False,
        edgecolor="black",
        linewidth=2.5,
        zorder=6
    )
)

# Coordinate limits.
ax.set_xlim(0, room_width)
ax.set_ylim(0, room_height)

# Coordinate ticks.
ax.set_xticks(np.arange(0, room_width + 0.01, 2))
ax.set_yticks(np.arange(0, room_height + 0.01, 2))

# Show coordinate axes on all four sides.
ax.tick_params(
    axis="both",
    which="both",
    direction="out",
    top=True,
    right=True,
    labeltop=True,
    labelright=True,
    labelsize=7
)

ax.set_xlabel("X position (meters)", fontsize=8)
ax.set_ylabel("Y position (meters)", fontsize=8)

ax.xaxis.set_label_position("bottom")
ax.yaxis.set_label_position("left")

ax.grid(False)

# Render the figure into an image for the draggable canvas.
buffer = BytesIO()

fig.savefig(
    buffer,
    format="png",
    dpi=100,
    pad_inches=0
)

buffer.seek(0)

background_image = Image.open(buffer).convert("RGBA")

plt.close(fig)

# ============================================================
# DRAGGABLE ROUTER OBJECTS
# ============================================================

initial_drawing = {
    "version": "4.4.0",
    "objects": []
}

for i, (rx, ry) in enumerate(st.session_state.router_positions):

    center_x = plot_pixel_left + rx * pixels_per_meter_x
    center_y = plot_pixel_bottom - ry * pixels_per_meter_y

    initial_drawing["objects"].append({
        "type": "Rect",

        "left": center_x - marker_radius,
        "top": center_y - marker_radius,

        "width": marker_size,
        "height": marker_size,

        "originX": "left",
        "originY": "top",

        "fill": "#1565C0",
        "stroke": "#FFFFFF",
        "strokeWidth": 3,

        "hasControls": False,
        "hasBorders": True,

        "lockScalingX": True,
        "lockScalingY": True,
        "lockRotation": True,

        "selectable": True,
        "evented": True
    })

# ============================================================
# DISPLAY INTERACTIVE CANVAS
# ============================================================

st.subheader("Interactive Building Floor Plan")

st.caption(
    "Drag the blue router markers to change their positions. "
    "The heatmap updates automatically. You can also edit the "
    "coordinates in the sidebar."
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

    drawing_mode="transform",

    initial_drawing=initial_drawing,

    key=(
        f"router_canvas_"
        f"{room_width}_"
        f"{room_height}_"
        f"{router_count}_"
        f"{st.session_state.canvas_version}"
    )
)

# ============================================================
# READ DRAGGED ROUTER POSITIONS
# ============================================================

if canvas_result.json_data is not None:

    objects = canvas_result.json_data.get("objects", [])

    dragged_positions = []

    for obj in objects:

        if obj.get("type") != "Rect":
            continue

        obj_width = obj.get("width", marker_size) * obj.get("scaleX", 1)
        obj_height = obj.get("height", marker_size) * obj.get("scaleY", 1)

        left = obj.get("left", 0)
        top = obj.get("top", 0)

        origin_x = obj.get("originX", "left")
        origin_y = obj.get("originY", "top")

        if origin_x == "center":
            center_x = left
        elif origin_x == "right":
            center_x = left - obj_width / 2
        else:
            center_x = left + obj_width / 2

        if origin_y == "center":
            center_y = top
        elif origin_y == "bottom":
            center_y = top - obj_height / 2
        else:
            center_y = top + obj_height / 2

        # Keep the marker inside the exterior building boundary.
        center_x = np.clip(
            center_x,
            plot_pixel_left,
            plot_pixel_right
        )

        center_y = np.clip(
            center_y,
            plot_pixel_top,
            plot_pixel_bottom
        )

        # Convert canvas coordinates into building coordinates.
        rx = (center_x - plot_pixel_left) / pixels_per_meter_x

        ry = (
            plot_pixel_bottom - center_y
        ) / pixels_per_meter_y

        rx = float(np.clip(rx, 0, room_width))
        ry = float(np.clip(ry, 0, room_height))

        dragged_positions.append((rx, ry))

    if len(dragged_positions) == router_count:

        old_positions = st.session_state.router_positions

        changed = any(
            abs(dragged_positions[i][0] - old_positions[i][0]) > 0.01
            or abs(dragged_positions[i][1] - old_positions[i][1]) > 0.01
            for i in range(router_count)
        )

        if changed:
            st.session_state.router_positions = dragged_positions
            st.session_state.canvas_version += 1
            st.rerun()

# ============================================================
# RESULTS
# ============================================================

st.divider()

st.subheader("Network Performance")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Coverage",
        f"{coverage:.2f}%"
    )

with col2:
    st.metric(
        "Uncovered Area",
        f"{uncovered:.2f}%"
    )

with col3:
    st.metric(
        "Number of Routers",
        router_count
    )

st.subheader("Router Locations")

for i, (rx, ry) in enumerate(st.session_state.router_positions):

    st.write(
        f"**Router {i + 1}:** "
        f"X = {rx:.2f} m, Y = {ry:.2f} m"
    )

st.caption(
    "Coverage is calculated using a simplified log-distance "
    "path-loss model. Interior walls are currently displayed "
    "as floor-plan features and do not yet attenuate the signal."
)
