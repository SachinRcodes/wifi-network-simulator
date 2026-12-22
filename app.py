from __future__ import annotations

import base64
import csv
import itertools
from io import BytesIO, StringIO

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from matplotlib.patches import Rectangle

from floorplan_component import floorplan_editor

# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="Wi-Fi Network Planner",
    page_icon="📶",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container { max-width: 1600px; padding-top: 1.35rem; padding-bottom: 2.2rem; }
      [data-testid="stSidebar"] { border-right: 1px solid rgba(120,135,155,.18); }
      [data-testid="stMetric"] { background: rgba(125,145,170,.07); border: 1px solid rgba(125,145,170,.18); padding: 13px 15px; border-radius: 12px; }
      [data-testid="stMetricLabel"] { font-weight: 600; }
      .app-subtitle { color: #64748b; font-size: .98rem; margin-top: -.5rem; margin-bottom: 1rem; }
      .section-note { color: #64748b; font-size: .88rem; }
      div[data-testid="stExpander"] { border-radius: 10px; }
      div.stButton > button { border-radius: 9px; font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📶 Wi-Fi Network Planning Simulator")
st.markdown(
    '<div class="app-subtitle">Build a floor plan, model signal propagation, optimize router placement, and evaluate network reliability.</div>',
    unsafe_allow_html=True,
)

# ============================================================
# MODEL ASSUMPTIONS
# These attenuation values are illustrative assumptions, not
# universal measured values for every building material.
# ============================================================
MATERIALS = {
    "Drywall": {"loss_db_per_reference_thickness": 3.0, "reference_thickness_m": 0.15, "color": "#E0A526"},
    "Wood": {"loss_db_per_reference_thickness": 4.0, "reference_thickness_m": 0.10, "color": "#8D5524"},
    "Glass": {"loss_db_per_reference_thickness": 2.0, "reference_thickness_m": 0.01, "color": "#20A6C7"},
    "Brick": {"loss_db_per_reference_thickness": 8.0, "reference_thickness_m": 0.20, "color": "#C64B36"},
    "Concrete": {"loss_db_per_reference_thickness": 12.0, "reference_thickness_m": 0.20, "color": "#555B66"},
}
DEFAULT_MATERIAL = "Drywall"
CHANNEL_SETS = {2400: [1, 6, 11], 5000: [36, 100, 149]}


def make_wall(x1, y1, x2, y2, material=DEFAULT_MATERIAL, thickness=None,
              door_enabled=False, door_center=0.5, door_width=0.9):
    if material not in MATERIALS:
        material = DEFAULT_MATERIAL
    if thickness is None:
        thickness = MATERIALS[material]["reference_thickness_m"]
    return {
        "x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2),
        "material": material, "thickness": float(np.clip(thickness, 0.001, 2.0)),
        "door_enabled": bool(door_enabled),
        "door_center": float(np.clip(door_center, 0.0, 1.0)),
        "door_width": float(max(0.0, door_width)),
    }


def build_demo_houses():
    """Return editable sample homes. These are illustrative floor plans, not blueprints."""
    return {
        "Compact apartment": {
            "width": 12.0,
            "height": 9.0,
            "description": "A compact apartment with a bedroom, living area, and a separated kitchen/bathroom zone.",
            "walls": [
                make_wall(4.2, 0.4, 4.2, 8.6, "Drywall", 0.15, True, 0.53, 0.90),
                make_wall(4.2, 5.1, 11.6, 5.1, "Drywall", 0.15, True, 0.28, 0.85),
                make_wall(7.9, 5.1, 7.9, 8.6, "Drywall", 0.15, True, 0.55, 0.80),
                make_wall(0.4, 3.0, 4.2, 3.0, "Drywall", 0.15, True, 0.65, 0.75),
            ],
            "routers": [(6.2, 4.0), (9.8, 7.0), (2.0, 1.2)],
        },
        "Family home": {
            "width": 20.0,
            "height": 15.0,
            "description": "A medium-sized home with a central corridor and several separated rooms.",
            "walls": [
                make_wall(7.5, 0.5, 7.5, 14.5, "Drywall", 0.15, True, 0.48, 1.00),
                make_wall(12.7, 5.0, 12.7, 14.5, "Drywall", 0.15, True, 0.24, 0.90),
                make_wall(0.5, 5.0, 7.5, 5.0, "Drywall", 0.15, True, 0.68, 0.90),
                make_wall(12.7, 5.0, 19.5, 5.0, "Wood", 0.10, True, 0.45, 0.90),
                make_wall(0.5, 10.0, 7.5, 10.0, "Drywall", 0.15, True, 0.55, 0.90),
                make_wall(7.5, 10.0, 12.7, 10.0, "Drywall", 0.15, True, 0.50, 0.85),
                make_wall(16.0, 5.0, 16.0, 10.0, "Drywall", 0.15, True, 0.50, 0.85),
                make_wall(3.8, 0.5, 3.8, 5.0, "Brick", 0.20, True, 0.58, 0.85),
            ],
            "routers": [(10.0, 7.5), (4.8, 12.4), (17.8, 2.2)],
        },
        "Open-plan home": {
            "width": 24.0,
            "height": 16.0,
            "description": "A larger open-plan living area with a bedroom wing and a few more substantial partitions.",
            "walls": [
                make_wall(15.5, 0.5, 15.5, 15.5, "Drywall", 0.15, True, 0.76, 1.00),
                make_wall(15.5, 5.5, 23.5, 5.5, "Drywall", 0.15, True, 0.55, 0.90),
                make_wall(15.5, 10.5, 23.5, 10.5, "Drywall", 0.15, True, 0.55, 0.90),
                make_wall(20.0, 5.5, 20.0, 15.5, "Drywall", 0.15, True, 0.55, 0.85),
                make_wall(8.5, 8.0, 8.5, 15.5, "Wood", 0.10, True, 0.55, 0.90),
                make_wall(0.5, 8.0, 8.5, 8.0, "Drywall", 0.15, True, 0.68, 0.90),
                make_wall(11.5, 0.5, 11.5, 5.5, "Brick", 0.20, True, 0.55, 0.85),
            ],
            "routers": [(7.0, 4.5), (18.0, 8.0), (5.0, 12.0)],
        },
    }


DEMO_HOUSES = build_demo_houses()


def normalize_wall(wall):
    if isinstance(wall, dict):
        material = wall.get("material", DEFAULT_MATERIAL)
        return make_wall(
            wall.get("x1", 0), wall.get("y1", 0), wall.get("x2", 0), wall.get("y2", 0),
            material=material,
            thickness=wall.get("thickness"),
            door_enabled=wall.get("door_enabled", False),
            door_center=wall.get("door_center", 0.5),
            door_width=wall.get("door_width", 0.9),
        )
    values = list(wall)
    return make_wall(*values[:4])


def walls_equal(first, second, tolerance=1e-5):
    if len(first) != len(second):
        return False
    numeric = ("x1", "y1", "x2", "y2", "thickness", "door_center", "door_width")
    for a, b in zip(first, second):
        if any(abs(float(a[k]) - float(b[k])) > tolerance for k in numeric):
            return False
        if a["material"] != b["material"] or a["door_enabled"] != b["door_enabled"]:
            return False
    return True


def point_to_segment_distance(px, py, wall):
    ax, ay, bx, by = wall["x1"], wall["y1"], wall["x2"], wall["y2"]
    dx, dy = bx - ax, by - ay
    denom = dx * dx + dy * dy
    if denom < 1e-12:
        return float(np.hypot(px - ax, py - ay))
    t = np.clip(((px - ax) * dx + (py - ay) * dy) / denom, 0.0, 1.0)
    return float(np.hypot(px - (ax + t * dx), py - (ay + t * dy)))


def point_is_on_wall(point, walls, tolerance=0.06):
    return any(point_to_segment_distance(point[0], point[1], wall) <= tolerance for wall in walls)


def reference_path_loss_db(frequency_mhz):
    # Free-space path loss at 1 metre, frequency in MHz.
    return 20.0 * np.log10(float(frequency_mhz)) - 27.55


def _gaussian_filter_1d(field, sigma_cells, axis):
    """Apply one axis of a Gaussian filter using NumPy only (no SciPy dependency)."""
    sigma = float(sigma_cells)
    if sigma < 0.35:
        return field

    radius = max(1, int(np.ceil(3.0 * sigma)))
    coordinates = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (coordinates / sigma) ** 2)
    kernel /= np.sum(kernel)

    pad_width = [(0, 0)] * field.ndim
    pad_width[axis] = (radius, radius)
    padded = np.pad(field, pad_width, mode="reflect")
    return np.apply_along_axis(
        lambda values: np.convolve(values, kernel, mode="valid"),
        axis,
        padded,
    )


def sample_shadowing_field(
    rng,
    standard_deviation_db,
    shape,
    distribution,
    spatial_mode="Independent random",
    smoothing_sigma_m=1.0,
    grid_spacing_x_m=1.0,
    grid_spacing_y_m=1.0,
):
    """Draw a shadowing field, optionally applying spatial Gaussian smoothing.

    Smoothing is applied to the random field, then the result is re-centered and
    rescaled so the requested SD remains comparable between spatial modes.
    """
    sd = float(standard_deviation_db)
    if sd <= 0:
        return np.zeros(shape, dtype=float)

    if distribution == "Gaussian (normal)":
        field = rng.normal(0.0, 1.0, size=shape)
    elif distribution == "Uniform":
        # A unit-variance uniform field, later normalized to the requested SD.
        field = rng.uniform(-np.sqrt(3.0), np.sqrt(3.0), size=shape)
    else:
        raise ValueError(f"Unsupported shadowing distribution: {distribution}")

    if spatial_mode == "Gaussian-smoothed (spatially correlated)":
        sigma_x_cells = float(smoothing_sigma_m) / max(float(grid_spacing_x_m), 1e-9)
        sigma_y_cells = float(smoothing_sigma_m) / max(float(grid_spacing_y_m), 1e-9)
        field = _gaussian_filter_1d(field, sigma_x_cells, axis=1)
        field = _gaussian_filter_1d(field, sigma_y_cells, axis=0)
    elif spatial_mode != "Independent random":
        raise ValueError(f"Unsupported shadowing spatial mode: {spatial_mode}")

    # Keep the realized field at the requested mean and standard deviation.
    field = field - float(np.mean(field))
    realized_sd = float(np.std(field))
    if realized_sd > 1e-12:
        field = field * (sd / realized_sd)
    else:
        field = np.zeros(shape, dtype=float)
    return field


def calculate_noise_floor_dbm(bandwidth_mhz=20.0, noise_figure_db=7.0, temperature_k=290.0):
    boltzmann = 1.380649e-23
    bandwidth_hz = float(bandwidth_mhz) * 1e6
    thermal_power_w = boltzmann * float(temperature_k) * bandwidth_hz
    thermal_noise_dbm = 10.0 * np.log10(thermal_power_w) + 30.0
    return float(thermal_noise_dbm + float(noise_figure_db)), float(thermal_noise_dbm)


def compute_router_power_grid(X, Y, positions, walls, frequency_mhz, transmit_power_dbm,
                              path_loss_exponent, wall_loss_scale=1.0,
                              shadowing_db=None, return_crossings=False):
    """Return one received-power grid per router, including wall losses."""
    reference_loss = reference_path_loss_db(frequency_mhz)
    powers = []
    crossing_grids = []

    for router_index, (rx, ry) in enumerate(positions):
        distance = np.maximum(np.sqrt((X - rx) ** 2 + (Y - ry) ** 2), 1.0)
        path_loss = reference_loss + 10.0 * path_loss_exponent * np.log10(distance)
        received = transmit_power_dbm - path_loss
        total_wall_loss = np.zeros_like(X, dtype=float)
        crossings = np.zeros_like(X, dtype=np.int16)

        ray_x = X - rx
        ray_y = Y - ry
        for wall in walls:
            x1, y1 = wall["x1"], wall["y1"]
            sx, sy = wall["x2"] - x1, wall["y2"] - y1
            qpx, qpy = x1 - rx, y1 - ry
            denominator = ray_x * sy - ray_y * sx
            safe_denominator = np.where(np.abs(denominator) < 1e-10, np.nan, denominator)
            t = (qpx * sy - qpy * sx) / safe_denominator
            u = (qpx * ray_y - qpy * ray_x) / safe_denominator
            intersects = (
                np.isfinite(t) & np.isfinite(u)
                & (t > 1e-6) & (t < 1.0)
                & (u >= 0.0) & (u <= 1.0)
            )
            if wall["door_enabled"]:
                wall_length = float(np.hypot(sx, sy))
                half_fraction = wall["door_width"] / max(wall_length, 1e-9) / 2.0
                open_start = wall["door_center"] - half_fraction
                open_end = wall["door_center"] + half_fraction
                intersects &= ~((u >= open_start) & (u <= open_end))

            material = MATERIALS[wall["material"]]
            wall_loss = (
                material["loss_db_per_reference_thickness"]
                * wall["thickness"] / material["reference_thickness_m"]
                * float(wall_loss_scale)
            )
            total_wall_loss += np.where(intersects, wall_loss, 0.0)
            crossings += intersects.astype(np.int16)

        received = received - total_wall_loss
        if shadowing_db is not None:
            received = received + shadowing_db[router_index]
        powers.append(received)
        crossing_grids.append(crossings)

    if return_crossings:
        return powers, crossing_grids
    return powers


def combine_signal_strength(power_grids):
    return np.maximum.reduce(power_grids)


def calculate_sinr(power_grids, channel_assignments, noise_floor_dbm):
    """Best-server SINR, with co-channel routers counted as interference."""
    stacked = np.stack(power_grids, axis=0)
    serving_index = np.argmax(stacked, axis=0)
    desired_dbm = np.max(stacked, axis=0)
    desired_mw = np.power(10.0, desired_dbm / 10.0)
    interference_mw = np.zeros_like(desired_mw, dtype=float)

    for idx, router_power in enumerate(power_grids):
        same_channel = np.asarray(channel_assignments, dtype=int) == int(channel_assignments[idx])
        # A router contributes interference only where another router is serving.
        if np.any(same_channel):
            contributes = np.zeros_like(serving_index, dtype=bool)
            for other_idx, same in enumerate(same_channel):
                if other_idx != idx and same:
                    contributes |= serving_index == other_idx
            interference_mw += np.where(contributes, np.power(10.0, router_power / 10.0), 0.0)

    noise_mw = 10.0 ** (float(noise_floor_dbm) / 10.0)
    sinr_linear = desired_mw / np.maximum(interference_mw + noise_mw, 1e-30)
    return 10.0 * np.log10(np.maximum(sinr_linear, 1e-30))


def coverage_percentage(signal_grid, threshold_dbm):
    return float(np.mean(signal_grid >= float(threshold_dbm)) * 100.0)


def summarize_signal(signal_grid, threshold_dbm, X, Y, crossing_grids=None):
    ny, nx = signal_grid.shape
    center = float(signal_grid[ny // 2, nx // 2])
    edge_mask = np.zeros_like(signal_grid, dtype=bool)
    edge_mask[[0, -1], :] = True
    edge_mask[:, [0, -1]] = True
    corner_values = [float(signal_grid[0, 0]), float(signal_grid[0, -1]),
                     float(signal_grid[-1, 0]), float(signal_grid[-1, -1])]
    result = {
        "coverage": coverage_percentage(signal_grid, threshold_dbm),
        "uncovered": 100.0 - coverage_percentage(signal_grid, threshold_dbm),
        "strongest": float(np.max(signal_grid)),
        "weakest": float(np.min(signal_grid)),
        "center": center,
        "edge_coverage": float(np.mean(signal_grid[edge_mask] >= threshold_dbm) * 100.0),
        "corner_mean": float(np.mean(corner_values)),
        "corner_coverage": float(np.mean(np.asarray(corner_values) >= threshold_dbm) * 100.0),
    }
    if crossing_grids:
        max_crossings = np.maximum.reduce(crossing_grids)
        result["max_wall_crossings"] = int(np.max(max_crossings))
    return result


def make_floorplan_image(signal_grid, X, Y, walls, room_width, room_height,
                         threshold_dbm, selected_wall_index=None):
    max_width, max_height = 800, 600
    scale = min(max_width / room_width, max_height / room_height)
    canvas_width = max(1, int(room_width * scale))
    canvas_height = max(1, int(room_height * scale))
    plot_left, plot_right, plot_bottom, plot_top = 0.11, 0.93, 0.12, 0.88

    fig = plt.figure(figsize=(canvas_width / 100, canvas_height / 100), dpi=100)
    ax = fig.add_axes([plot_left, plot_bottom, plot_right - plot_left, plot_top - plot_bottom])
    ax.imshow(
        signal_grid, extent=[0, room_width, 0, room_height], origin="lower",
        cmap="RdYlGn", vmin=-100, vmax=-30, aspect="auto",
    )
    if np.nanmin(signal_grid) <= threshold_dbm <= np.nanmax(signal_grid):
        ax.contour(X, Y, signal_grid, levels=[threshold_dbm], colors="black", linewidths=1.3)

    for idx, wall in enumerate(walls):
        x1, y1, x2, y2 = wall["x1"], wall["y1"], wall["x2"], wall["y2"]
        color = MATERIALS[wall["material"]]["color"]
        linewidth = max(2.0, min(8.0, wall["thickness"] * 20.0))
        if idx == selected_wall_index:
            linewidth += 2.5
        if wall["door_enabled"]:
            length = max(float(np.hypot(x2 - x1, y2 - y1)), 1e-9)
            half = wall["door_width"] / length / 2.0
            start = max(0.0, wall["door_center"] - half)
            end = min(1.0, wall["door_center"] + half)
            if start > 0:
                ax.plot([x1, x1 + start * (x2 - x1)], [y1, y1 + start * (y2 - y1)],
                        color=color, linewidth=linewidth, solid_capstyle="butt", zorder=5)
            if end < 1:
                ax.plot([x1 + end * (x2 - x1), x2], [y1 + end * (y2 - y1), y2],
                        color=color, linewidth=linewidth, solid_capstyle="butt", zorder=5)
        else:
            ax.plot([x1, x2], [y1, y2], color=color, linewidth=linewidth,
                    solid_capstyle="butt", zorder=5)

    ax.add_patch(Rectangle((0, 0), room_width, room_height, fill=False,
                           edgecolor="black", linewidth=2.5, zorder=7))
    ax.set_xlim(0, room_width)
    ax.set_ylim(0, room_height)
    ax.set_xticks(np.arange(0, room_width + 0.01, max(1, int(room_width / 10))))
    ax.set_yticks(np.arange(0, room_height + 0.01, max(1, int(room_height / 10))))
    ax.tick_params(axis="both", which="both", direction="out", top=True, right=True,
                   labeltop=True, labelright=True, labelsize=7)
    ax.set_xlabel("X position (meters)", fontsize=8)
    ax.set_ylabel("Y position (meters)", fontsize=8)
    ax.grid(False)
    image_buffer = BytesIO()
    fig.savefig(image_buffer, format="png", dpi=100, pad_inches=0)
    plt.close(fig)
    return base64.b64encode(image_buffer.getvalue()).decode("ascii"), canvas_width, canvas_height, (
        plot_left, plot_right, plot_bottom, plot_top
    )


def channel_search(power_grids, noise_floor_dbm, channel_pool):
    best_assignment = None
    best_sinr = None
    best_score = -np.inf
    for assignment in itertools.product(channel_pool, repeat=len(power_grids)):
        sinr = calculate_sinr(power_grids, assignment, noise_floor_dbm)
        score = float(np.mean(sinr))
        if score > best_score:
            best_score = score
            best_assignment = tuple(assignment)
            best_sinr = sinr
    return best_assignment, best_sinr, best_score


def evaluate_layout(positions, walls, width, height, frequency_mhz, tx_dbm, exponent,
                    threshold_dbm, wall_loss_scale, channels, noise_floor_dbm,
                    grid_x=80, grid_y=60, objective="coverage"):
    """Evaluate a router layout on a consistent grid."""
    gx = np.linspace(0.0, width, grid_x)
    gy = np.linspace(0.0, height, grid_y)
    Xg, Yg = np.meshgrid(gx, gy)
    powers = compute_router_power_grid(
        Xg, Yg, positions, walls, frequency_mhz, tx_dbm, exponent, wall_loss_scale
    )
    signal = combine_signal_strength(powers)
    coverage = coverage_percentage(signal, threshold_dbm)

    if objective == "SINR":
        sinr = calculate_sinr(powers, channels[:len(positions)], noise_floor_dbm)
        return float(np.mean(sinr)), coverage, float(np.min(sinr))

    # Use the fifth-percentile signal, rather than one unusually weak
    # grid point, as the secondary objective when coverage is tied.
    return coverage, coverage, float(np.percentile(signal, 5))


def optimize_router_positions(
    positions, walls, width, height, frequency_mhz, tx_dbm,
    exponent, threshold_dbm, wall_loss_scale, channels,
    noise_floor_dbm, objective="coverage", candidate_cols=9,
    candidate_rows=7, refinement_rounds=2,
):
    """Greedy placement followed by multi-order coordinate descent.

    Coverage objective: maximize coverage, then fifth-percentile RSSI.
    SINR objective: maximize average SINR, then coverage, then minimum SINR.
    """
    router_count = len(positions)
    if router_count == 0:
        return None

    def valid_position(candidate, existing_positions):
        x0, y0 = candidate
        if not (0.0 <= x0 <= width and 0.0 <= y0 <= height):
            return False
        if point_is_on_wall(candidate, walls, tolerance=0.07):
            return False
        return not any(
            np.hypot(x0 - other[0], y0 - other[1]) < 0.45
            for other in existing_positions
        )

    # Cache repeated layout evaluations. Coordinate-descent orders can
    # revisit identical layouts, so this avoids unnecessary model runs.
    score_cache = {}

    def score_layout(layout):
        cache_key = tuple((round(p[0], 5), round(p[1], 5)) for p in layout)
        if cache_key not in score_cache:
            score_cache[cache_key] = evaluate_layout(
                layout, walls, width, height, frequency_mhz, tx_dbm,
                exponent, threshold_dbm, wall_loss_scale, channels,
                noise_floor_dbm, grid_x=70, grid_y=52,
                objective=objective,
            )
        return score_cache[cache_key]

    def score_key(result):
        primary, coverage_value, minimum_value = result
        if objective == "SINR":
            return primary, coverage_value, minimum_value
        return coverage_value, minimum_value

    def is_better(candidate_result, current_result):
        return current_result is None or score_key(candidate_result) > score_key(current_result)

    # --------------------------------------------------------
    # 1. Greedy placement: choose the strongest one-router site,
    #    then add each router where it improves the whole layout.
    # --------------------------------------------------------
    candidate_x = np.linspace(0.0, width, int(candidate_cols))
    candidate_y = np.linspace(0.0, height, int(candidate_rows))
    candidates = [
        (float(cx), float(cy))
        for cy in candidate_y
        for cx in candidate_x
    ]

    greedy_positions = []
    for _router_number in range(router_count):
        best_candidate = None
        best_result = None

        for candidate in candidates:
            if not valid_position(candidate, greedy_positions):
                continue
            trial = greedy_positions + [candidate]
            result = score_layout(trial)
            if is_better(result, best_result):
                best_result = result
                best_candidate = candidate

        if best_candidate is None:
            # Do not silently return a layout with fewer routers than
            # requested. The user can adjust the floor plan or count.
            return None

        greedy_positions.append(best_candidate)

    # --------------------------------------------------------
    # 2. Include the user's current layout as another starting point
    #    when it satisfies the automatic-placement constraints.
    # --------------------------------------------------------
    original_positions = [
        (float(point[0]), float(point[1]))
        for point in positions
    ]
    original_is_valid = all(
        valid_position(
            original_positions[index],
            original_positions[:index] + original_positions[index + 1:],
        )
        for index in range(len(original_positions))
    )

    starting_layouts = [greedy_positions]
    if original_is_valid:
        starting_layouts.append(original_positions)

    # With three routers, this evaluates all six update orders.
    update_orders = list(itertools.permutations(range(router_count)))
    best_overall_positions = None
    best_overall_result = None

    initial_dx = width / max(int(candidate_cols) - 1, 1)
    initial_dy = height / max(int(candidate_rows) - 1, 1)

    # --------------------------------------------------------
    # 3. Multi-start, multi-order coordinate descent
    # --------------------------------------------------------
    for starting_positions in starting_layouts:
        for order in update_orders:
            working = list(starting_positions)

            for round_index in range(int(refinement_rounds)):
                step_x = initial_dx / (2 ** round_index)
                step_y = initial_dy / (2 ** round_index)

                for router_index in order:
                    current_position = working[router_index]
                    local_candidates = [
                        (
                            float(np.clip(current_position[0] + ox * step_x / 2.0, 0.0, width)),
                            float(np.clip(current_position[1] + oy * step_y / 2.0, 0.0, height)),
                        )
                        for ox in range(-2, 3)
                        for oy in range(-2, 3)
                    ]
                    local_candidates.append(current_position)

                    best_position = current_position
                    best_result = score_layout(working)

                    for candidate in local_candidates:
                        other_positions = [
                            working[index]
                            for index in range(len(working))
                            if index != router_index
                        ]
                        if not valid_position(candidate, other_positions):
                            continue

                        trial = list(working)
                        trial[router_index] = candidate
                        result = score_layout(trial)

                        if is_better(result, best_result):
                            best_result = result
                            best_position = candidate

                    working[router_index] = best_position

            final_result = score_layout(working)
            if is_better(final_result, best_overall_result):
                best_overall_result = final_result
                best_overall_positions = list(working)

    if best_overall_positions is None:
        return None

    before_score, before_coverage, before_minimum = score_layout(original_positions)
    after_score, after_coverage, after_minimum = score_layout(best_overall_positions)

    return {
        "positions": best_overall_positions,
        "before_score": before_score,
        "after_score": after_score,
        "before_coverage": before_coverage,
        "after_coverage": after_coverage,
        "before_minimum": before_minimum,
        "after_minimum": after_minimum,
        "objective": objective,
        "orders_tested": len(update_orders),
        "refinement_rounds": int(refinement_rounds),
        "method": "Greedy placement + multi-order coordinate descent",
        "evaluations": len(score_cache),
    }


def run_monte_carlo(positions, walls, width, height, frequency_mhz, tx_dbm,
                    exponent, threshold_dbm, wall_loss_scale, channels,
                    noise_floor_dbm, shadowing_sd_db, trials, seed=2026,
                    distribution="Gaussian (normal)",
                    spatial_mode="Independent random", smoothing_sigma_m=1.0):
    """Run shadowing trials with independent or spatially smoothed random fields."""
    gx = np.linspace(0.0, width, 90)
    gy = np.linspace(0.0, height, 68)
    Xg, Yg = np.meshgrid(gx, gy)
    dx_m = float(gx[1] - gx[0]) if len(gx) > 1 else 1.0
    dy_m = float(gy[1] - gy[0]) if len(gy) > 1 else 1.0
    rng = np.random.default_rng(seed)
    coverage_values, mean_sinr_values, min_sinr_values = [], [], []
    for _ in range(int(trials)):
        shadowing = [
            sample_shadowing_field(
                rng, shadowing_sd_db, Xg.shape, distribution,
                spatial_mode=spatial_mode, smoothing_sigma_m=smoothing_sigma_m,
                grid_spacing_x_m=dx_m, grid_spacing_y_m=dy_m,
            )
            for _ in positions
        ]
        powers = compute_router_power_grid(
            Xg, Yg, positions, walls, frequency_mhz, tx_dbm, exponent,
            wall_loss_scale, shadowing_db=shadowing,
        )
        signal = combine_signal_strength(powers)
        sinr = calculate_sinr(powers, channels[:len(positions)], noise_floor_dbm)
        coverage_values.append(coverage_percentage(signal, threshold_dbm))
        mean_sinr_values.append(float(np.mean(sinr)))
        min_sinr_values.append(float(np.min(sinr)))
    return {
        "coverage": np.asarray(coverage_values),
        "mean_sinr": np.asarray(mean_sinr_values),
        "min_sinr": np.asarray(min_sinr_values),
        "distribution": distribution,
        "spatial_mode": spatial_mode,
        "smoothing_sigma_m": float(smoothing_sigma_m),
    }


# ============================================================
# SESSION STATE
# ============================================================
if "wall_segments" not in st.session_state:
    st.session_state.wall_segments = []
if "router_positions" not in st.session_state:
    st.session_state.router_positions = [(6.7, 7.5), (13.3, 7.5), (10.0, 7.5)]
if "channel_assignments" not in st.session_state:
    st.session_state.channel_assignments = [1, 6, 11]
if "canvas_version" not in st.session_state:
    st.session_state.canvas_version = 0
if "selected_wall_index" not in st.session_state:
    st.session_state.selected_wall_index = None
if "last_editor_event_seq" not in st.session_state:
    st.session_state.last_editor_event_seq = -1
if "optimization_result" not in st.session_state:
    st.session_state.optimization_result = None
if "validation_result" not in st.session_state:
    st.session_state.validation_result = None
if "frequency_result" not in st.session_state:
    st.session_state.frequency_result = None
if "room_width_setting" not in st.session_state:
    st.session_state.room_width_setting = 20.0
if "room_height_setting" not in st.session_state:
    st.session_state.room_height_setting = 15.0

# ============================================================
# SIDEBAR CONFIGURATION
# ============================================================
with st.sidebar:
    st.header("Configuration")

    with st.expander("Demo houses", expanded=True):
        st.caption("Load an example home to explore the simulator. Every wall and router remains editable.")
        selected_demo_house = st.selectbox(
            "Choose a sample floor plan",
            options=["Keep current layout"] + list(DEMO_HOUSES.keys()),
            key="demo_house_choice",
        )
        if selected_demo_house != "Keep current layout":
            st.caption(DEMO_HOUSES[selected_demo_house]["description"])
        if st.button(
            "Load demo house",
            type="primary",
            use_container_width=True,
            disabled=selected_demo_house == "Keep current layout",
            key="load_demo_house",
        ):
            demo = DEMO_HOUSES[selected_demo_house]
            st.session_state.room_width_setting = float(demo["width"])
            st.session_state.room_height_setting = float(demo["height"])
            st.session_state.wall_segments = [normalize_wall(wall) for wall in demo["walls"]]
            st.session_state.router_positions = [tuple(point) for point in demo["routers"]]
            st.session_state.channel_assignments = [1, 6, 11]
            st.session_state.selected_wall_index = None
            st.session_state.canvas_version += 1
            st.session_state.optimization_result = None
            st.session_state.validation_result = None
            st.session_state.frequency_result = None
            for result_key in (
                "best_channel_result", "wall_sensitivity_result", "thickness_model_result",
                "pathloss_sensitivity_result", "building_size_benchmark",
            ):
                st.session_state.pop(result_key, None)
            st.rerun()

    with st.expander("Building dimensions", expanded=True):
        room_width = st.slider(
            "Building width (meters)", 5.0, 50.0,
            value=float(st.session_state.room_width_setting), step=1.0,
            key="room_width_setting",
        )
        room_height = st.slider(
            "Building height (meters)", 5.0, 40.0,
            value=float(st.session_state.room_height_setting), step=1.0,
            key="room_height_setting",
        )

    with st.expander("Wi-Fi settings", expanded=True):
        frequency = st.selectbox("Frequency band", [2400, 5000],
                                 format_func=lambda value: f"{value / 1000:.1f} GHz")
        transmit_power = st.slider("Transmit power (dBm)", 5, 30, 20)
        path_loss_exponent = st.slider("Path-loss exponent", 2.0, 4.0, 3.5, 0.1)
        threshold = st.slider("Coverage threshold (dBm)", -90, -40, -70)
        router_count = st.slider("Number of routers", 1, 3, 2)
        wall_loss_scale = st.slider("Wall attenuation scale", 0.5, 2.0, 1.0, 0.1,
                                    help="Scales every material's illustrative wall loss.")

    with st.expander("Noise and interference", expanded=False):
        bandwidth_mhz = st.selectbox("Channel bandwidth (MHz)", [20, 40, 80], index=0)
        noise_figure_db = st.slider("Receiver noise figure (dB)", 0.0, 15.0, 7.0, 0.5)
        temperature_k = st.slider("Temperature (K)", 250, 330, 290, 5)

    with st.expander("Shadowing model", expanded=False):
        shadowing_distribution = st.selectbox(
            "Underlying random-value distribution",
            ["Gaussian (normal)", "Uniform"],
            index=0,
            help=(
                "This controls the starting random values. Gaussian values cluster around "
                "zero; uniform values are spread over a bounded range."
            ),
        )
        shadowing_spatial_mode = st.selectbox(
            "Spatial shadowing pattern",
            ["Independent random", "Gaussian-smoothed (spatially correlated)"],
            index=0,
            help=(
                "Independent random gives a speckled field. Gaussian-smoothed applies a "
                "2D Gaussian filter so nearby locations have similar shadowing values."
            ),
        )
        shadowing_smoothing_sigma_m = st.slider(
            "Gaussian smoothing scale (meters)", 0.25, 3.0, 1.0, 0.25,
            disabled=(shadowing_spatial_mode != "Gaussian-smoothed (spatially correlated)"),
            help="Larger values create broader, smoother regions. This is the Gaussian kernel's sigma.",
        )
        live_shadowing_enabled = st.checkbox("Include shadowing in the live heatmap", value=False)
        live_shadowing_sd = st.slider("Live shadowing standard deviation (dB)", 0.0, 10.0, 4.0, 0.5)
        live_shadowing_seed = st.number_input("Live shadowing seed", min_value=0, max_value=999999,
                                               value=42, step=1)

noise_floor_dbm, thermal_noise_dbm = calculate_noise_floor_dbm(
    bandwidth_mhz, noise_figure_db, temperature_k
)
available_channels = CHANNEL_SETS[int(frequency)]

# Keep three router positions so switching between 1, 2, and 3 routers does not
# erase the inactive routers' saved locations.
positions_all = list(st.session_state.router_positions)
while len(positions_all) < 3:
    positions_all.append((room_width / 2, room_height / 2))
positions_all = [
    (float(np.clip(p[0], 0.0, room_width)), float(np.clip(p[1], 0.0, room_height)))
    for p in positions_all[:3]
]
st.session_state.router_positions = positions_all
st.session_state.channel_assignments = list(st.session_state.channel_assignments)
while len(st.session_state.channel_assignments) < 3:
    st.session_state.channel_assignments.append(available_channels[len(st.session_state.channel_assignments)])
for channel_idx in range(3):
    if st.session_state.channel_assignments[channel_idx] not in available_channels:
        st.session_state.channel_assignments[channel_idx] = available_channels[channel_idx]
st.session_state.wall_segments = [normalize_wall(w) for w in st.session_state.wall_segments]

clamped_walls = []
for old_wall in st.session_state.wall_segments:
    wall = normalize_wall(old_wall)
    wall["x1"] = float(np.clip(wall["x1"], 0.0, room_width))
    wall["y1"] = float(np.clip(wall["y1"], 0.0, room_height))
    wall["x2"] = float(np.clip(wall["x2"], 0.0, room_width))
    wall["y2"] = float(np.clip(wall["y2"], 0.0, room_height))
    clamped_walls.append(wall)
st.session_state.wall_segments = clamped_walls

if st.session_state.selected_wall_index is not None:
    try:
        sel = int(st.session_state.selected_wall_index)
        st.session_state.selected_wall_index = sel if 0 <= sel < len(st.session_state.wall_segments) else None
    except (TypeError, ValueError):
        st.session_state.selected_wall_index = None

# ============================================================
# SIDEBAR: ROUTER COORDINATES AND CHANNELS
# ============================================================
with st.sidebar:
    st.divider()
    st.subheader("Router coordinates and channels")
    st.caption("Drag routers on the floor plan or enter coordinates here.")
    manual_positions = list(st.session_state.router_positions)
    for i in range(router_count):
        current_x, current_y = manual_positions[i]
        with st.expander(f"Router {i + 1}", expanded=(i == 0)):
            col_x, col_y = st.columns(2)
            with col_x:
                new_x = st.number_input(
                    "X (m)", min_value=0.0, max_value=float(room_width), value=float(current_x),
                    step=0.1, key=f"router_x_{i}_{room_width}_{room_height}_{st.session_state.canvas_version}",
                )
            with col_y:
                new_y = st.number_input(
                    "Y (m)", min_value=0.0, max_value=float(room_height), value=float(current_y),
                    step=0.1, key=f"router_y_{i}_{room_width}_{room_height}_{st.session_state.canvas_version}",
                )
            channel = st.selectbox(
                "Channel", available_channels,
                index=available_channels.index(st.session_state.channel_assignments[i])
                if st.session_state.channel_assignments[i] in available_channels else 0,
                key=f"router_channel_{i}_{frequency}",
            )
            st.session_state.channel_assignments[i] = int(channel)
        manual_positions[i] = (float(new_x), float(new_y))

    if manual_positions != st.session_state.router_positions:
        st.session_state.router_positions = manual_positions
        st.session_state.canvas_version += 1
        st.rerun()

# ============================================================
# SIDEBAR: WALL SELECTION AND PROPERTIES
# ============================================================
with st.sidebar:
    st.divider()
    st.subheader("Selected wall")
    st.caption("Click a wall in the floor plan to select it, or choose it here.")
    if st.session_state.wall_segments:
        wall_labels = [
            f"Wall {i + 1} · {w['material']} · {np.hypot(w['x2'] - w['x1'], w['y2'] - w['y1']):.1f} m"
            for i, w in enumerate(st.session_state.wall_segments)
        ]
        if st.session_state.get("wall_selector") != st.session_state.selected_wall_index:
            st.session_state.wall_selector = st.session_state.selected_wall_index
        selected_wall = st.selectbox(
            "Wall", options=[None] + list(range(len(wall_labels))),
            format_func=lambda idx: "Choose a wall…" if idx is None else wall_labels[idx],
            key="wall_selector",
        )
        st.session_state.selected_wall_index = selected_wall
        if selected_wall is not None:
            wall = st.session_state.wall_segments[selected_wall]
            old_material = wall["material"]
            new_material = st.selectbox(
                "Material", list(MATERIALS.keys()), index=list(MATERIALS.keys()).index(old_material),
                key=f"wall_material_{selected_wall}_{st.session_state.canvas_version}",
            )
            thickness_default = wall["thickness"]
            if new_material != old_material:
                thickness_default = MATERIALS[new_material]["reference_thickness_m"]
            new_thickness = st.number_input(
                "Thickness (meters)", min_value=0.01, max_value=1.00,
                value=float(np.clip(thickness_default, 0.01, 1.00)), step=0.01,
                key=f"wall_thickness_{selected_wall}_{new_material}_{st.session_state.canvas_version}",
            )
            door_enabled = st.checkbox(
                "Add an opening to this wall", value=wall["door_enabled"],
                key=f"wall_door_enabled_{selected_wall}_{st.session_state.canvas_version}",
            )
            door_center, door_width = wall["door_center"], wall["door_width"]
            if door_enabled:
                door_center = st.slider(
                    "Opening center along wall", 0.0, 1.0,
                    float(np.clip(door_center, 0.0, 1.0)), 0.01,
                    key=f"wall_door_center_{selected_wall}_{st.session_state.canvas_version}",
                )
                wall_length = max(float(np.hypot(wall["x2"] - wall["x1"], wall["y2"] - wall["y1"])), 0.2)
                max_opening = max(0.2, wall_length)
                door_width = st.slider(
                    "Opening width (meters)", 0.1, max_opening,
                    float(np.clip(door_width, 0.1, max_opening)), 0.1,
                    key=f"wall_door_width_{selected_wall}_{st.session_state.canvas_version}",
                )
            if (new_material != old_material or abs(new_thickness - wall["thickness"]) > 1e-9
                or door_enabled != wall["door_enabled"] or abs(door_center - wall["door_center"]) > 1e-9
                or abs(door_width - wall["door_width"]) > 1e-9):
                st.session_state.wall_segments[selected_wall] = make_wall(
                    wall["x1"], wall["y1"], wall["x2"], wall["y2"],
                    material=new_material, thickness=new_thickness, door_enabled=door_enabled,
                    door_center=door_center, door_width=door_width,
                )
                st.session_state.canvas_version += 1
                st.rerun()
            if st.button("Delete selected wall", use_container_width=True):
                st.session_state.wall_segments.pop(selected_wall)
                remaining = len(st.session_state.wall_segments)
                st.session_state.selected_wall_index = min(selected_wall, remaining - 1) if remaining else None
                st.session_state.canvas_version += 1
                st.rerun()
        if st.button("Clear all walls", use_container_width=True):
            st.session_state.wall_segments = []
            st.session_state.selected_wall_index = None
            st.session_state.canvas_version += 1
            st.rerun()
    else:
        st.info("No interior walls yet. Choose Draw wall above the floor plan to add one.")
    with st.expander("Material reference", expanded=False):
        for material, info in MATERIALS.items():
            st.markdown(
                f"<span style='color:{info['color']};font-size:20px'>━━</span> **{material}** · "
                f"{info['loss_db_per_reference_thickness']:.0f} dB at {info['reference_thickness_m']:.2f} m",
                unsafe_allow_html=True,
            )

# ============================================================
# LIVE PROPAGATION MODEL
# ============================================================
active_positions = st.session_state.router_positions[:router_count]
active_channels = st.session_state.channel_assignments[:router_count]
grid_x, grid_y = 200, 150
x = np.linspace(0.0, room_width, grid_x)
y = np.linspace(0.0, room_height, grid_y)
X, Y = np.meshgrid(x, y)

live_shadowing = None
if live_shadowing_enabled and live_shadowing_sd > 0:
    rng_live = np.random.default_rng(int(live_shadowing_seed))
    dx_live = float(x[1] - x[0]) if len(x) > 1 else 1.0
    dy_live = float(y[1] - y[0]) if len(y) > 1 else 1.0
    live_shadowing = [
        sample_shadowing_field(
            rng_live, live_shadowing_sd, X.shape, shadowing_distribution,
            spatial_mode=shadowing_spatial_mode,
            smoothing_sigma_m=shadowing_smoothing_sigma_m,
            grid_spacing_x_m=dx_live,
            grid_spacing_y_m=dy_live,
        )
        for _ in active_positions
    ]

router_power_grids, wall_crossing_grids = compute_router_power_grid(
    X, Y, active_positions, st.session_state.wall_segments,
    frequency, transmit_power, path_loss_exponent, wall_loss_scale,
    shadowing_db=live_shadowing, return_crossings=True,
)
combined_signal = combine_signal_strength(router_power_grids)
current_sinr = calculate_sinr(router_power_grids, active_channels, noise_floor_dbm)
current_stats = summarize_signal(combined_signal, threshold, X, Y, wall_crossing_grids)
no_wall_powers = compute_router_power_grid(
    X, Y, active_positions, [], frequency, transmit_power, path_loss_exponent, 1.0,
    shadowing_db=live_shadowing
)
no_wall_coverage = coverage_percentage(combine_signal_strength(no_wall_powers), threshold)
coverage = current_stats["coverage"]
uncovered = current_stats["uncovered"]

background_image_b64, canvas_width, canvas_height, plot_bounds = make_floorplan_image(
    combined_signal, X, Y, st.session_state.wall_segments, room_width, room_height,
    threshold, st.session_state.selected_wall_index,
)
plot_left, plot_right, plot_bottom, plot_top = plot_bounds

# ============================================================
# INTERACTIVE FLOOR-PLAN EDITOR
# ============================================================
st.subheader("Floor plan editor")
st.markdown(
    '<div class="section-note">Draw walls, select and reshape wall endpoints, move openings, drag routers, and undo or redo canvas edits. '
    'The heatmap updates when the floor plan or router positions change.</div>',
    unsafe_allow_html=True,
)

editor_result = floorplan_editor(
    walls=st.session_state.wall_segments,
    routers=active_positions,
    room_width=room_width,
    room_height=room_height,
    canvas_width=canvas_width,
    canvas_height=canvas_height,
    plot_left=plot_left,
    plot_right=plot_right,
    plot_top=plot_top,
    plot_bottom=plot_bottom,
    background_image=background_image_b64,
    materials=MATERIALS,
    selected_wall=st.session_state.selected_wall_index,
    key="wifi-floorplan-editor",
)

# Process each frontend event once. Keep the selected item state in sync.
if isinstance(editor_result, dict):
    event_seq = editor_result.get("seq", -1)
    if event_seq != st.session_state.last_editor_event_seq:
        st.session_state.last_editor_event_seq = event_seq
        event_type = editor_result.get("type")
        incoming_walls = [normalize_wall(w) for w in editor_result.get("walls", [])]
        incoming_routers = editor_result.get("routers", [])
        selected_from_canvas = editor_result.get("selected_wall")
        try:
            selected_from_canvas = int(selected_from_canvas) if selected_from_canvas is not None else None
        except (TypeError, ValueError):
            selected_from_canvas = None
        if selected_from_canvas is not None and not (0 <= selected_from_canvas < len(incoming_walls)):
            selected_from_canvas = None

        if event_type == "select":
            st.session_state.selected_wall_index = selected_from_canvas
            st.rerun()
        elif event_type == "change":
            safe_routers = list(st.session_state.router_positions)
            for i, point in enumerate(incoming_routers[:router_count]):
                if isinstance(point, (list, tuple)) and len(point) >= 2:
                    safe_routers[i] = (
                        float(np.clip(float(point[0]), 0.0, room_width)),
                        float(np.clip(float(point[1]), 0.0, room_height)),
                    )
            walls_changed = not walls_equal(incoming_walls, st.session_state.wall_segments)
            routers_changed = any(
                np.linalg.norm(np.asarray(safe_routers[i]) - np.asarray(st.session_state.router_positions[i])) > 0.005
                for i in range(router_count)
            )
            selection_changed = selected_from_canvas != st.session_state.selected_wall_index
            if walls_changed or routers_changed or selection_changed:
                st.session_state.wall_segments = incoming_walls
                st.session_state.router_positions = safe_routers
                st.session_state.selected_wall_index = selected_from_canvas
                st.session_state.canvas_version += 1
                st.rerun()

# ============================================================
# TOP-LEVEL LIVE SUMMARY
# ============================================================
st.divider()
st.subheader("Current network performance")
metric_cols = st.columns(4)
metric_cols[0].metric("Estimated coverage", f"{coverage:.2f}%")
metric_cols[1].metric("Uncovered area", f"{uncovered:.2f}%")
metric_cols[2].metric("Average SINR", f"{np.mean(current_sinr):.2f} dB")
metric_cols[3].metric("Minimum SINR", f"{np.min(current_sinr):.2f} dB")

with st.expander("Signal and geometry details", expanded=False):
    detail_cols = st.columns(4)
    detail_cols[0].metric("Strongest signal", f"{current_stats['strongest']:.2f} dBm")
    detail_cols[1].metric("Weakest signal", f"{current_stats['weakest']:.2f} dBm")
    detail_cols[2].metric("Center signal", f"{current_stats['center']:.2f} dBm")
    detail_cols[3].metric("Max wall crossings", str(current_stats["max_wall_crossings"]))
    st.write(f"Edge coverage: **{current_stats['edge_coverage']:.2f}%** · Corner coverage: **{current_stats['corner_coverage']:.0f}%** · Mean corner signal: **{current_stats['corner_mean']:.2f} dBm**")
    st.write(f"Coverage without interior walls: **{no_wall_coverage:.2f}%** · Reduction from walls: **{no_wall_coverage - coverage:+.2f} percentage points**")
    free_space_radius = 10.0 ** (
        (transmit_power - reference_path_loss_db(frequency) - threshold)
        / (10.0 * path_loss_exponent)
    )
    st.write(f"Approximate free-space coverage radius at the selected threshold: **{free_space_radius:.1f} m** (ignores walls and interference).")
    st.write(f"Thermal noise: **{thermal_noise_dbm:.2f} dBm** · Receiver noise floor: **{noise_floor_dbm:.2f} dBm**")

summary_left, summary_right = st.columns(2)
with summary_left:
    st.markdown("**Router locations and channels**")
    for i, (rx, ry) in enumerate(active_positions):
        st.write(f"Router {i + 1}: X = {rx:.2f} m · Y = {ry:.2f} m · Channel {active_channels[i]}")
with summary_right:
    st.markdown("**Floor-plan summary**")
    st.write(f"Interior wall segments: {len(st.session_state.wall_segments)}")
    st.write(f"Building area: {room_width * room_height:.1f} m²")
    st.write(f"Frequency: {frequency / 1000:.1f} GHz · Bandwidth: {bandwidth_mhz} MHz")

# ============================================================
# ADVANCED ANALYSIS TABS
# ============================================================
tab_performance, tab_sinr, tab_optimizer, tab_validation, tab_experiments, tab_model = st.tabs([
    "Performance analysis", "SINR and channels", "Router optimization",
    "Robustness testing", "Model experiments", "Model details",
])

with tab_performance:
    st.subheader("Coverage analysis")
    st.caption("The contour marks the selected RSSI coverage threshold. The signal model combines the strongest received router signal at each point.")
    fig_cov, ax_cov = plt.subplots(figsize=(9, 4.8))
    heat = ax_cov.imshow(combined_signal, extent=[0, room_width, 0, room_height], origin="lower",
                         cmap="RdYlGn", vmin=-100, vmax=-30, aspect="auto")
    if np.min(combined_signal) <= threshold <= np.max(combined_signal):
        ax_cov.contour(X, Y, combined_signal, levels=[threshold], colors="black", linewidths=1.4)
    for wall in st.session_state.wall_segments:
        ax_cov.plot([wall["x1"], wall["x2"]], [wall["y1"], wall["y2"]],
                    color=MATERIALS[wall["material"]]["color"], linewidth=max(2, wall["thickness"] * 20))
    ax_cov.scatter([p[0] for p in active_positions], [p[1] for p in active_positions],
                   marker="^", s=90, edgecolors="black", linewidths=0.8, label="Routers")
    ax_cov.set_xlim(0, room_width); ax_cov.set_ylim(0, room_height)
    ax_cov.set_xlabel("X (meters)"); ax_cov.set_ylabel("Y (meters)")
    ax_cov.legend(loc="upper right")
    fig_cov.tight_layout()
    st.pyplot(fig_cov, use_container_width=True)
    plt.close(fig_cov)

    coverage_levels = st.multiselect("Additional coverage thresholds (dBm)", [-90, -80, -70, -60, -50],
                                     default=[-80, -70, -60])
    if coverage_levels:
        rows = [{"Threshold (dBm)": level, "Covered area (%)": round(coverage_percentage(combined_signal, level), 2)}
                for level in coverage_levels]
        st.dataframe(rows, use_container_width=True, hide_index=True)

with tab_sinr:
    st.subheader("Signal-to-interference-plus-noise ratio")
    st.caption("The serving router is the router with the strongest received signal. Other routers on the same channel contribute interference; different listed channels are treated as non-overlapping for this simplified model.")
    sinr_cols = st.columns(5)
    sinr_cols[0].metric("Average SINR", f"{np.mean(current_sinr):.2f} dB")
    sinr_cols[1].metric("Minimum SINR", f"{np.min(current_sinr):.2f} dB")
    sinr_cols[2].metric("Area ≥ 5 dB", f"{np.mean(current_sinr >= 5) * 100:.2f}%")
    sinr_cols[3].metric("Area ≥ 10 dB", f"{np.mean(current_sinr >= 10) * 100:.2f}%")
    sinr_cols[4].metric("Area ≥ 20 dB", f"{np.mean(current_sinr >= 20) * 100:.2f}%")
    fig_sinr, ax_sinr = plt.subplots(figsize=(9, 4.8))
    im = ax_sinr.imshow(current_sinr, extent=[0, room_width, 0, room_height], origin="lower",
                        cmap="viridis", vmin=0, vmax=50, aspect="auto")
    fig_sinr.colorbar(im, ax=ax_sinr, label="SINR (dB)")
    for wall in st.session_state.wall_segments:
        ax_sinr.plot([wall["x1"], wall["x2"]], [wall["y1"], wall["y2"]],
                     color=MATERIALS[wall["material"]]["color"], linewidth=max(2, wall["thickness"] * 20))
    ax_sinr.scatter([p[0] for p in active_positions], [p[1] for p in active_positions],
                    marker="^", s=80, edgecolors="black")
    ax_sinr.set_xlim(0, room_width); ax_sinr.set_ylim(0, room_height)
    ax_sinr.set_xlabel("X (meters)"); ax_sinr.set_ylabel("Y (meters)")
    fig_sinr.tight_layout()
    st.pyplot(fig_sinr, use_container_width=True)
    plt.close(fig_sinr)

    st.markdown("**Same-channel versus separate-channel comparison**")
    same_channel_sinr = calculate_sinr(router_power_grids, [available_channels[0]] * router_count, noise_floor_dbm)
    split_channels = available_channels[:router_count]
    separate_channel_sinr = calculate_sinr(router_power_grids, split_channels, noise_floor_dbm)
    comparison = [
        {"Assignment": "All routers on channel 1", "Mean SINR (dB)": f"{np.mean(same_channel_sinr):.2f}",
         "Minimum SINR (dB)": f"{np.min(same_channel_sinr):.2f}",
         "Area ≥ 10 dB (%)": f"{np.mean(same_channel_sinr >= 10) * 100:.2f}"},
        {"Assignment": f"Separate channels {tuple(split_channels)}", "Mean SINR (dB)": f"{np.mean(separate_channel_sinr):.2f}",
         "Minimum SINR (dB)": f"{np.min(separate_channel_sinr):.2f}",
         "Area ≥ 10 dB (%)": f"{np.mean(separate_channel_sinr >= 10) * 100:.2f}"},
    ]
    st.dataframe(comparison, use_container_width=True, hide_index=True)

    st.markdown("**Channel assignment search**")
    st.write(f"Current channels: {tuple(active_channels)}")
    if st.button("Find best channel assignment", key="find_channels"):
        with st.spinner("Evaluating channel combinations…"):
            best_channels, best_map, best_average = channel_search(router_power_grids, noise_floor_dbm, available_channels)
        st.session_state.best_channel_result = {
            "channels": best_channels, "average": best_average,
            "minimum": float(np.min(best_map)),
            "above_10": float(np.mean(best_map >= 10) * 100),
        }
    if st.session_state.get("best_channel_result"):
        best = st.session_state.best_channel_result
        st.success(f"Best tested assignment: {best['channels']} · mean SINR {best['average']:.2f} dB · minimum {best['minimum']:.2f} dB")
        if st.button("Apply recommended channels", key="apply_best_channels"):
            for i, channel in enumerate(best["channels"]):
                st.session_state.channel_assignments[i] = int(channel)
            st.rerun()

with tab_optimizer:
    st.subheader("Automatic router placement")
    st.write(
        "The optimizer first finds a strong location for one router, then adds "
        "the remaining routers where they improve the overall network. It "
        "then refines each router's position while holding the others fixed, "
        "testing different update orders to reduce dependence on router order."
    )

    objective = st.radio(
        "Optimization objective", ["coverage", "SINR"], horizontal=True,
        format_func=lambda value: "Maximize coverage" if value == "coverage" else "Maximize average SINR",
        key="optimization_objective",
    )
    optimize_channels_too = st.checkbox(
        "Also optimize channel assignments after placement", value=True,
        key="optimize_channels_too",
    )

    settings_col1, settings_col2 = st.columns(2)
    with settings_col1:
        resolution_label = st.selectbox(
            "Candidate grid resolution",
            ["Fast (7 × 5)", "Balanced (9 × 7)", "Detailed (13 × 9)"],
            index=1,
            key="optimizer_resolution",
        )
    with settings_col2:
        refinement_rounds = st.slider(
            "Coordinate-descent rounds", 1, 4, 2,
            help="More rounds allow additional refinement but require more evaluations.",
            key="optimizer_rounds",
        )

    resolution_options = {
        "Fast (7 × 5)": (7, 5),
        "Balanced (9 × 7)": (9, 7),
        "Detailed (13 × 9)": (13, 9),
    }
    candidate_cols, candidate_rows = resolution_options[resolution_label]

    if st.button("Optimize router positions and channels", type="primary", key="run_optimizer"):
        with st.spinner("Running greedy placement and multi-order refinement…"):
            result = optimize_router_positions(
                active_positions,
                st.session_state.wall_segments,
                room_width,
                room_height,
                frequency,
                transmit_power,
                path_loss_exponent,
                threshold,
                wall_loss_scale,
                active_channels,
                noise_floor_dbm,
                objective=objective,
                candidate_cols=candidate_cols,
                candidate_rows=candidate_rows,
                refinement_rounds=refinement_rounds,
            )

            if result is not None:
                result["channels"] = tuple(active_channels)

                if optimize_channels_too:
                    opt_x = np.linspace(0.0, room_width, 100)
                    opt_y = np.linspace(0.0, room_height, 75)
                    opt_X, opt_Y = np.meshgrid(opt_x, opt_y)
                    opt_powers = compute_router_power_grid(
                        opt_X, opt_Y, result["positions"],
                        st.session_state.wall_segments, frequency,
                        transmit_power, path_loss_exponent, wall_loss_scale,
                    )
                    opt_channels, opt_sinr_map, opt_mean_sinr = channel_search(
                        opt_powers, noise_floor_dbm, available_channels
                    )
                    result["channels"] = opt_channels
                    result["optimized_channel_sinr"] = opt_mean_sinr

                st.session_state.optimization_result = result
            else:
                st.session_state.optimization_result = None
                st.warning(
                    "The optimizer could not find enough valid router locations. "
                    "Check that the floor plan has sufficient open space and that "
                    "the requested routers can be separated."
                )

    result = st.session_state.optimization_result
    if result:
        st.markdown("**Optimization result**")
        result_cols = st.columns(3)
        result_cols[0].metric("Coverage before", f"{result['before_coverage']:.2f}%")
        result_cols[1].metric(
            "Coverage after", f"{result['after_coverage']:.2f}%",
            delta=f"{result['after_coverage'] - result['before_coverage']:+.2f} pp",
        )
        result_cols[2].metric(
            "Objective score", f"{result['after_score']:.2f}",
            delta=f"{result['after_score'] - result['before_score']:+.2f}",
        )

        st.write(f"**Method:** {result['method']}")
        st.write(f"**Update orders tested:** {result['orders_tested']}")
        st.write(f"**Refinement rounds:** {result['refinement_rounds']}")
        st.write(f"**Unique layouts evaluated:** {result['evaluations']:,}")
        for i, point in enumerate(result["positions"]):
            st.write(f"Router {i + 1}: **({point[0]:.2f}, {point[1]:.2f}) m**")
        st.write(f"Recommended channels: **{result.get('channels', tuple(active_channels))}**")
        if "optimized_channel_sinr" in result:
            st.write(f"Mean SINR after channel search: **{result['optimized_channel_sinr']:.2f} dB**")

        if st.button("Apply optimized layout and channels", type="primary", key="apply_optimized_layout"):
            for i, point in enumerate(result["positions"]):
                st.session_state.router_positions[i] = tuple(point)
            for i, channel in enumerate(result.get("channels", active_channels)):
                st.session_state.channel_assignments[i] = int(channel)
            st.session_state.canvas_version += 1
            st.rerun()
    else:
        st.info("Run the optimizer to compare the current layout with a greedy and refined layout.")

with tab_validation:
    st.subheader("Statistical robustness testing")
    spatial_description = (
        f"Gaussian-smoothed fields (sigma = {shadowing_smoothing_sigma_m:.2f} m)"
        if shadowing_spatial_mode == "Gaussian-smoothed (spatially correlated)"
        else "independent point-by-point fields"
    )
    st.caption(
        f"Each trial draws a new {shadowing_distribution.lower()} shadowing field using {spatial_description}. "
        "The selected distribution and spatial pattern are used for both the live heatmap and robustness trials. "
        "Spatial smoothing is a simplified correlation model, not a calibrated indoor channel model."
    )
    validation_cols = st.columns(3)
    with validation_cols[0]:
        validation_trials = st.slider("Number of trials", 5, 50, 20, 5, key="validation_trials")
    with validation_cols[1]:
        validation_sd = st.slider("Shadowing standard deviation (dB)", 0.0, 10.0, 4.0, 0.5,
                                  key="validation_sd")
    with validation_cols[2]:
        validation_seed = st.number_input("Random seed", min_value=0, max_value=999999,
                                           value=2026, step=1, key="validation_seed")
    if st.button("Run robustness trials", type="primary", key="run_validation"):
        with st.spinner(f"Running {validation_trials} trials for 1, 2, and 3 routers…"):
            comparisons = {}
            all_positions = st.session_state.router_positions
            for count in (1, 2, 3):
                comparisons[count] = run_monte_carlo(
                    all_positions[:count], st.session_state.wall_segments, room_width, room_height,
                    frequency, transmit_power, path_loss_exponent, threshold, wall_loss_scale,
                    st.session_state.channel_assignments[:count], noise_floor_dbm,
                    validation_sd, validation_trials, int(validation_seed),
                    distribution=shadowing_distribution,
                    spatial_mode=shadowing_spatial_mode,
                    smoothing_sigma_m=shadowing_smoothing_sigma_m,
                )
        st.session_state.validation_result = {
            "comparisons": comparisons, "trials": validation_trials,
            "sd": validation_sd, "seed": int(validation_seed),
            "distribution": shadowing_distribution,
            "spatial_mode": shadowing_spatial_mode,
            "smoothing_sigma_m": float(shadowing_smoothing_sigma_m),
        }
    validation = st.session_state.validation_result
    if validation:
        saved_pattern = validation.get("spatial_mode", "Independent random")
        saved_sigma = validation.get("smoothing_sigma_m", 1.0)
        pattern_text = (
            f"Gaussian-smoothed, sigma {saved_sigma:.2f} m"
            if saved_pattern == "Gaussian-smoothed (spatially correlated)"
            else "independent"
        )
        st.caption(
            f"Showing saved results from {validation.get('distribution', 'Gaussian (normal)')} "
            f"{pattern_text} shadowing ({validation['trials']} trials, SD {validation['sd']:.1f} dB). "
            "Run the test again to use changed settings."
        )
        comparison_rows = []
        for count in (1, 2, 3):
            values = validation["comparisons"][count]
            comparison_rows.append({
                "Routers": count,
                "Mean coverage (%)": f"{np.mean(values['coverage']):.2f}",
                "Coverage SD (pp)": f"{np.std(values['coverage'], ddof=1):.2f}",
                "Best coverage (%)": f"{np.max(values['coverage']):.2f}",
                "Worst coverage (%)": f"{np.min(values['coverage']):.2f}",
                "Mean SINR (dB)": f"{np.mean(values['mean_sinr']):.2f}",
                "Mean minimum SINR (dB)": f"{np.mean(values['min_sinr']):.2f}",
            })
        st.dataframe(comparison_rows, use_container_width=True, hide_index=True)
        fig_val, ax_val = plt.subplots(figsize=(8, 4))
        box_data = [validation["comparisons"][n]["coverage"] for n in (1, 2, 3)]
        ax_val.boxplot(box_data, showmeans=True)
        ax_val.set_xticks([1, 2, 3])
        ax_val.set_xticklabels(["1 router", "2 routers", "3 routers"])
        ax_val.set_ylabel("Coverage (%)")
        ax_val.set_title("Coverage variation across shadowing trials")
        ax_val.grid(axis="y", alpha=0.25)
        fig_val.tight_layout()
        st.pyplot(fig_val, use_container_width=True)
        plt.close(fig_val)

        csv_buffer = StringIO()
        writer = csv.writer(csv_buffer)
        writer.writerow(["routers", "trial", "coverage_percent", "mean_sinr_db", "minimum_sinr_db"])
        for count in (1, 2, 3):
            values = validation["comparisons"][count]
            for idx in range(len(values["coverage"])):
                writer.writerow([count, idx + 1, values["coverage"][idx],
                                 values["mean_sinr"][idx], values["min_sinr"][idx]])
        st.download_button("Download trial results (CSV)", csv_buffer.getvalue(),
                           file_name="wifi_robustness_trials.csv", mime="text/csv")
    else:
        st.info("Run the trial analysis to compare one-, two-, and three-router configurations.")

with tab_experiments:
    st.subheader("Frequency-band comparison")
    st.write("Compare 2.4 GHz and 5 GHz using the same room, walls, router positions, and radio assumptions.")
    if st.button("Compare frequency bands", key="compare_frequency"):
        with st.spinner("Calculating both frequency bands…"):
            comparison = {}
            for freq in (2400, 5000):
                freq_powers = compute_router_power_grid(
                    X, Y, active_positions, st.session_state.wall_segments,
                    freq, transmit_power, path_loss_exponent, wall_loss_scale,
                )
                freq_signal = combine_signal_strength(freq_powers)
                freq_channels = CHANNEL_SETS[freq][:router_count]
                freq_sinr = calculate_sinr(freq_powers, freq_channels, noise_floor_dbm)
                comparison[freq] = {
                    "coverage": coverage_percentage(freq_signal, threshold),
                    "weakest": float(np.min(freq_signal)),
                    "strongest": float(np.max(freq_signal)),
                    "average_sinr": float(np.mean(freq_sinr)),
                }
        st.session_state.frequency_result = comparison
    if st.session_state.frequency_result:
        freq_rows = []
        for freq in (2400, 5000):
            row = st.session_state.frequency_result[freq]
            freq_rows.append({"Band": f"{freq / 1000:.1f} GHz",
                              "Coverage (%)": f"{row['coverage']:.2f}",
                              "Strongest (dBm)": f"{row['strongest']:.2f}",
                              "Weakest (dBm)": f"{row['weakest']:.2f}",
                              "Mean SINR (dB)": f"{row['average_sinr']:.2f}"})
        st.dataframe(freq_rows, use_container_width=True, hide_index=True)
    else:
        st.info("Run the comparison to see the effect of frequency on this floor plan.")

    st.divider()
    st.subheader("Wall attenuation sensitivity")
    st.write("This experiment scales every wall's attenuation while keeping its material, thickness, opening, and router layout fixed.")
    if st.button("Run wall attenuation sensitivity", key="wall_sensitivity"):
        sensitivity = {}
        for factor in (0.5, 1.0, 1.5, 2.0):
            test_powers = compute_router_power_grid(
                X, Y, active_positions, st.session_state.wall_segments,
                frequency, transmit_power, path_loss_exponent, factor,
            )
            sensitivity[factor] = coverage_percentage(combine_signal_strength(test_powers), threshold)
        st.session_state.wall_sensitivity_result = sensitivity
    if st.session_state.get("wall_sensitivity_result"):
        sens = st.session_state.wall_sensitivity_result
        rows = [{"Wall loss scale": f"{k:.1f}×", "Coverage (%)": f"{v:.2f}"}
                for k, v in sens.items()]
        st.dataframe(rows, use_container_width=True, hide_index=True)

    if st.button("Compare material-only and thickness-aware wall loss", key="compare_thickness_models"):
        reference_walls = []
        for wall in st.session_state.wall_segments:
            reference_wall = dict(wall)
            reference_wall["thickness"] = MATERIALS[wall["material"]]["reference_thickness_m"]
            reference_walls.append(reference_wall)
        reference_powers = compute_router_power_grid(
            X, Y, active_positions, reference_walls, frequency,
            transmit_power, path_loss_exponent, wall_loss_scale,
        )
        actual_powers = compute_router_power_grid(
            X, Y, active_positions, st.session_state.wall_segments, frequency,
            transmit_power, path_loss_exponent, wall_loss_scale,
        )
        st.session_state.thickness_model_result = {
            "material_only": coverage_percentage(combine_signal_strength(reference_powers), threshold),
            "thickness_aware": coverage_percentage(combine_signal_strength(actual_powers), threshold),
        }
    if st.session_state.get("thickness_model_result"):
        model_result = st.session_state.thickness_model_result
        st.dataframe([
            {"Wall model": "Material-only reference thickness", "Coverage (%)": f"{model_result['material_only']:.2f}"},
            {"Wall model": "Actual wall thickness", "Coverage (%)": f"{model_result['thickness_aware']:.2f}"},
        ], use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Path-loss exponent sensitivity")
    if st.button("Run path-loss exponent experiment", key="pathloss_sensitivity"):
        exponent_results = {}
        for exponent_value in (2.0, 3.0, 3.5, 4.0):
            test_powers = compute_router_power_grid(
                X, Y, active_positions, st.session_state.wall_segments,
                frequency, transmit_power, exponent_value, wall_loss_scale,
            )
            exponent_results[exponent_value] = coverage_percentage(
                combine_signal_strength(test_powers), threshold
            )
        st.session_state.pathloss_sensitivity_result = exponent_results
    if st.session_state.get("pathloss_sensitivity_result"):
        exponent_rows = [{"Path-loss exponent": f"{k:.1f}", "Coverage (%)": f"{v:.2f}"}
                         for k, v in st.session_state.pathloss_sensitivity_result.items()]
        st.dataframe(exponent_rows, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Building size and router-count comparison")
    st.caption("The current floor plan is scaled proportionally to create compact, current-size, and expanded scenarios. Wall geometry and router positions scale with the room; wall materials and thicknesses remain unchanged.")
    benchmark_cols = st.columns(2)
    with benchmark_cols[0]:
        size_trials = st.slider("Trials per scenario", 5, 30, 10, 5, key="size_benchmark_trials")
    with benchmark_cols[1]:
        size_shadowing_sd = st.slider("Shadowing SD (dB)", 0.0, 10.0, 4.0, 0.5, key="size_benchmark_sd")
    if st.button("Compare building sizes and router counts", key="size_benchmark"):
        benchmark = {}
        size_scenarios = [("Small (0.75×)", 0.75), ("Medium (1.00×)", 1.0), ("Large (1.25×)", 1.25)]
        base_positions = st.session_state.router_positions
        base_walls = st.session_state.wall_segments
        for size_label, factor in size_scenarios:
            scaled_walls = [
                make_wall(
                    w["x1"] * factor, w["y1"] * factor,
                    w["x2"] * factor, w["y2"] * factor,
                    material=w["material"], thickness=w["thickness"],
                    door_enabled=w["door_enabled"], door_center=w["door_center"],
                    door_width=w["door_width"] * factor,
                )
                for w in base_walls
            ]
            scaled_positions = [(x0 * factor, y0 * factor) for x0, y0 in base_positions]
            scenario_rows = {}
            for count in (1, 2, 3):
                scenario_rows[count] = run_monte_carlo(
                    scaled_positions[:count], scaled_walls,
                    room_width * factor, room_height * factor,
                    frequency, transmit_power, path_loss_exponent, threshold,
                    wall_loss_scale, st.session_state.channel_assignments[:count],
                    noise_floor_dbm, size_shadowing_sd, size_trials,
                    seed=3000 + int(factor * 100),
                    distribution=shadowing_distribution,
                    spatial_mode=shadowing_spatial_mode,
                    smoothing_sigma_m=shadowing_smoothing_sigma_m,
                )
            benchmark[size_label] = scenario_rows
        st.session_state.building_size_benchmark = {
            "results": benchmark, "trials": size_trials, "sd": size_shadowing_sd,
            "distribution": shadowing_distribution,
            "spatial_mode": shadowing_spatial_mode,
            "smoothing_sigma_m": float(shadowing_smoothing_sigma_m),
        }
    if st.session_state.get("building_size_benchmark"):
        benchmark = st.session_state.building_size_benchmark
        size_rows = []
        for size_label in ("Small (0.75×)", "Medium (1.00×)", "Large (1.25×)"):
            for count in (1, 2, 3):
                data = benchmark["results"][size_label][count]
                size_rows.append({
                    "Building": size_label,
                    "Routers": count,
                    "Mean coverage (%)": f"{np.mean(data['coverage']):.2f}",
                    "Coverage SD (pp)": f"{np.std(data['coverage'], ddof=1):.2f}",
                    "Best (%)": f"{np.max(data['coverage']):.2f}",
                    "Worst (%)": f"{np.min(data['coverage']):.2f}",
                    "Mean SINR (dB)": f"{np.mean(data['mean_sinr']):.2f}",
                })
        st.dataframe(size_rows, use_container_width=True, hide_index=True)

with tab_model:
    st.subheader("Model assumptions and interpretation")
    st.markdown(
        """
**Signal propagation.** Received power is estimated with a logarithmic path-loss model. The selected path-loss exponent controls how quickly signal strength decreases with distance.

**Building materials.** Each wall crossing adds an illustrative material loss scaled by wall thickness. An enabled opening removes that wall's attenuation for rays crossing the opening.

**Shadowing.** Random shadowing is added in dB using the selected underlying distribution. The spatial pattern can be independent point-by-point noise or a Gaussian-smoothed field. Gaussian smoothing creates spatially correlated regions in which nearby locations tend to have similar shadowing values. The smoothed field is re-centered and rescaled to preserve the selected standard deviation. This is a simplified spatial-correlation model, not a site-calibrated indoor channel model.

**Noise and SINR.** Thermal noise is calculated from Boltzmann's constant, temperature, and bandwidth, then receiver noise figure is added. The strongest received router is selected as the serving router. Other routers on the same configured channel are treated as interference.

**Channel simplification.** The app uses 2.4 GHz channels 1, 6, and 11, and representative 5 GHz channel groups 36, 100, and 149. The selected options are treated as mutually non-overlapping for this model; actual overlap depends on channel width, regulatory domain, and device configuration.

**Limitations.** The model does not currently calculate diffraction, reflections, multipath fading, antenna directionality, furniture attenuation, or site-calibrated material parameters. It should be used for comparative planning and experimentation, not as a guarantee of real-world coverage.
        """
    )
    st.markdown("**Current parameters**")
    parameter_rows = [
        {"Parameter": "Frequency", "Value": f"{frequency / 1000:.1f} GHz"},
        {"Parameter": "Transmit power", "Value": f"{transmit_power} dBm"},
        {"Parameter": "Path-loss exponent", "Value": f"{path_loss_exponent:.1f}"},
        {"Parameter": "Coverage threshold", "Value": f"{threshold} dBm"},
        {"Parameter": "Bandwidth", "Value": f"{bandwidth_mhz} MHz"},
        {"Parameter": "Temperature", "Value": f"{temperature_k} K"},
        {"Parameter": "Noise figure", "Value": f"{noise_figure_db:.1f} dB"},
        {"Parameter": "Receiver noise floor", "Value": f"{noise_floor_dbm:.2f} dBm"},
        {"Parameter": "Wall attenuation scale", "Value": f"{wall_loss_scale:.1f}×"},
    ]
    st.dataframe(parameter_rows, use_container_width=True, hide_index=True)

st.caption(
    "Results are estimates from a simplified indoor propagation model. Material losses and channel assumptions are illustrative; "
    "validate important placement decisions with measurements in the actual building."
)
