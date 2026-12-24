from __future__ import annotations

import math
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_yaml(rel_path: str) -> dict:
    return yaml.safe_load((REPO_ROOT / rel_path).read_text(encoding="utf-8"))


def test_layer0_tracks_2027_rule_compliance():
    cfg = _load_yaml("configs/layer0_tracks_2027.yaml")
    cam = _load_yaml("configs/camera_vcm_ar0234_s83.yaml")

    assert (
        cfg["rule_baseline"]["driverless_supplement"]["document"] == "FSAE_Driverless_2027_V1.pdf"
    )
    assert cfg["rule_baseline"]["main_rules"]["document"] == "FSAE_Rules_2027_V1.pdf"

    bounds = cfg["autocross_trackdrive_rule_bounds"]
    small_w = cfg["cone_specs"]["small_cone_footprint_m"][0]
    assert small_w == 0.228
    assert bounds["max_straight_length_m"] == 80.0
    assert bounds["min_clear_width_m"] == 3.0
    assert bounds["engineering_clear_width_range_m"] == [3.0, 4.5]
    assert bounds["min_outside_turning_diameter_m"] == 9.0
    assert bounds["lap_length_range_m"] == [200.0, 500.0]
    assert bounds["min_avg_speed_laps_1_to_3_mps"] == 2.5
    assert bounds["min_avg_speed_laps_4_to_10_mps"] == 3.5

    # Camera parameters stay consistent with camera YAML source of truth.
    sensor = cfg["sensor"]
    assert sensor["model"] == cam["model"]
    assert sensor["horizontal_fov_deg"] == cam["manufacturer_specs"]["fov_full_deg"]["horizontal"]
    assert sensor["sampling_rate_hz"] == 30.0
    assert sensor["range_assumptions_m"]["r_min"] == 1.5
    assert sensor["range_assumptions_m"]["r_max_nominal"] == 20.0
    assert sensor["first_edition_simplifications"]["dropout_enabled"] is False

    # Noise scenario invariants (D section).
    noise = cfg["noise_scenarios"]
    assert noise["primary_observation_model"] == "cartesian"
    odom = noise["odometry"]
    ds_nom = 10.0 / 30.0
    dt_nom = 1.0 / 30.0
    assert math.isclose(
        odom["nominal_step_30hz_10mps_std_xy_yaw"][0],
        odom["sigma_x_rw_m_per_sqrt_m"] * math.sqrt(ds_nom),
    )
    assert math.isclose(
        odom["nominal_step_30hz_10mps_std_xy_yaw"][1],
        odom["sigma_y_rw_m_per_sqrt_m"] * math.sqrt(ds_nom),
    )
    assert math.isclose(
        odom["nominal_step_30hz_10mps_std_xy_yaw"][2],
        odom["sigma_psi_rw_rad_per_sqrt_s"] * math.sqrt(dt_nom),
    )
    bev = noise["observation_modes"]["distance_dependent_cartesian"]
    sx_c0, sx_c1, sx_c2 = bev["sigma_x_coeffs"]
    sy_c0, sy_c1, sy_c2 = bev["sigma_y_coeffs"]
    assert sx_c0 > 0.0 and sx_c2 > 0.0 and sx_c1 >= 0.0
    assert sy_c0 > 0.0 and sy_c2 > 0.0 and sy_c1 >= 0.0

    # Tier 1: curvature isolation tracks with entry straight + constant arc.
    t1 = cfg["tracks"]["tier1_curvature_isolation"]
    shared = t1["shared_defaults"]
    assert math.isclose(shared["centerline_cone_width_m"] - small_w, shared["clear_width_m"])
    w_min, w_max = bounds["engineering_clear_width_range_m"]
    assert w_min <= shared["clear_width_m"] <= w_max
    assert shared["speed_mps"] >= 10.0
    assert shared["pose_rate_hz"] == 30.0
    assert shared["cone_spacing_m"] == 3.5
    assert shared["cone_placement_mode"] == "centerline_arclength"
    arc_len = shared["arc_length_m"]
    total_len = shared["total_length_m"]
    assert math.isclose(shared["entry_straight_m"] + arc_len, total_len)

    for variant in t1["variants"]:
        radius = variant["centerline_radius_m"]
        kappa = variant["curvature_inv_m"]
        if radius is None:
            assert kappa == 0.0
            assert total_len <= bounds["max_straight_length_m"]
            continue
        assert math.isclose(abs(kappa), 1.0 / radius, rel_tol=1e-12)
        inner_r = radius - shared["centerline_cone_width_m"] / 2.0
        outside_d = 2.0 * (radius + shared["centerline_cone_width_m"] / 2.0)
        assert inner_r > 0.0
        assert outside_d >= bounds["min_outside_turning_diameter_m"]
        assert arc_len < 2.0 * math.pi * radius

    sparse_s0 = t1["sparse_straight_comparison"]
    assert sparse_s0["cone_spacing_m"] == 6.0
    assert sparse_s0["total_length_m"] == total_len

    # Tier 2 official layouts: D.9.1 Acceleration & D.10.1 / DD.4.3 Skidpad.
    t2_off = cfg["tracks"]["tier2_official_2027_layouts"]
    accel = t2_off["rule_accel_2027"]
    assert accel["course_length_m"] == 75.0
    assert accel["min_clear_width_m"] == 4.9
    assert math.isclose(accel["centerline_cone_width_m"] - small_w, accel["min_clear_width_m"])
    assert accel["cone_spacing_m"] == 6.0

    skidpad = t2_off["rule_skidpad_2027"]
    assert skidpad["circle_centers_apart_m"] == 18.25
    assert skidpad["inner_circle_diameter_m"] == 15.25
    assert skidpad["outer_circle_diameter_m"] == 21.25
    assert skidpad["driving_path_width_m"] == 3.0
    assert math.isclose(
        skidpad["centerline_radius_m"],
        0.25 * (skidpad["inner_circle_diameter_m"] + skidpad["outer_circle_diameter_m"]),
    )
    assert skidpad["inner_circle_cones_each"] == 17
    assert skidpad["outer_circle_cones_each"] == 13

    # Tier 3 holdout track complies with DD.4.4.1 & DD.4.6.3.
    t3 = cfg["tracks"]["tier3_holdout_track"]
    lap_min, lap_max = bounds["lap_length_range_m"]
    assert lap_min <= t3["target_lap_length_m"] <= lap_max
    assert t3["max_straight_length_m"] <= bounds["max_straight_length_m"]
    t3_w_min, t3_w_max = t3["clear_width_range_m"]
    assert t3_w_min >= bounds["min_clear_width_m"] and t3_w_max <= w_max
    assert 2.0 * t3["min_centerline_radius_m"] >= bounds["min_required_turning_diameter_m"]
    assert (
        t3["speed_profiles"]["constant_exploration"]["speed_mps"]
        >= bounds["min_avg_speed_laps_1_to_3_mps"]
    )
    assert (
        t3["speed_profiles"]["curvature_limited"]["min_speed_mps"]
        >= bounds["min_avg_speed_laps_4_to_10_mps"]
    )


def test_e4_design():
    cfg = _load_yaml("configs/layer0_tracks_2027.yaml")
    bounds = cfg["autocross_trackdrive_rule_bounds"]
    design = cfg["tracks"]["tier2_design"]
    cases = cfg["tracks"]["tier2_canonical_elements"]
    assert design["primary_cases"] == ["E4-A", "E4-B", "E4-C", "E4-D"]
    assert design["stress_cases"] == ["E4-X1", "E4-X2"]
    assert [c["case"] for c in cases] == design["primary_cases"] + design["stress_cases"]
    assert design["first_turn_signs"] == [1, -1]
    assert design["primary_diameter_basis"] == "centerline"
    assert bounds["min_required_turning_diameter_m"] == 9
    for c in cases:
        name = c["case"]
        width = c["clear_width_m"]
        assert all("DD.4.4.1." + letter in c["rule_refs"] for letter in "abcd")
        assert width >= bounds["min_clear_width_m"]
        assert math.isclose(c["centerline_cone_width_m"], width + 0.228)
        assert c["cone_spacing_m"] == 3.5 and c["pose_rate_hz"] == 30
        for key, value in c.items():
            if key.endswith("straight_m"):
                assert 0 < value <= bounds["max_straight_length_m"]
        if name in ("E4-C", "E4-X2"):
            assert c["curvature_profile"] == "linear_in_arclength"
            start, end = c["curvature_start_inv_m"], c["curvature_end_inv_m"]
            assert 0 < start < end
            angle = math.degrees(c["arc_length_m"] * (start + end) / 2)
            assert math.isclose(angle, c["turn_angle_deg"])
            assert math.isclose(angle, 135 if name == "E4-C" else math.degrees(4.375))
            radius = 1 / end
        elif name == "E4-D":
            assert [a["signed_angle_deg"] for a in c["arcs"]] == [45, -90, 45]
            radius = min(a["radius_m"] for a in c["arcs"])
        else:
            radius = c["centerline_radius_m"]
            if name == "E4-B":
                assert c["turn_signs"] == [1, -1] and c["arc_angle_deg"] == 60
                assert c["transition_straight_m"] == 4
            else:
                assert c["turn_angle_deg"] == 180
                assert 2 * radius + width >= bounds["min_outside_turning_diameter_m"]
        assert radius > c["centerline_cone_width_m"] / 2
        if name == "E4-X1":
            assert 2 * radius + width == 9 and 2 * radius == 6
        else:
            assert 2 * radius >= bounds["min_required_turning_diameter_m"]
        limit = design["max_lateral_accel_mps2"]
        if name == "E4-B":
            speed = c["speed_mps"]
            assert speed == 10 and speed**2 / radius <= limit
        else:
            profile = c["speed_profile"]
            assert profile["max_lateral_accel_mps2"] == limit
            speed = profile["min_corner_speed_mps"]
            assert math.isclose(
                speed, min(profile["straight_speed_mps"], math.sqrt(limit * radius))
            )
        print(name, "minimum radius m", radius, "corner m/s", speed)
