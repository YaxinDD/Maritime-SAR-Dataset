#!/usr/bin/env python3
"""
Generate 16 drift-based SAR demand points for each of eight South China Sea
historical accident scenarios.

Dependencies:
    pip install pyproj openpyxl pandas matplotlib

The script writes:
    SAR_16_demand_points_8_scenarios.xlsx
    drift_Ins-1.png ... drift_Ins-8.png
"""
import math
import random
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from pyproj import CRS, Transformer, Geod
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

CASES = [
    dict(case="Ins-1", typ=4, lon=108.99, lat=20.86, wind_speed=6.45, wind_from=60,  current_speed=0.14, current_from=45,  SARS=1897),
    dict(case="Ins-2", typ=3, lon=110.84, lat=20.25, wind_speed=7.14, wind_from=205, current_speed=0.20, current_from=210, SARS=3425),
    dict(case="Ins-3", typ=5, lon=114.26, lat=21.88, wind_speed=7.26, wind_from=230, current_speed=0.18, current_from=200, SARS=187),
    dict(case="Ins-4", typ=6, lon=114.37, lat=9.76,  wind_speed=8.26, wind_from=70,  current_speed=0.12, current_from=135, SARS=2876),
    dict(case="Ins-5", typ=3, lon=109.30, lat=21.29, wind_speed=5.62, wind_from=230, current_speed=0.16, current_from=215, SARS=1248),
    dict(case="Ins-6", typ=4, lon=111.48, lat=21.35, wind_speed=6.47, wind_from=35,  current_speed=0.21, current_from=60,  SARS=135),
    dict(case="Ins-7", typ=5, lon=112.45, lat=21.32, wind_speed=5.98, wind_from=240, current_speed=0.24, current_from=190, SARS=457),
    dict(case="Ins-8", typ=2, lon=114.84, lat=21.63, wind_speed=8.36, wind_from=170, current_speed=0.18, current_from=260, SARS=261),
]

DRIFT_SEED = 20261130
DEMAND_SEED = 20261202
N_TARGETS = 16
DURATION_HOURS = 6
DT_SECONDS = 300
N_STEPS = int(DURATION_HOURS * 3600 / DT_SECONDS)
STEP_SD_M = 1852 / math.sqrt(72)
KW_PERSON = 0.016
KW_UNPOWERED_SHIP = 0.038

LCC = CRS.from_proj4(
    "+proj=lcc +lat_1=16.33 +lat_2=22.85 +lat_0=0 "
    "+lon_0=114.118 +datum=WGS84 +units=m +no_defs"
)
TO_LCC = Transformer.from_crs("EPSG:4326", LCC, always_xy=True)
TO_WGS84 = Transformer.from_crs(LCC, "EPSG:4326", always_xy=True)
GEOD = Geod(ellps="WGS84")


def vector_from_direction(speed, direction_from_deg):
    """Return true east/north components for a direction-from bearing."""
    bearing_to = (direction_from_deg + 180.0) % 360.0
    rad = math.radians(bearing_to)
    return speed * math.sin(rad), speed * math.cos(rad)


def projected_local_basis(lon, lat):
    """LCC coordinate changes per metre of true east/north displacement."""
    x0, y0 = TO_LCC.transform(lon, lat)
    lon_e, lat_e, _ = GEOD.fwd(lon, lat, 90.0, 1.0)
    lon_n, lat_n, _ = GEOD.fwd(lon, lat, 0.0, 1.0)
    xe, ye = TO_LCC.transform(lon_e, lat_e)
    xn, yn = TO_LCC.transform(lon_n, lat_n)
    return x0, y0, xe-x0, ye-y0, xn-x0, yn-y0


def distance_nm(lon1, lat1, lon2, lat2):
    _, _, metres = GEOD.inv(lon1, lat1, lon2, lat2)
    return metres / 1852.0


def run_generation():
    drift_rng = random.Random(DRIFT_SEED)
    demand_rng = random.Random(DEMAND_SEED)
    point_rows, trajectory_rows, summary_rows = [], [], []

    for c in CASES:
        kw = KW_PERSON if c["typ"] == 5 else KW_UNPOWERED_SHIP
        target_type = "Person in water" if c["typ"] == 5 else "Unpowered ship"

        uc_e, uc_n = vector_from_direction(c["current_speed"], c["current_from"])
        uw_e, uw_n = vector_from_direction(c["wind_speed"], c["wind_from"])
        u_e, u_n = uc_e + kw*uw_e, uc_n + kw*uw_n
        speed = math.hypot(u_e, u_n)
        bearing_to = math.degrees(math.atan2(u_e, u_n)) % 360.0

        weights = [demand_rng.uniform(0.0, 1.0) for _ in range(N_TARGETS)]
        wsum = sum(weights)
        raw_demands = [c["SARS"] * w / wsum for w in weights]
        demands = [round(q, 3) for q in raw_demands]
        demands[-1] = round(c["SARS"] - sum(demands[:-1]), 3)

        final_positions, final_distances = [], []
        for k in range(N_TARGETS):
            lon, lat = c["lon"], c["lat"]
            target_id = f"D{k+1:02d}"
            trajectory_rows.append(dict(
                Case=c["case"], Target_ID=target_id, Step=0, Time_h=0.0,
                Longitude_WGS84=lon, Latitude_WGS84=lat
            ))

            for step in range(1, N_STEPS + 1):
                x, y, dxdE, dydE, dxdN, dydN = projected_local_basis(lon, lat)
                vx_grid = dxdE*u_e + dxdN*u_n
                vy_grid = dydE*u_e + dydN*u_n
                eps_x = drift_rng.gauss(0.0, STEP_SD_M)
                eps_y = drift_rng.gauss(0.0, STEP_SD_M)
                lon, lat = TO_WGS84.transform(
                    x + vx_grid*DT_SECONDS + eps_x,
                    y + vy_grid*DT_SECONDS + eps_y
                )
                trajectory_rows.append(dict(
                    Case=c["case"], Target_ID=target_id, Step=step,
                    Time_h=step*DT_SECONDS/3600.0,
                    Longitude_WGS84=lon, Latitude_WGS84=lat
                ))

            dist = distance_nm(c["lon"], c["lat"], lon, lat)
            final_positions.append((lon, lat))
            final_distances.append(dist)
            point_rows.append(dict(
                Case=c["case"], Target_ID=target_id,
                Accident_Type_Code=c["typ"], Target_Type=target_type, kw=kw,
                Longitude_WGS84=lon, Latitude_WGS84=lat,
                Demand_kg=demands[k], Demand_raw_kg=raw_demands[k],
                Distance_from_Accident_nm=dist,
                Wind_Speed_m_s=c["wind_speed"], Wind_From_deg=c["wind_from"],
                Current_Speed_m_s=c["current_speed"], Current_From_deg=c["current_from"]
            ))

        mean_lon = sum(p[0] for p in final_positions)/N_TARGETS
        mean_lat = sum(p[1] for p in final_positions)/N_TARGETS
        radial = [distance_nm(mean_lon, mean_lat, p[0], p[1]) for p in final_positions]
        summary_rows.append(dict(
            Case=c["case"], Accident_Type_Code=c["typ"], Target_Type=target_type, kw=kw,
            Initial_Longitude=c["lon"], Initial_Latitude=c["lat"],
            Wind_Speed_m_s=c["wind_speed"], Wind_From_deg=c["wind_from"],
            Current_Speed_m_s=c["current_speed"], Current_From_deg=c["current_from"],
            Resultant_Drift_Speed_m_s=speed, Resultant_Bearing_To_deg=bearing_to,
            Deterministic_Drift_nm=speed*DURATION_HOURS*3600/1852,
            Mean_Final_Distance_nm=sum(final_distances)/N_TARGETS,
            Min_Final_Distance_nm=min(final_distances),
            Max_Final_Distance_nm=max(final_distances),
            Mean_Radial_Spread_nm=sum(radial)/N_TARGETS,
            Max_Radial_Spread_nm=max(radial),
            SARS_Total_kg=c["SARS"], Allocated_Total_kg=round(sum(demands), 3)
        ))

    return pd.DataFrame(point_rows), pd.DataFrame(trajectory_rows), pd.DataFrame(summary_rows)


def write_workbook(points, trajectories, summary, outpath):
    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"
    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(color="FFFFFF", bold=True)
    thin = Side(style="thin", color="D9D9D9")

    def write_df(sheet, df):
        sheet.append(list(df.columns))
        for cell in sheet[1]:
            cell.fill, cell.font = header_fill, header_font
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        for row in df.itertuples(index=False, name=None):
            sheet.append(list(row))
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        sheet.row_dimensions[1].height = 34
        for j, name in enumerate(df.columns, 1):
            width = min(max(12, len(str(name))+2), 28)
            sheet.column_dimensions[get_column_letter(j)].width = width
        for row in sheet.iter_rows(min_row=2):
            for cell in row:
                cell.border = Border(bottom=thin)

    write_df(ws, summary)
    write_df(wb.create_sheet("All_Demand_Points"), points)
    write_df(wb.create_sheet("Trajectories_5min"), trajectories)

    for c in CASES:
        sub = points[points["Case"] == c["case"]][[
            "Target_ID", "Longitude_WGS84", "Latitude_WGS84", "Demand_kg",
            "Demand_raw_kg", "Distance_from_Accident_nm", "Target_Type", "kw"
        ]]
        write_df(wb.create_sheet(c["case"]), sub)

    params = wb.create_sheet("Parameters")
    for row in [
        ("Item", "Value"),
        ("Drift seed", DRIFT_SEED),
        ("Demand seed", DEMAND_SEED),
        ("Duration", "6 h"),
        ("Time step", "300 s; 72 updates"),
        ("Wind/current directions", "Both treated as direction FROM; drift vector uses direction + 180°"),
        ("Wave drift", "Excluded"),
        ("Type mapping", "Type 5 = person in water (kw=0.016); all other types = unpowered ship (kw=0.038)"),
        ("Step covariance", "1852^2/72 × I2 m²"),
        ("Projection", "LCC 2SP; standard parallels 16.33°N, 22.85°N; central meridian 114.118°E; WGS84"),
        ("Projection defaults", "Latitude of origin and false offsets not supplied; set to zero"),
        ("Demand allocation", "16 independent U(0,1) weights, normalized to SARS total; rounded to 0.001 kg with residual correction"),
    ]:
        params.append(list(row))
    for cell in params[1]:
        cell.fill, cell.font = header_fill, header_font
    params.column_dimensions["A"].width = 28
    params.column_dimensions["B"].width = 110
    for row in params.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            cell.border = Border(bottom=thin)
    wb.save(outpath)


def make_trajectory_plot(case, trajectories, outpath):
    c = next(x for x in CASES if x["case"] == case)
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    subset = trajectories[trajectories["Case"] == case]
    for target_id, group in subset.groupby("Target_ID", sort=True):
        east, north = [], []
        for lon, lat in zip(group["Longitude_WGS84"], group["Latitude_WGS84"]):
            az, _, dist = GEOD.inv(c["lon"], c["lat"], lon, lat)
            east.append((dist/1852.0)*math.sin(math.radians(az)))
            north.append((dist/1852.0)*math.cos(math.radians(az)))
        ax.plot(east, north, linewidth=0.8, alpha=0.8)
        ax.scatter(east[-1], north[-1], s=18)
    ax.scatter([0], [0], marker="*", s=130, label="Accident location")
    ax.set_title(f"{case}: 16 six-hour drift trajectories")
    ax.set_xlabel("East displacement from accident (n mile)")
    ax.set_ylabel("North displacement from accident (n mile)")
    ax.grid(True, alpha=0.25)
    ax.axis("equal")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outpath, dpi=220)
    plt.close(fig)


def main():
    points, trajectories, summary = run_generation()
    out = Path.cwd()
    xlsx = out / "SAR_16_demand_points_8_scenarios.xlsx"
    write_workbook(points, trajectories, summary, xlsx)
    for c in CASES:
        make_trajectory_plot(c["case"], trajectories, out / f"drift_{c['case']}.png")
    print(f"Saved workbook: {xlsx.resolve()}")
    print(f"Generated {len(points)} demand points and {len(trajectories)} trajectory records.")


if __name__ == "__main__":
    main()
