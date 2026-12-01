"""NYC Housing Explorer | CS7510

One Streamlit app for the 2015–2024 ACS 5-Year all-metrics notebook.
The five navigation tab names intentionally remain unchanged.

Run:
    python -m streamlit run app.py

The notebook should export:
    outputs/acs5_10_year_panel/nyc_acs5_borough_all_metrics_2015_2024.csv
    outputs/acs5_10_year_panel/nyc_acs5_neighborhood_all_metrics_2015_2024_TWO_BOUNDARIES.csv
No synthetic housing figures are supplied by this app.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="NYC Housing Story | 2015–2024", page_icon="🏙️", layout="wide")

ROOT = Path(__file__).resolve().parent
BOROUGH_FILE = "nyc_acs5_borough_all_metrics_2015_2024.csv"
NEIGHBORHOOD_FILE = "nyc_acs5_neighborhood_all_metrics_2015_2024_TWO_BOUNDARIES.csv"
BOROUGHS = ["Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island"]
YEARS = list(range(2015, 2025))
PALETTE = px.colors.qualitative.Safe

# A label, a unit and a brief interpretive reminder for each borough metric.
BOROUGH_METRICS = {
    "Rent burden (30%+)": ("rent_burden_30pct", "%", "Share of eligible renter households spending 30% or more of income on gross rent"),
    "Severe rent burden (50%+)": ("severe_rent_burden_50pct", "%", "Share of eligible renter households spending 50% or more on gross rent"),
    "Median household income": ("median_household_income_usd", "$", "Census median household income in nominal dollars"),
    "Median monthly gross rent": ("median_gross_rent_usd", "$", "Census median monthly gross rent, including estimated utility costs"),
    "Median owner-occupied home value": ("median_home_value_usd", "$", "Census owner-reported home value, not completed home-sale prices"),
    "Public transportation": ("public_transit_pct", "%", "Share of workers reporting public transportation as their means of travel to work"),
    "Work from home": ("work_from_home_pct", "%", "Share of workers who work from home"),
    "Commute of 45+ minutes": ("commute_45plus_pct", "%", "Share of workers who do not work at home with commutes of at least 45 minutes"),
}

# Neighborhood income/rent/home-value fields are median-of-tract-median proxies,
# not official NTA-level median household incomes, rents, or home values.
NEIGHBORHOOD_METRICS = {
    "Rent burden (30%+)": ("rent_burden_30pct", "%", "rent_quality_ok", "eligible_renter_households"),
    "Severe rent burden (50%+)": ("severe_rent_burden_50pct", "%", "rent_quality_ok", "eligible_renter_households"),
    "Public transportation": ("public_transit_pct", "%", "transit_quality_ok", "estimated_workers"),
    "Work from home": ("work_from_home_pct", "%", "transit_quality_ok", "estimated_workers"),
    "Commute of 45+ minutes": ("commute_45plus_pct", "%", "commute_quality_ok", "estimated_nonhome_commuters"),
    "Household income proxy": ("typical_tract_median_income_usd", "$", "income_proxy_quality_ok", None),
    "Gross rent proxy": ("typical_tract_median_gross_rent_usd", "$", None, None),
    "Owner-occupied home value proxy": ("typical_tract_median_home_value_usd", "$", None, None),
}
PCT_COLUMNS = [c for c, u, *_ in BOROUGH_METRICS.values() if u == "%"]


def locate_file(filename: str) -> Path | None:
    """Find notebook exports when the app lives in Final_Project/StreamliteApp."""
    locations = [
        ROOT / "outputs" / "acs5_10_year_panel",
        ROOT.parent / "outputs" / "acs5_10_year_panel",
        ROOT / "acs5_10_year_panel",
        ROOT / "outputs",
        ROOT.parent / "outputs",
        ROOT,
        ROOT.parent,
        Path.cwd() / "outputs" / "acs5_10_year_panel",
        Path.cwd() / "outputs",
        Path.cwd(),
    ]
    for folder in locations:
        found = folder / filename
        if found.is_file():
            return found
    return None


@st.cache_data(show_spinner=False)
def load_local_csv(path: str, mtime: float) -> pd.DataFrame:
    # mtime invalidates cached reads when the notebook re-exports a CSV.
    return pd.read_csv(path, low_memory=False, dtype={"nta_code": "string"})


def normalize_numbers(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for col in cols:
        if col not in df:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if col.endswith("_pct"):
            df.loc[~df[col].between(0, 100), col] = np.nan
        else:
            df.loc[df[col] < 0, col] = np.nan
    return df


def normalize_flag(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().str.lower().isin(["true", "1", "yes", "y"])


def prepare_borough(raw: pd.DataFrame) -> pd.DataFrame:
    required = {"year", "borough"} | {item[0] for item in BOROUGH_METRICS.values()}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError("Borough dataset is missing: " + ", ".join(sorted(missing)))
    df = raw.copy()
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["borough"] = df["borough"].astype("string").str.strip()
    df = df.loc[df["year"].isin(YEARS) & df["borough"].isin(BOROUGHS)].copy()
    if df.empty:
        raise ValueError("No valid 2015–2024 ACS 5-Year borough records were found.")
    df["year"] = df["year"].astype(int)
    if df.duplicated(["year", "borough"]).any():
        raise ValueError("Duplicate borough + release-year rows were found; check the notebook export.")
    df = normalize_numbers(df, [x[0] for x in BOROUGH_METRICS.values()])
    df["acs_window"] = df["year"].apply(lambda y: f"{y-4}–{y}")
    return df.sort_values(["borough", "year"]).reset_index(drop=True)


def prepare_neighborhood(raw: pd.DataFrame) -> pd.DataFrame:
    required = {"year", "nta_vintage", "nta_code", "neighborhood", "source_boroughs"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError("Neighborhood dataset is missing: " + ", ".join(sorted(missing)))
    df = raw.copy()
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["nta_vintage"] = pd.to_numeric(df["nta_vintage"], errors="coerce")
    df["nta_code"] = df["nta_code"].astype("string").str.strip().str.upper()
    df["neighborhood"] = df["neighborhood"].astype("string").str.strip()
    df["source_boroughs"] = df["source_boroughs"].astype("string").str.strip()
    df = df.loc[df["year"].isin(YEARS) & df["nta_vintage"].isin([2010, 2020])].copy()
    if df.empty:
        raise ValueError("No matching NTA records were found for 2015–2024.")
    df["year"] = df["year"].astype(int)
    df["nta_vintage"] = df["nta_vintage"].astype(int)
    # Each release must use the appropriate tract/NTA boundary vintage.
    incompatible = ((df["year"] <= 2019) & (df["nta_vintage"] != 2010)) | (
        (df["year"] >= 2020) & (df["nta_vintage"] != 2020))
    if incompatible.any():
        raise ValueError("The NTA CSV mixes 2010 and 2020 boundaries within release periods.")
    if df.duplicated(["year", "nta_vintage", "nta_code"]).any():
        raise ValueError("Duplicate NTA + vintage + release-year keys; rerun the notebook aggregation.")
    numeric = [item[0] for item in NEIGHBORHOOD_METRICS.values()] + [
        "eligible_renter_households", "estimated_workers", "estimated_nonhome_commuters",
        "census_tract_count",
    ]
    df = normalize_numbers(df, numeric)
    for key in ("rent_quality_ok", "transit_quality_ok", "commute_quality_ok", "income_proxy_quality_ok"):
        if key not in df:
            raise ValueError(f"Neighborhood CSV is missing quality flag {key!r}. Please export from the 10-year notebook.")
        df[key] = normalize_flag(df[key])
    df["acs_window"] = df["year"].apply(lambda y: f"{y-4}–{y}")
    return df.sort_values(["nta_vintage", "year", "nta_code"]).reset_index(drop=True)


def value_label(value, unit: str, precision: int = 1) -> str:
    if pd.isna(value):
        return "n/a"
    if unit == "%":
        return f"{value:,.{precision}f}%"
    return f"${value:,.0f}"


def change_label(value, unit: str) -> str:
    if pd.isna(value):
        return "n/a"
    if unit == "%":
        return f"{value:+.1f} pp"
    return f"{value:+,.0f} USD"


def metric_axis(fig, col: str, unit: str, axis: str = "y"):
    axis_obj = fig.update_xaxes if axis == "x" else fig.update_yaxes
    if unit == "%":
        axis_obj(ticksuffix="%")
    elif unit == "$":
        axis_obj(tickprefix="$", tickformat=",")
    return fig


def plot(fig, height=475):
    fig.update_layout(
        template="plotly_white", height=height,
        margin=dict(l=14, r=14, t=70, b=45),
        legend_title_text="Borough / grouping", font=dict(size=13),
    )
    st.plotly_chart(fig, use_container_width=True)


def apply_nta_quality(data: pd.DataFrame, metric: str, minimum: int) -> pd.DataFrame:
    """Do not apply rent denominators to valid transit or income measures."""
    col, _unit, quality, denominator = NEIGHBORHOOD_METRICS[metric]
    df = data.loc[data[col].notna()].copy()
    if quality is not None:
        df = df.loc[df[quality]]
    if denominator is not None:
        df = df.loc[df[denominator].ge(minimum)]
    return df


def borough_matches(cell: object, selections: list[str]) -> bool:
    if pd.isna(cell):
        return False
    involved = {part.strip() for part in str(cell).split("/")}
    return any(b in involved for b in selections)


# -----------------------------------------------------------------------------
# Load verified CSVs from the notebook (or accept the same CSVs via uploader).
# -----------------------------------------------------------------------------
st.sidebar.header("🎛️ Dashboard controls")
with st.sidebar.expander("📁 Load 10-year Census datasets", expanded=True):
    st.caption("Use the CSVs from your 2015–2024 ACS 5-Year notebook. Files can also be found automatically in `outputs/acs5_10_year_panel/`.")
    uploaded_b = st.file_uploader("10-year borough CSV", type="csv", key="borough_upload")
    uploaded_n = st.file_uploader("10-year neighborhood CSV", type="csv", key="nta_upload")

borough_data = None
neighborhood_data = None
borough_source = None
neighborhood_source = None
borough_error = None
neighborhood_error = None

try:
    if uploaded_b is not None:
        borough_data = prepare_borough(pd.read_csv(uploaded_b, low_memory=False))
        borough_source = "Uploaded borough CSV"
    else:
        p = locate_file(BOROUGH_FILE)
        if p:
            borough_data = prepare_borough(load_local_csv(str(p), p.stat().st_mtime))
            borough_source = str(p)
except (ValueError, OSError, pd.errors.ParserError) as exc:
    borough_error = str(exc)

try:
    if uploaded_n is not None:
        neighborhood_data = prepare_neighborhood(pd.read_csv(uploaded_n, low_memory=False, dtype={"nta_code": "string"}))
        neighborhood_source = "Uploaded NTA CSV"
    else:
        p = locate_file(NEIGHBORHOOD_FILE)
        if p:
            neighborhood_data = prepare_neighborhood(load_local_csv(str(p), p.stat().st_mtime))
            neighborhood_source = str(p)
except (ValueError, OSError, pd.errors.ParserError) as exc:
    neighborhood_error = str(exc)

if borough_error:
    st.sidebar.error("Borough CSV: " + borough_error)
if neighborhood_error:
    st.sidebar.error("Neighborhood CSV: " + neighborhood_error)

# Shared controls for 10-year borough charts.
with st.sidebar.expander("📈 Borough and time filters", expanded=True):
    available_b = [b for b in BOROUGHS if borough_data is not None and b in borough_data["borough"].unique()]
    selected_boroughs = st.multiselect("Boroughs to compare", available_b, default=available_b)
    selected_metric = st.selectbox("Main 10-year measure", list(BOROUGH_METRICS))
    year_range = st.slider("ACS 5-Year release-ending years", 2015, 2024, (2015, 2024))
    selected_year = st.select_slider("Borough comparison release year", options=YEARS, value=2024)

b_filtered = (
    borough_data.loc[borough_data["borough"].isin(selected_boroughs)].copy()
    if borough_data is not None else None
)

# Exactly the existing five tab names. No Presentation Story tab.
welcome_tab, neighborhoods_tab, trends_tab, borough_tab, methods_tab = st.tabs([
    "🏠 Welcome",
    "🏘️ Neighborhoods",
    "📈 10-Year Trends",
    "🏙️ Borough Comparisons",
    "📘 Data & Methods",
])

# ─────────────────────────────────────────────────────────────────────────────
with welcome_tab:
    st.title("🏙️ NYC Housing, Income & Transportation")
    st.markdown("**How do housing affordability, household income, and transportation patterns vary across New York City neighborhoods?**")
    st.write(
        "Where someone lives can affect both their housing budget and how they get to work. "
        "This dashboard compares NYC boroughs across ten ACS 5-Year releases and explores "
        "neighborhood differences within consistent geographic definitions."
    )
    a, b, c, d = st.columns(4)
    a.metric("ACS release years", f"{borough_data['year'].nunique()}" if borough_data is not None else "Load data")
    b.metric("NYC boroughs", f"{borough_data['borough'].nunique()}" if borough_data is not None else "Load data")
    c.metric("Borough-year records", f"{len(borough_data):,}" if borough_data is not None else "Load data")
    d.metric("NTA-release records", f"{len(neighborhood_data):,}" if neighborhood_data is not None else "Load data")
    st.caption(
        "2015 release = estimates pooled from 2011–2015; 2024 release = estimates pooled from 2020–2024. "
        "Neighboring five-year releases overlap; each point is not a single calendar-year observation."
    )
    st.subheader("Explore the project")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            "**🏘️ Neighborhoods** — Find areas with high rent burden, compare income and transit, "
            "and follow selected neighborhoods within a single boundary vintage."
        )
        st.markdown(
            "**📈 10-Year Trends** — Explore all eight measures, line charts, and a borough-by-year heatmap."
        )
    with c2:
        st.markdown(
            "**🏙️ Borough Comparisons** — Compare nonoverlapping survey periods, "
            "2015–2019 and 2020–2024, with dollar or percentage-point differences."
        )
        st.markdown(
            "**📘 Data & Methods** — Review variable definitions, Census sources, quality rules, "
            "and limitations of the estimates."
        )
    if borough_data is None or neighborhood_data is None:
        st.info("Load the two CSV exports from the notebook in the sidebar to activate every dashboard section. Each dataset can also be used independently.")
    if borough_data is not None:
        st.subheader("Borough snapshot — 2020–2024 ACS estimate")
        overview = borough_data.loc[borough_data["year"] == 2024, [
            "borough", "median_household_income_usd", "median_gross_rent_usd",
            "rent_burden_30pct", "public_transit_pct", "commute_45plus_pct",
        ]].copy()
        st.dataframe(overview.round(2), use_container_width=True, hide_index=True)
    st.caption("Only values from uploaded or notebook-generated Census CSVs are displayed; the app contains no example NYC prices.")

# ─────────────────────────────────────────────────────────────────────────────
with neighborhoods_tab:
    st.header("🏘️ Neighborhood housing and transportation")
    st.write("Explore Neighborhood Tabulation Areas (NTAs) by housing-cost burden, income proxies, transit use, and commute time.")
    if neighborhood_data is None:
        st.info(f"Upload `{NEIGHBORHOOD_FILE}` or place it in `outputs/acs5_10_year_panel/`.")
    else:
        vintages = sorted(neighborhood_data["nta_vintage"].unique().tolist())
        vintage = st.radio("Neighborhood boundary system", vintages, horizontal=True, format_func=lambda x: f"{x} NTAs")
        n_years = sorted(neighborhood_data.loc[neighborhood_data["nta_vintage"] == vintage, "year"].unique().tolist())
        n_year = st.select_slider("ACS 5-Year release-ending year", options=n_years, value=n_years[-1])
        n_boroughs = st.multiselect("Contributing borough(s)", BOROUGHS, default=BOROUGHS, key="nta_borough_filter")
        n1, n2, n3 = st.columns([2, 1, 1])
        with n1:
            n_metric = st.selectbox("Neighborhood measure", list(NEIGHBORHOOD_METRICS), key="nta_measure")
        with n2:
            min_eligible = st.slider("Minimum eligible households/workers", 0, 1000, 100, 25)
        with n3:
            top_n = st.slider("Top neighborhoods", 5, 25, 12)

        one_vintage = neighborhood_data.loc[
            (neighborhood_data["nta_vintage"] == vintage) &
            neighborhood_data["source_boroughs"].map(lambda s: borough_matches(s, n_boroughs))
        ].copy()
        snapshot = one_vintage.loc[one_vintage["year"] == n_year].copy()
        valid = apply_nta_quality(snapshot, n_metric, min_eligible)
        field, unit, _quality, denom = NEIGHBORHOOD_METRICS[n_metric]
        c1, c2, c3 = st.columns(3)
        c1.metric("NTAs in selection", f"{len(snapshot):,}")
        c2.metric("Usable NTA estimates", f"{len(valid):,}")
        c3.metric("Median of NTA estimates", value_label(valid[field].median(), unit) if len(valid) else "n/a")
        if unit == "$":
            st.caption("Dollar amounts here are **medians of tract-level median values** (proxies); they are not official NTA median rents, incomes, or home values.")
        else:
            st.caption("Percentage estimates use underlying Census counts; the displayed median is the median of NTA percentages, not a citywide weighted rate.")
        st.caption("The minimum eligible-count filter applies to rent, worker, and commuting percentages; income and housing-value proxies use their own nonmissing-value checks.")

        if not valid.empty:
            st.subheader("Neighborhood ranking")
            ranked = valid.nlargest(top_n, field).sort_values(field).copy()
            ranked["location"] = ranked["neighborhood"].astype(str) + " · " + ranked["source_boroughs"].astype(str)
            fig = px.bar(
                ranked, x=field, y="location", orientation="h", color="source_boroughs",
                hover_data={"nta_code": True, "census_tract_count": True},
                labels={field: n_metric, "location": "Neighborhood", "source_boroughs": "Borough(s)"},
                title=f"Top {len(ranked)} neighborhoods — {n_metric} ({n_year} ACS5)",
                color_discrete_sequence=PALETTE,
            )
            metric_axis(fig, field, unit, axis="x")
            plot(fig, max(470, 36 * len(ranked) + 170))

            st.subheader("Relationship to household income")
            if field == "typical_tract_median_income_usd":
                st.info("Choose a housing or transportation measure to compare it with the income proxy.")
            else:
                paired = valid.loc[
                    valid["income_proxy_quality_ok"] &
                    valid["typical_tract_median_income_usd"].gt(0)
                ].copy()
                if len(paired) >= 2:
                    fig = px.scatter(
                        paired, x="typical_tract_median_income_usd", y=field,
                        color="source_boroughs", hover_name="neighborhood",
                        hover_data=["nta_code"],
                        title=f"Income proxy versus {n_metric} — {n_year}",
                        labels={"typical_tract_median_income_usd": "Median of tract median household incomes ($)",
                                field: n_metric, "source_boroughs": "Borough(s)"},
                        color_discrete_sequence=PALETTE,
                    )
                    fig.update_xaxes(tickprefix="$", tickformat=",")
                    metric_axis(fig, field, unit)
                    plot(fig)
                    corr = paired[["typical_tract_median_income_usd", field]].corr().iloc[0, 1]
                    if len(paired) >= 3 and pd.notna(corr):
                        st.caption(f"Descriptive Pearson correlation: **r = {corr:.2f}** across {len(paired)} selected NTAs. Correlation does not show causation.")
                else:
                    st.info("Not enough valid NTA records are available for an income comparison.")

            st.subheader("Neighborhood trends within the selected boundary system")
            # Only compare an NTA code within the same boundary vintage, never across 2010 and 2020.
            sample_codes = valid.nlargest(min(5, len(valid)), field)["nta_code"].tolist()
            choices = (one_vintage[["nta_code", "neighborhood"]]
                       .drop_duplicates("nta_code").sort_values("neighborhood"))
            labels = dict(zip(choices["nta_code"], choices["neighborhood"] + " (" + choices["nta_code"] + ")"))
            chosen_codes = st.multiselect(
                "Choose neighborhoods to compare", choices["nta_code"].tolist(),
                default=sample_codes, format_func=lambda code: labels.get(code, str(code)),
                key=f"nta_trend_{vintage}",
            )
            if chosen_codes:
                time_data = apply_nta_quality(
                    one_vintage.loc[one_vintage["nta_code"].isin(chosen_codes)],
                    n_metric, min_eligible,
                ).copy()
                if not time_data.empty:
                    time_data["series"] = time_data["nta_code"].map(labels)
                    fig = px.line(
                        time_data, x="year", y=field, color="series", markers=True,
                        title=f"{n_metric} within {vintage} neighborhood boundaries",
                        labels={"year": "ACS5 release-ending year", field: n_metric, "series": "Neighborhood"},
                    )
                    fig.update_xaxes(dtick=1)
                    fig.update_traces(connectgaps=False)
                    metric_axis(fig, field, unit)
                    plot(fig)
                    st.caption("Five-year estimates for adjacent release years overlap; this is a descriptive release series, not a sequence of independent annual measurements.")
                else:
                    st.info("No valid year-by-neighborhood observations meet the filters.")
        else:
            st.info("No NTA records satisfy the selected filters. Try changing the measure, boroughs, year or count minimum.")
        st.download_button(
            "Download selected neighborhood estimates", snapshot.to_csv(index=False),
            file_name=f"nyc_nta_{vintage}_{n_year}_selection.csv", mime="text/csv",
        )
        st.warning("2010 and 2020 NTA boundaries are different. Neighborhood trends must not be joined across these systems without a geographic harmonization step.", icon="ℹ️")

# ─────────────────────────────────────────────────────────────────────────────
with trends_tab:
    st.header("📈 10-Year Trends — housing, income and transportation")
    st.write("Follow **all eight measures** across the ten ACS 5-Year releases ending in 2015–2024.")
    if borough_data is None:
        st.info(f"Upload `{BOROUGH_FILE}` or run the 10-year notebook to generate it.")
    elif b_filtered is None or b_filtered.empty:
        st.warning("Select at least one borough in the sidebar.")
    else:
        metric_col, metric_unit, metric_description = BOROUGH_METRICS[selected_metric]
        history = b_filtered.loc[b_filtered["year"].between(*year_range)].copy()
        st.caption(metric_description)
        st.subheader("Trend by borough")
        line = px.line(
            history, x="year", y=metric_col, color="borough", markers=True,
            hover_data={"acs_window": True},
            category_orders={"borough": BOROUGHS},
            title=f"{selected_metric} — ACS5 release years {year_range[0]}–{year_range[1]}",
            labels={"year": "ACS5 release-ending year", metric_col: selected_metric, "borough": "Borough",
                    "acs_window": "Pooled survey window"},
            color_discrete_sequence=PALETTE,
        )
        line.update_xaxes(dtick=1)
        line.update_traces(connectgaps=False)
        metric_axis(line, metric_col, metric_unit)
        plot(line, 515)
        st.caption("Every point pools five survey years; adjacent ACS5 releases share four years. Dollar values are nominal, not inflation-adjusted.")

        st.subheader("Heatmap: boroughs × release years")
        matrix = history.pivot(index="borough", columns="year", values=metric_col).reindex(BOROUGHS)
        matrix = matrix.loc[matrix.index.isin(selected_boroughs)]
        if not matrix.empty:
            fig = px.imshow(
                matrix, aspect="auto", color_continuous_scale="Blues",
                labels=dict(x="ACS5 release-ending year", y="Borough", color=selected_metric),
                title=f"{selected_metric} by borough and release",
            )
            plot(fig, 425)
        st.subheader("How do two measures relate?")
        l, r = st.columns(2)
        names = list(BOROUGH_METRICS)
        with l:
            x_label = st.selectbox("Horizontal measure", names, index=2, key="trend_x")
        with r:
            y_label = st.selectbox("Vertical measure", names, index=5, key="trend_y")
        x_col, x_unit, _ = BOROUGH_METRICS[x_label]
        y_col, y_unit, _ = BOROUGH_METRICS[y_label]
        scatter = b_filtered.loc[b_filtered["year"] == selected_year].copy()
        scatter = scatter.dropna(subset=[x_col, y_col])
        if scatter.empty:
            st.info("No data available for that year/metric selection.")
        else:
            fig = px.scatter(
                scatter, x=x_col, y=y_col, color="borough", hover_name="borough",
                title=f"{x_label} vs. {y_label}, {selected_year} ACS5",
                labels={x_col: x_label, y_col: y_label}, color_discrete_sequence=PALETTE,
            )
            fig.update_traces(marker=dict(size=16))
            metric_axis(fig, x_col, x_unit, axis="x")
            metric_axis(fig, y_col, y_unit, axis="y")
            plot(fig)
            st.caption("Only five borough observations can appear in a single release. This scatterplot is descriptive and cannot show causation.")
        st.download_button(
            "Download selected borough trends", history.to_csv(index=False),
            file_name="nyc_acs5_selected_borough_trends.csv", mime="text/csv",
        )

# ─────────────────────────────────────────────────────────────────────────────
with borough_tab:
    st.header("🏙️ Borough Comparisons")
    st.write(
        "For a cleaner historical comparison, focus on **2015–2019** (the ACS5 release ending in 2019) "
        "versus **2020–2024** (ending in 2024). Those two survey windows do not overlap."
    )
    if borough_data is None:
        st.info(f"Upload `{BOROUGH_FILE}` to activate borough comparisons.")
    elif b_filtered is None or b_filtered.empty:
        st.warning("Select at least one borough in the sidebar.")
    else:
        metric_col, metric_unit, _description = BOROUGH_METRICS[selected_metric]
        compare = b_filtered.loc[b_filtered["year"].isin([2019, 2024])].copy()
        compare["period"] = compare["year"].map({2019: "2015–2019", 2024: "2020–2024"})
        st.subheader("Compare the two survey windows")
        fig = px.bar(
            compare, x="borough", y=metric_col, color="period", barmode="group",
            title=f"{selected_metric} — 2015–2019 vs. 2020–2024",
            labels={"borough": "Borough", metric_col: selected_metric, "period": "ACS5 survey window"},
        )
        metric_axis(fig, metric_col, metric_unit)
        plot(fig)
        wide = compare.pivot(index="borough", columns="year", values=metric_col)
        if {2019, 2024}.issubset(wide.columns):
            wide = wide.rename(columns={2019: "2015–2019", 2024: "2020–2024"})
            wide = wide.dropna(subset=["2015–2019", "2020–2024"])
            if wide.empty:
                st.info("No borough has valid estimates for both survey windows for this measure.")
            else:
                wide["difference"] = wide["2020–2024"] - wide["2015–2019"]
                wide = wide.reset_index().sort_values("difference", ascending=True)
                st.subheader("Absolute difference between the nonoverlapping periods")
                delta_fig = px.bar(
                    wide, x="difference", y="borough", orientation="h",
                    color="borough", title=f"Change in {selected_metric}",
                    labels={"difference": "Change (percentage points)" if metric_unit == "%" else "Change (nominal USD)",
                            "borough": "Borough"}, color_discrete_sequence=PALETTE,
                )
                plot(delta_fig, 420)
                st.caption("Differences in percentage measures are **percentage points (pp)**, not percentage growth. Dollar differences are **nominal dollars**, not inflation-adjusted. Statistical significance is not assessed.")
                biggest = wide.loc[wide["difference"].abs().idxmax()]
                st.markdown(
                    f"**Largest absolute difference among the selected boroughs:** "
                    f"{biggest['borough']} ({change_label(biggest['difference'], metric_unit)})."
                )
                display = wide.copy()
                if metric_unit == "%":
                    display["2015–2019"] = display["2015–2019"].round(1)
                    display["2020–2024"] = display["2020–2024"].round(1)
                    display["difference"] = display["difference"].round(1)
                    display = display.rename(columns={"2015–2019": "2015–2019 (%)", "2020–2024": "2020–2024 (%)", "difference": "Change (pp)"})
                else:
                    display = display.rename(columns={"2015–2019": "2015–2019 (USD)", "2020–2024": "2020–2024 (USD)", "difference": "Change (USD)"})
                st.dataframe(display, use_container_width=True, hide_index=True)
        else:
            st.info("Both 2019 and 2024 release data are needed to calculate the nonoverlapping comparison.")
        st.subheader("Borough snapshot by chosen release year")
        sample = b_filtered.loc[b_filtered["year"] == selected_year].copy()
        if not sample.empty:
            fig = px.bar(
                sample, x="borough", y=metric_col, color="borough",
                title=f"{selected_metric} in ACS5 ending {selected_year} ({selected_year-4}–{selected_year})",
                labels={"borough": "Borough", metric_col: selected_metric},
                color_discrete_sequence=PALETTE,
            )
            metric_axis(fig, metric_col, metric_unit)
            plot(fig, 410)

# ─────────────────────────────────────────────────────────────────────────────
with methods_tab:
    st.header("📘 Data & Methods")
    st.subheader("Research questions")
    st.markdown(
        "**Main question:** How do housing affordability, income, and transportation patterns vary "
        "across New York City neighborhoods, and how do borough-level estimates compare across the "
        "2015–2024 ACS 5-Year releases?"
    )
    st.markdown(
        "Supporting questions include: Where is rent burden highest? How is income associated with transit use? "
        "Which boroughs have changed between the nonoverlapping 2015–2019 and 2020–2024 windows? "
        "Where do workers face longer commutes?"
    )
    st.subheader("Original sources")
    st.markdown(
        "- **U.S. Census Bureau:** 2015–2024 ACS 5-Year Detailed Tables at NYC county and tract levels. "
        "[ACS 5-Year information](https://www.census.gov/data/developers/data-sets/acs-5year.html)  \n"
        "- **NYC Department of City Planning:** Census tract-to-NTA crosswalks. "
        "[2010 crosswalk](https://data.cityofnewyork.us/d/8ius-dhrr) · "
        "[2020 crosswalk](https://data.cityofnewyork.us/d/hm78-6dwm)"
    )
    st.subheader("Data dictionary")
    dd = [
        ("Rent burden (30%+)", "B25070", "Renter households paying ≥30% of income on gross rent, divided by those with computable burden"),
        ("Severe rent burden (50%+)", "B25070", "Renter households paying ≥50% of income on gross rent, same eligible denominator"),
        ("Median household income", "B19013", "Household income median, nominal dollars (county); neighborhood uses a tract-median proxy"),
        ("Median gross rent", "B25064", "Monthly rent including estimated utility costs; neighborhood uses a tract-median proxy"),
        ("Median owner-occupied value", "B25077", "Owner-reported home value, not a sales-price series; neighborhood uses a tract-median proxy"),
        ("Public transportation", "B08301", "Public-transit workers / all workers"),
        ("Work from home", "B08301", "Workers who work at home / all workers"),
        ("Commute 45+ minutes", "B08303", "Workers commuting at least 45 minutes / workers who do not work at home"),
    ]
    st.dataframe(pd.DataFrame(dd, columns=["Measure", "ACS table", "Definition"]), hide_index=True, use_container_width=True)
    st.subheader("Unit of observation")
    st.markdown(
        "**Borough file:** one borough × ACS5 release-ending year. Five boroughs × ten releases = 50 expected records.  \n"
        "**Neighborhood file:** one NTA × boundary definition × release-ending year. "
        "The notebook produces separate NTA 2010 (2015–2019) and NTA 2020 (2020–2024) series."
    )
    st.subheader("Data cleaning and checks")
    st.markdown(
        "The notebook treats negative Census suppression codes as missing, uses 11-digit tract identifiers, "
        "joins tract records to the correct NTA crosswalk, checks duplicate geography keys, "
        "and computes percentages from underlying count estimates. "
        "Neighborhoods with incomplete source counts are excluded for that measure; "
        "a minimum of 100 eligible households/workers is an exploratory screening rule, "
        "not an official ACS reliability threshold."
    )
    st.subheader("Interpretation limits")
    st.markdown(
        "- **ACS5 releases overlap:** A 2024 estimate summarizes 2020–2024; a 2023 estimate summarizes 2019–2023. "
        "Adjacent dots cannot be treated as statistically independent annual measurements.  \n"
        "- **Neighborhood boundaries changed:** Do not connect 2010 and 2020 NTAs as if they are identical areas.  \n"
        "- **Neighborhood dollar measures are proxies:** Medians of tract medians do not equal official NTA medians.  \n"
        "- **Uncertainty and inflation:** ACS estimates have margins of error, and dollar changes shown are not inflation-adjusted. "
        "Do not interpret descriptive associations as causal findings."
    )
    st.subheader("Target and predictors (optional future modeling)")
    st.markdown(
        "A possible predictive **target** is `rent_burden_30pct`. Potential **predictors** are "
        "the household-income proxy, gross-rent proxy, transit share, work-from-home share, "
        "long-commute share, and borough category. The dashboard presents exploratory analysis, "
        "not a trained or validated predictive model."
    )
    st.subheader("Download data and reproduce results")
    if borough_data is not None:
        st.download_button("Download loaded borough panel", borough_data.to_csv(index=False),
                           file_name=BOROUGH_FILE, mime="text/csv")
    if neighborhood_data is not None:
        st.download_button("Download loaded neighborhood panel", neighborhood_data.to_csv(index=False),
                           file_name=NEIGHBORHOOD_FILE, mime="text/csv")
    if borough_source:
        st.caption("Borough data: " + borough_source)
    if neighborhood_source:
        st.caption("NTA data: " + neighborhood_source)
    st.subheader("AI Use and Disclosure")
    st.markdown(
        "ChatGPT (GPT-6) assisted with Streamlit organization, plotting code, variable documentation, "
        "and explanations. The student should test the app, verify Census outputs and interpretations, "
        "and make final analytical/design decisions. The app does not generate fictional data."
    )
