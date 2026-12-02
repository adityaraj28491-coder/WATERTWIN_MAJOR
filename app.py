import datetime as dt
import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import data_utils

st.set_page_config(
    page_title="WaterTwin-AI",
    page_icon="💧",
    layout="wide",
)

sources = data_utils.load_sources()

households = sorted(sources["summary"]["household"].unique())

with st.sidebar:
    st.header("WaterTwin-AI")

    selected_household = st.selectbox(
        "Select data scope",
        ["All households"] + households,
    )

    st.subheader("About")
    st.markdown(
        "**Dataset:** 17 German households from Zenodo record 7506076. "
        "This is a proxy dataset, not a live municipal deployment.\n\n"
        "**Forecast model:** Random Forest, hourly prediction.\n\n"
        "**Validation:** weekly walk-forward evaluation. Each forecast uses "
        "only earlier data.\n\n"
        "**Alerts:** unusual usage above a household-specific prediction-error "
        "threshold. Alerts are not confirmed leaks."
    )

scoped = data_utils.filter_scope(sources, selected_household)

usage = scoped["usage"]
predictions = scoped["predictions"]
alerts = scoped["alerts"]
summary = scoped["summary"]

usage_by_time = data_utils.aggregate_usage(usage)
forecast_by_time = data_utils.aggregate_forecasts(predictions)
model_metrics = data_utils.calculate_metrics(predictions)
coverage = data_utils.calculate_coverage(summary)

st.title("WaterTwin-AI Dashboard")

if selected_household == "All households":
    st.caption(
        "Digital twin and sustainability analytics for 17 German households "
        "using a public proxy dataset."
    )
else:
    label = summary["coverage_label"].iloc[0]
    st.caption(
        f"Digital twin view for {selected_household} | {label}"
    )

if coverage is not None:
    c1, c2, c3, c4, c5, c6 = st.columns(6)

    c1.metric("Valid household-hours", f"{coverage['valid_hours']:,}")
    c2.metric("Total litres", f"{usage['consumption_litres'].sum():,.0f}")
    c3.metric(
        "Average litres/hour",
        f"{usage['consumption_litres'].mean():.1f}",
    )
    c4.metric("Unusual-usage alerts", f"{len(alerts):,}")
    c5.metric("Data coverage", f"{coverage['coverage_percent']:.1f}%")
    c6.metric("Glitch hours", f"{coverage['glitch_hours']:,}")

if model_metrics is not None:
    m1, m2 = st.columns(2)

    m1.metric(
        "Random Forest MAE",
        f"{model_metrics['mae']:.2f} L/h",
        delta=(
            f"{model_metrics['mae_improvement']:.1f}% "
            "better than baseline"
        ),
    )

    m2.metric(
        "Random Forest RMSE",
        f"{model_metrics['rmse']:.2f} L/h",
        delta=(
            f"{model_metrics['rmse_improvement']:.1f}% "
            "better than baseline"
        ),
    )

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "Overview",
        "Digital Twin",
        "Sustainability",
        "What-if",
        "Alerts",
    ]
)

with tab1:
    st.subheader("Forecast accuracy and household comparison")

    if selected_household == "All households":
        # Avoid duplicate metric columns from the summary table. If both
        # tables contain the same names, pandas adds suffixes (for example,
        # rf_mae_x/rf_mae_y), which caused the original KeyError.
        metric_columns = [
            "status",
            "rf_mae",
            "rf_rmse",
            "mae_improvement_percent",
        ]
        metrics = sources["metrics"]
        available_metric_columns = [
            column for column in metric_columns if column in metrics.columns
        ]
        summary_for_ranking = sources["summary"].drop(
            columns=[
                column
                for column in metric_columns
                if column in sources["summary"].columns
            ],
            errors="ignore",
        )
        ranking = summary_for_ranking.merge(
            metrics[["household"] + available_metric_columns],
            on="household",
            how="left",
        )

        display_columns = [
            "household",
            "coverage_percent",
            "coverage_label",
            "temporary_glitch_hours",
            "rf_mae",
            "rf_rmse",
            "mae_improvement_percent",
            "status",
        ]
        # Keep the dashboard usable even if an optional metric is absent.
        for column in display_columns:
            if column not in ranking.columns:
                ranking[column] = pd.NA

        ranking = ranking[display_columns].sort_values(
            "rf_mae", na_position="last"
        )

        st.dataframe(
            ranking,
            use_container_width=True,
            hide_index=True,
        )

    if len(forecast_by_time) == 0:
        st.warning("No walk-forward forecast data is available.")
    else:
        days_to_show = st.slider(
            "Show latest forecast days",
            min_value=7,
            max_value=180,
            value=30,
            step=7,
        )

        latest_time = forecast_by_time["timestamp"].max()
        chart_data = forecast_by_time[
            forecast_by_time["timestamp"]
            >= latest_time - pd.Timedelta(days=days_to_show)
        ]

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=chart_data["timestamp"],
                y=chart_data["actual_litres"],
                name="Actual",
                line=dict(color="#1565C0"),
            )
        )

        fig.add_trace(
            go.Scatter(
                x=chart_data["timestamp"],
                y=chart_data["rf_prediction_litres"],
                name="Random Forest forecast",
                line=dict(color="#EF6C00", dash="dot"),
            )
        )

        fig.update_layout(
            height=430,
            xaxis_title="Time",
            yaxis_title="Litres per hour",
            legend=dict(orientation="h", y=1.10),
        )

        st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader("Digital Twin: expected versus actual consumption")

    if len(forecast_by_time) == 0:
        st.warning("No forecast data is available for this selection.")
    else:
        available_days = sorted(
            forecast_by_time["timestamp"].dt.date.unique()
        )

        preferred_day = dt.date(2021, 6, 23)

        default_index = (
            available_days.index(preferred_day)
            if preferred_day in available_days
            else len(available_days) - 1
        )

        selected_day = st.selectbox(
            "Select a day",
            available_days,
            index=default_index,
        )

        day_data = forecast_by_time[
            forecast_by_time["timestamp"].dt.date.eq(selected_day)
        ]

        actual_total = day_data["actual_litres"].sum()
        predicted_total = day_data["rf_prediction_litres"].sum()
        difference = actual_total - predicted_total

        d1, d2, d3 = st.columns(3)
        d1.metric("Actual use", f"{actual_total:,.0f} L")
        d2.metric("Twin expected", f"{predicted_total:,.0f} L")
        d3.metric("Difference", f"{difference:,.0f} L")

        day_alerts = alerts[
            alerts["timestamp"].dt.date.eq(selected_day)
        ]

        if len(day_alerts) > 0:
            st.warning(
                f"Unusual usage detected in {len(day_alerts)} hour(s)."
            )
        else:
            st.success(
                "No unusual-usage alert was detected on this day."
            )

        fig = go.Figure()

        fig.add_trace(
            go.Bar(
                x=day_data["timestamp"],
                y=day_data["actual_litres"],
                name="Actual",
                marker_color="#1565C0",
            )
        )

        fig.add_trace(
            go.Scatter(
                x=day_data["timestamp"],
                y=day_data["rf_prediction_litres"],
                name="Twin expected",
                line=dict(color="#EF6C00", dash="dot"),
            )
        )

        fig.update_layout(
            height=420,
            xaxis_title="Hour",
            yaxis_title="Litres per hour",
            legend=dict(orientation="h", y=1.10),
        )

        st.plotly_chart(fig, use_container_width=True)

with tab3:
    st.subheader("Sustainability patterns")

    if len(usage_by_time) == 0:
        st.warning("No valid usage data is available.")
    else:
        daily = (
            usage_by_time.assign(
                date=usage_by_time["timestamp"].dt.date
            )
            .groupby("date", as_index=False)["actual_litres"]
            .sum()
        )

        night_usage = usage_by_time[
            usage_by_time["timestamp"].dt.hour.le(5)
        ]["actual_litres"].sum()

        total_usage = usage_by_time["actual_litres"].sum()
        night_share = 100 * night_usage / total_usage if total_usage else 0.0

        s1, s2, s3, s4 = st.columns(4)
        s1.metric(
            "Average litres/day",
            f"{daily['actual_litres'].mean():,.0f}",
        )
        s2.metric(
            "Highest day",
            f"{daily['actual_litres'].max():,.0f} L",
        )
        s3.metric(
            "Night use (0-5h)",
            f"{night_share:.1f}%",
        )
        s4.metric(
            "Potential alert excess",
            f"{alerts['positive_error_litres'].sum():,.0f} L",
        )

        daily_fig = go.Figure()

        daily_fig.add_trace(
            go.Bar(
                x=daily["date"],
                y=daily["actual_litres"],
                marker_color="#2E7D32",
            )
        )

        daily_fig.update_layout(
            height=350,
            xaxis_title="Date",
            yaxis_title="Litres per day",
        )

        st.plotly_chart(daily_fig, use_container_width=True)

        hourly_profile = (
            usage_by_time.assign(
                hour=usage_by_time["timestamp"].dt.hour
            )
            .groupby("hour", as_index=False)["actual_litres"]
            .mean()
        )

        profile_fig = go.Figure()

        profile_fig.add_trace(
            go.Bar(
                x=hourly_profile["hour"],
                y=hourly_profile["actual_litres"],
                marker_color="#7B1FA2",
            )
        )

        profile_fig.update_layout(
            height=350,
            xaxis_title="Hour of day",
            yaxis_title="Average litres per hour",
        )

        st.plotly_chart(profile_fig, use_container_width=True)

with tab4:
    st.subheader("What-if water saving estimate")

    peak_cut = st.slider(
        "Reduce peak-hour use (6-8 and 17-19) by %",
        0,
        50,
        10,
    )

    other_cut = st.slider(
        "Reduce all other hours by %",
        0,
        50,
        0,
    )

    reduce_alerts = st.checkbox(
        "Replace unusual-usage hours with expected use",
    )

    water_price = st.number_input(
        "Water price per m3",
        min_value=0.0,
        value=4.0,
        step=0.5,
    )

    scenario = usage_by_time.copy()

    if scenario.empty:
        st.warning("No valid usage data is available for this what-if scenario.")
    else:
        peak_hours = scenario["timestamp"].dt.hour.isin(
            [6, 7, 8, 17, 18, 19]
        )

        scenario["adjusted_litres"] = scenario["actual_litres"]
        scenario.loc[peak_hours, "adjusted_litres"] *= (
            1 - peak_cut / 100
        )
        scenario.loc[~peak_hours, "adjusted_litres"] *= (
            1 - other_cut / 100
        )

        if reduce_alerts and len(alerts) > 0:
            alert_forecasts = data_utils.aggregate_forecasts(
                scoped["predictions"]
            )[
                [
                    "timestamp",
                    "rf_prediction_litres",
                ]
            ]

            scenario = scenario.merge(
                alert_forecasts,
                on="timestamp",
                how="left",
            )

            alert_times = set(alerts["timestamp"])
            is_alert = scenario["timestamp"].isin(alert_times)

            scenario.loc[
                is_alert & scenario["rf_prediction_litres"].notna(),
                "adjusted_litres",
            ] = scenario.loc[
                is_alert & scenario["rf_prediction_litres"].notna(),
                "rf_prediction_litres",
            ]

        saved_litres = (
            scenario["actual_litres"].sum()
            - scenario["adjusted_litres"].sum()
        )

        observed_days = max(
            (scenario["timestamp"].max() - scenario["timestamp"].min()).days,
            1,
        )

        daily_saving = saved_litres / observed_days
        monthly_saving = daily_saving * 30
        monthly_cost_saving = monthly_saving / 1000 * water_price

        w1, w2, w3, w4 = st.columns(4)
        w1.metric("Saved in displayed data", f"{saved_litres:,.0f} L")
        w2.metric("Estimated daily saving", f"{daily_saving:,.1f} L")
        w3.metric("Estimated monthly saving", f"{monthly_saving:,.0f} L")
        w4.metric(
            "Estimated monthly cost saving",
            f"{monthly_cost_saving:,.2f}",
        )

    st.caption(
        "This is an illustrative conservation scenario. Water price is an "
        "assumption entered by the user."
    )

with tab5:
    st.subheader("Alerts: unusual usage")

    a1, a2, a3 = st.columns(3)
    a1.metric("Total alerts", f"{len(alerts):,}")
    a2.metric(
        "High severity",
        f"{int(alerts['severity'].eq('High').sum()):,}",
    )
    a3.metric(
        "Moderate severity",
        f"{int(alerts['severity'].eq('Moderate').sum()):,}",
    )

    if len(alerts) == 0:
        st.success("No unusual-usage alerts for this selection.")
    else:
        display_alerts = alerts[
            [
                "timestamp",
                "household",
                "severity",
                "actual_litres",
                "rf_prediction_litres",
                "positive_error_litres",
                "unusual_usage_threshold_litres",
            ]
        ].sort_values(
            ["severity", "positive_error_litres"],
            ascending=[True, False],
        )

        st.dataframe(
            display_alerts,
            use_container_width=True,
            hide_index=True,
        )

    st.caption(
        "An alert marks unusual usage relative to the model prediction. "
        "It is not a confirmed leak because the proxy dataset has no "
        "real leak labels."
    )
