import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linprog


# -------------------------
# 1. Application settings
# -------------------------

st.set_page_config(
    page_title="LabBench",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 LabBench")
st.write("Your personal engineering laboratory and data-analysis toolkit.")
st.divider()


# -------------------------
# 2. Upload experimental data
# -------------------------

st.header("1. Experimental Data")

uploaded_file = st.file_uploader(
    "Upload your experimental data (CSV)",
    type=["csv"]
)

if uploaded_file is not None:
    try:
        data = pd.read_csv(uploaded_file)
    except Exception as error:
        st.error(f"Unable to read CSV file: {error}")
        st.stop()

    if data.empty:
        st.error("The uploaded CSV file contains no measurements.")
        st.stop()

    st.subheader("Dataset Preview")
    st.dataframe(data)

    st.write("Number of measurements:", len(data))
    st.write("Number of variables:", len(data.columns))


    # -------------------------
    # 3. Select variables
    # -------------------------

    st.header("2. Graph Configuration")

    numeric_columns = data.select_dtypes(include="number").columns.tolist()

    if len(numeric_columns) < 2:
        st.error("At least two numerical columns are required.")
        st.stop()

    col1, col2 = st.columns(2)

    with col1:
        x_column = st.selectbox("Select X-axis", numeric_columns)

    with col2:
        y_options = [column for column in numeric_columns if column != x_column]
        y_column = st.selectbox("Select Y-axis", y_options)


    # -------------------------
    # 4. Axis units
    # -------------------------

    st.subheader("Axis Units")

    col1, col2 = st.columns(2)

    with col1:
        x_unit = st.text_input(
            "X-axis unit",
            placeholder="e.g. s, A, m"
        )

    with col2:
        y_unit = st.text_input(
            "Y-axis unit",
            placeholder="e.g. V, m, kg"
        )


    # -------------------------
    # 5. Uncertainty settings
    # -------------------------

    st.header("3. Measurement Uncertainty")


    def uncertainty_input(axis):
        """Collect uncertainty from None, a manual value, or a CSV column."""

        st.subheader(f"{axis}-axis uncertainty")

        mode = st.radio(
            "Uncertainty source",
            ["None", "Manual", "CSV column"],
            key=f"{axis}_uncertainty_mode",
            horizontal=True
        )

        if mode == "None":
            return None

        if mode == "Manual":
            return st.number_input(
                "Enter absolute uncertainty (±)",
                min_value=0.0,
                value=0.0,
                step=0.01,
                format="%.6f",
                key=f"{axis}_manual_uncertainty"
            )

        available_columns = [
            column for column in numeric_columns
            if column not in (x_column, y_column)
        ]

        if not available_columns:
            st.error(
                "You selected CSV-column uncertainty, but there are no "
                "additional numerical columns available. Add an uncertainty "
                "column or choose another uncertainty mode."
            )
            st.stop()

        uncertainty_column = st.selectbox(
            "Select uncertainty column",
            available_columns,
            key=f"{axis}_uncertainty_column"
        )

        return data[uncertainty_column].to_numpy(dtype=float)


    col1, col2 = st.columns(2)

    with col1:
        x_uncertainty = uncertainty_input("X")

    with col2:
        y_uncertainty = uncertainty_input("Y")


    # -------------------------
    # 6. Validate and standardise uncertainty
    # -------------------------

    def standardise_uncertainty(value, number_of_measurements, axis_name):
        """
        Convert manual uncertainty to an array and validate all uncertainty
        inputs. Return None only when the user selected 'None'.
        """

        if value is None:
            return None

        if np.isscalar(value):
            values = np.full(number_of_measurements, value, dtype=float)
        else:
            values = np.asarray(value, dtype=float)

        if values.ndim != 1 or len(values) != number_of_measurements:
            st.error(
                f"{axis_name}-axis uncertainty must contain exactly "
                f"{number_of_measurements} values."
            )
            st.stop()

        if not np.all(np.isfinite(values)):
            st.error(
                f"{axis_name}-axis uncertainty contains missing or "
                "non-finite values."
            )
            st.stop()

        if np.any(values < 0):
            st.error(f"{axis_name}-axis uncertainty cannot be negative.")
            st.stop()

        return values


    dx = standardise_uncertainty(x_uncertainty, len(data), "X")
    dy = standardise_uncertainty(y_uncertainty, len(data), "Y")


    # -------------------------
    # 7. Prepare and validate X and Y
    # -------------------------

    st.header("4. Data Visualisation")

    x = data[x_column].to_numpy(dtype=float)
    y = data[y_column].to_numpy(dtype=float)

    if len(x) < 2 or len(y) < 2:
        st.error("At least two measurements are required for linear regression.")
        st.stop()

    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        st.error(
            "The selected X and Y columns must contain only finite numerical "
            "values. Check for missing values (NaN) or infinity."
        )
        st.stop()

    if len(np.unique(x)) < 2:
        st.error(
            "The X column must contain at least two distinct values "
            "to calculate a linear regression."
        )
        st.stop()


    # -------------------------
    # 8. Best-fit linear regression
    # -------------------------

    m, c = np.polyfit(x, y, 1)

    x_fit = np.linspace(np.min(x), np.max(x), 100)

    fig, ax = plt.subplots()

    ax.errorbar(
        x,
        y,
        xerr=dx,
        yerr=dy,
        fmt="x",
        capsize=4,
        label="Experimental data"
    )

    # The best-fit line is always plotted, even when no uncertainty is supplied.
    ax.plot(
        x_fit,
        m * x_fit + c,
        label="Best fit"
    )


    # -------------------------
    # 9. Graphical worst-fit calculation
    # -------------------------

    worst_fit_available = False

    m_steep = c_steep = None
    m_shallow = c_shallow = None

    dm = dc = None

    if dx is not None or dy is not None:

        # Treat an axis with no supplied uncertainty as having zero uncertainty
        # for the purpose of constructing the measurement rectangles.
        dx_array = dx if dx is not None else np.zeros(len(x))
        dy_array = dy if dy is not None else np.zeros(len(y))

        x_low = x - dx_array
        x_high = x + dx_array
        y_low = y - dy_array
        y_high = y + dy_array

        feasible_solutions = []

        # Solve the positive- and negative-gradient feasible regions separately.
        # This avoids assuming that the best-fit gradient has the same sign as
        # every feasible worst-fit gradient.
        for gradient_sign in ("positive", "negative"):

            A = []
            b = []

            if gradient_sign == "positive":
                gradient_bounds = (0, None)

                for i in range(len(x)):
                    # c >= y_low - m*x_high
                    A.append([-x_high[i], -1])
                    b.append(-y_low[i])

                    # c <= y_high - m*x_low
                    A.append([x_low[i], 1])
                    b.append(y_high[i])

            else:
                gradient_bounds = (None, 0)

                for i in range(len(x)):
                    # c >= y_low - m*x_low
                    A.append([-x_low[i], -1])
                    b.append(-y_low[i])

                    # c <= y_high - m*x_high
                    A.append([x_high[i], 1])
                    b.append(y_high[i])

            A = np.asarray(A, dtype=float)
            b = np.asarray(b, dtype=float)

            # Find minimum and maximum feasible gradients, and retain the
            # corresponding intercepts for plotting the two extreme-gradient lines.
            for objective in ([1, 0], [-1, 0], [0, 1], [0, -1]):
                result = linprog(
                    c=objective,
                    A_ub=A,
                    b_ub=b,
                    bounds=[gradient_bounds, (None, None)],
                    method="highs"
                )

                if result.success and np.all(np.isfinite(result.x)):
                    feasible_solutions.append(result.x)

        if feasible_solutions:
            solutions = np.asarray(feasible_solutions)

            # The first column contains gradients; the second contains intercepts.
            gradient_values = solutions[:, 0]
            intercept_values = solutions[:, 1]

            min_gradient_index = np.argmin(gradient_values)
            max_gradient_index = np.argmax(gradient_values)

            m_shallow, c_shallow = solutions[min_gradient_index]
            m_steep, c_steep = solutions[max_gradient_index]

            gradient_min = np.min(gradient_values)
            gradient_max = np.max(gradient_values)
            intercept_min = np.min(intercept_values)
            intercept_max = np.max(intercept_values)

            # These are half-range graphical estimates. They are not regression
            # standard errors, and the best-fit coefficients need not be the
            # midpoint of the feasible parameter ranges.
            dm = (gradient_max - gradient_min) / 2
            dc = (intercept_max - intercept_min) / 2

            worst_fit_available = True

            ax.plot(
                x_fit,
                m_steep * x_fit + c_steep,
                "--",
                label="Steepest feasible fit"
            )

            ax.plot(
                x_fit,
                m_shallow * x_fit + c_shallow,
                "--",
                label="Shallowest feasible fit"
            )

        else:
            st.warning(
                "No feasible straight line was found within the supplied "
                "uncertainty rectangles. Check the measurements and uncertainty "
                "values. The best-fit line is still displayed."
            )


    # -------------------------
    # 10. Display regression results
    # -------------------------

    gradient_unit = (
        f"{y_unit}/{x_unit}"
        if x_unit and y_unit
        else ""
    )

    intercept_unit = y_unit

    st.subheader("Regression Equation")

    if worst_fit_available:
        st.latex(
            rf"y = ({m:.4g} \pm {dm:.2g})x "
            rf"+ ({c:.4g} \pm {dc:.2g})"
        )

        st.caption(
            "The displayed uncertainties are estimated graphical half-ranges, "
            "not regression standard errors."
        )

        st.write(
            f"Best-fit gradient: {m:.6g} ± {dm:.3g} {gradient_unit}"
        )

        st.write(
            f"Best-fit intercept: {c:.6g} ± {dc:.3g} {intercept_unit}"
        )

    elif dx is None and dy is None:
        st.latex(rf"y = {m:.4g}x + {c:.4g}")

        st.info(
            "No measurement uncertainty supplied. The best-fit line is available, "
            "but graphical worst-fit uncertainties cannot be calculated."
        )

    else:
        st.latex(rf"y = {m:.4g}x + {c:.4g}")

        st.info(
            "The best-fit equation is available, but graphical uncertainty "
            "estimates could not be calculated because no feasible worst-fit "
            "solution was found."
        )


    # -------------------------
    # 11. Graph labels and equation annotation
    # -------------------------

    ax.set_xlabel(f"{x_column} ({x_unit})" if x_unit else x_column)
    ax.set_ylabel(f"{y_column} ({y_unit})" if y_unit else y_column)
    ax.set_title(f"{y_column} against {x_column}")
    ax.grid(True)
    ax.legend()

    if worst_fit_available:
        equation_text = (
            rf"$y=({m:.3g}\pm{dm:.2g})x"
            rf"+({c:.3g}\pm{dc:.2g})$"
        )
    else:
        equation_text = rf"$y={m:.3g}x+{c:.3g}$"

    ax.text(
        0.05,
        0.95,
        equation_text,
        transform=ax.transAxes,
        verticalalignment="top",
        bbox=dict(
            boxstyle="round",
            facecolor="white",
            alpha=0.8
        )
    )

    st.pyplot(fig)
    plt.close(fig)


    # -------------------------
    # 12. Statistical analysis
    # -------------------------

    st.header("5. Statistical Analysis")

    detail = st.radio(
        "Analysis detail",
        ["Simple", "Detailed"],
        horizontal=True
    )

    selected_data = data[[x_column, y_column]]

    if detail == "Simple":
        st.write("Mean values:")
        st.write(selected_data.mean())

    else:
        st.write("Descriptive statistics:")
        st.dataframe(selected_data.describe())

        st.write(
            "Standard deviation measures how spread out the measurements "
            "are around their mean."
        )

else:
    st.info("Upload a CSV file to begin analysing your experiment.")
