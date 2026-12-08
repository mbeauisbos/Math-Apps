import streamlit as st
import numpy as np
import pandas as pd
import altair as alt

st.set_page_config(page_title="Function & Tangent Visualizer", layout="wide")
st.title("Function & Tangent Line Explorer")

# --- Sidebar Controls ---
st.sidebar.header("Parameters")

func_choice = st.sidebar.selectbox(
    "Select a function f(x):",
    ["x²", "x³", "x⁴", "xⁿ", "1/x", "√x", "eˣ", "ln(x)", "cos(x)", "sin(x)"]
)

# Conditional slider for power n
n_val = 2
if func_choice == "xⁿ":
    n_val = st.sidebar.slider("Exponent (n)", min_value=-5, max_value=10, value=5, step=1)

# Adjust slider bounds based on function domain
if func_choice in ["√x", "ln(x)"]:
    min_a, max_a, default_a = 0.1, 10.0, 1.0
else:
    min_a, max_a, default_a = -5.0, 5.0, 1.0

a = st.sidebar.slider("Point of tangency (x = a)", min_value=min_a, max_value=max_a, value=default_a, step=0.1)

# --- Mathematical Definitions & Derivatives ---
def evaluate(func_name, x_arr, a_val, n):
    # Prevent division by zero at x = 0 for negative powers or 1/x
    if func_name == "1/x" or (func_name == "xⁿ" and n < 0):
        if np.isclose(a_val, 0.0, atol=1e-5):
            a_val = 0.1  # Safe fallback if slider hits 0

    if func_name == "x²":
        return x_arr**2, a_val**2, 2 * a_val, "x^2"
    elif func_name == "x³":
        return x_arr**3, a_val**3, 3 * (a_val**2), "x^3"
    elif func_name == "x⁴":
        return x_arr**4, a_val**4, 4 * (a_val**3), "x^4"
    elif func_name == "xⁿ":
        y_arr = np.where((n < 0) & (np.abs(x_arr) < 0.05), np.nan, x_arr**n)
        y_a = a_val**n
        dy_a = n * (a_val**(n - 1)) if n != 0 else 0
        return y_arr, y_a, dy_a, f"x^{{{n}}}"
    elif func_name == "1/x":
        # Split domain around asymptote x = 0 to avoid vertical connecting line
        y_arr = np.where(np.abs(x_arr) < 0.05, np.nan, 1 / x_arr)
        return y_arr, 1 / a_val, -1 / (a_val**2), r"\frac{1}{x}"
    elif func_name == "√x":
        return np.sqrt(x_arr), np.sqrt(a_val), 1 / (2 * np.sqrt(a_val)), r"\sqrt{x}"
    elif func_name == "eˣ":
        return np.exp(x_arr), np.exp(a_val), np.exp(a_val), "e^x"
    elif func_name == "ln(x)":
        return np.log(x_arr), np.log(a_val), 1 / a_val, r"\ln(x)"
    elif func_name == "cos(x)":
        return np.cos(x_arr), np.cos(a_val), -np.sin(a_val), r"\cos(x)"
    elif func_name == "sin(x)":
        return np.sin(x_arr), np.sin(a_val), np.cos(a_val), r"\sin(x)"

# --- Domain Generation ---
if func_choice in ["√x", "ln(x)"]:
    x = np.linspace(0.01, 10.5, 500)
else:
    x = np.linspace(-6, 6, 500)

y, y_a, slope, latex_str = evaluate(func_choice, x, a, n_val)

# Tangent line equation: T(x) = f(a) + f'(a)*(x - a)
x_tan = np.linspace(a - 3, a + 3, 100)
y_tan = y_a + slope * (x_tan - a)

# --- Display Equations & Metrics ---
col1, col2, col3 = st.columns(3)
col1.latex(rf"f(x) = {latex_str}")
col2.metric("Point (a, f(a))", f"({a:.2f}, {y_a:.2f})")
col3.metric("Slope f'(a)", f"{slope:.2f}")

st.latex(rf"\text{{Tangent Line: }} y = {slope:.2f}(x - {a:.2f}) + {y_a:.2f}")

# --- Plotting with Altair (Pre-installed on Streamlit Cloud) ---
df_func = pd.DataFrame({"x": x, "y": y})
df_tan = pd.DataFrame({"x": x_tan, "y": y_tan})
df_point = pd.DataFrame({"x": [a], "y": [y_a]})

# Viewport clamping
y_min_view = float(max(np.nanmin(y) - 2, y_a - 10, -15))
y_max_view = float(min(np.nanmax(y) + 2, y_a + 10, 15))
if y_min_view >= y_max_view:
    y_min_view, y_max_view = float(y_a - 5), float(y_a + 5)

scale_x = alt.Scale(domain=[float(min(x)), float(max(x))])
scale_y = alt.Scale(domain=[y_min_view, y_max_view], clamp=True)

# Coordinate axes (x = 0 and y = 0)
x_axis_line = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="gray", strokeWidth=1).encode(y="y")
y_axis_line = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="gray", strokeWidth=1).encode(x="x")

# Main function curve
curve_chart = alt.Chart(df_func).mark_line(strokeWidth=3, color="#1f77b4").encode(
    x=alt.X("x", scale=scale_x, title="x"),
    y=alt.Y("y", scale=scale_y, title="f(x)"),
    tooltip=[alt.Tooltip("x", format=".2f"), alt.Tooltip("y", format=".2f")]
)

# Tangent line
tan_chart = alt.Chart(df_tan).mark_line(strokeWidth=2, strokeDash=[6, 4], color="#ff7f0e").encode(
    x=alt.X("x", scale=scale_x),
    y=alt.Y("y", scale=scale_y)
)

# Point of tangency
point_chart = alt.Chart(df_point).mark_circle(size=120, color="#d62728", opacity=1).encode(
    x=alt.X("x", scale=scale_x),
    y=alt.Y("y", scale=scale_y),
    tooltip=[alt.Tooltip("x", title="a", format=".2f"), alt.Tooltip("y", title="f(a)", format=".2f")]
)

chart = (x_axis_line + y_axis_line + curve_chart + tan_chart + point_chart).properties(
    height=550
).interactive()

st.altair_chart(chart, use_container_width=True)
