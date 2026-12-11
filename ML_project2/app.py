import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from datetime import datetime

# ----------------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------------

st.set_page_config(
    page_title="Rainfall Prediction System",
    page_icon="🌧️",
    layout="wide"
)

# ----------------------------------------------------------
# CACHE
# ----------------------------------------------------------

@st.cache_data
def load_lookup():
    return pd.read_csv("lookup.csv")


@st.cache_data
def load_comparison():
    return pd.read_csv("comparison.csv")


@st.cache_resource
def load_models():

    linear = joblib.load("linear_model.pkl")

    xgb = joblib.load("xgboost.pkl")

    return linear, xgb


lookup = load_lookup()

comparison = load_comparison()

linear_model, xgb_model = load_models()

models = {
    "Linear Regression": linear_model,
    "XGBoost": xgb_model
}

# ----------------------------------------------------------
# FAST DICTIONARIES
# ----------------------------------------------------------

state_to_code = (
    lookup
    .drop_duplicates("state_name")
    .set_index("state_name")["state_code"]
    .to_dict()
)

district_to_code = (
    lookup
    .drop_duplicates("district_name")
    .set_index("district_name")["district_code"]
    .to_dict()
)

state_to_district = {}

for state in lookup["state_name"].unique():

    state_to_district[state] = sorted(

        lookup[
            lookup["state_name"] == state
        ]["district_name"].unique()

    )

# ----------------------------------------------------------
# SIDEBAR
# ----------------------------------------------------------

st.sidebar.title("🌧️ Rainfall Prediction")

page = st.sidebar.radio(

    "Navigation",

    [

        "🏠 Home",

        "📂 Dataset",

        "📊 Model Comparison",

        "🌦 Predict Rainfall"

    ]

)

# ==========================================================
# HOME
# ==========================================================

if page == "🏠 Home":

    st.title("🌧️ Rainfall Prediction System")

    st.markdown("---")

    c1, c2, c3 = st.columns(3)

    with c1:

        st.metric(

            "States",

            lookup["state_name"].nunique()

        )

    with c2:

        st.metric(

            "Districts",

            lookup["district_name"].nunique()

        )

    with c3:

        st.metric(

            "Models",

            2

        )

    st.markdown("---")

    st.subheader("Project Description")

    st.write("""

This project predicts rainfall using Machine Learning.

### Models Used

✅ Linear Regression

✅ XGBoost

### Features

- State

- District

- Year

- Month

- Day

- Day of Week

- Day of Year

- Quarter

- Week of Year

### Dataset

2009 - 2021

### Prediction

Predict rainfall for future dates.

""")

# ==========================================================
# DATASET
# ==========================================================

elif page == "📂 Dataset":

    st.title("Dataset Explorer")
    uploaded_file = st.file_uploader(
        "Upload New Dataset",
        type="csv"
    )
    if uploaded_file is not None:
        uploaded_df = pd.read_csv(uploaded_file)
        st.success("Dataset Uploaded Successfully")
        st.dataframe(uploaded_df.head())
        if st.button("Train XGBoost"):
            st.info("Training Started...")
            features = [
                "state_code",
                "district_code",
                "year",
                "month",
                "day",
                "dayofweek",
                "dayofyear",
                "quarter",
                "weekofyear"
            ]
            target = "actual"
            X = uploaded_df[features]
            y = uploaded_df[target]
            from sklearn.model_selection import train_test_split
            X_train,X_test,y_train,y_test = train_test_split(
                X,
                y,
                test_size=0.2,
                random_state=42
            )
            # model = XGBRegressor(
            #     n_estimators=300,
            #     learning_rate=0.05,
            #     max_depth=8,
            #     random_state=42,
            #     objective="reg:squarederror"
            
        #     model.fit(X_train,y_train)
        #     pred = model.predict(X_test)
        #     from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
        #     mae = mean_absolute_error(y_test,pred)
        #     rmse = mean_squared_error(y_test,pred)**0.5
        #     r2 = r2_score(y_test,pred)
        #     joblib.dump(
        #         model,
        #         "xgboost.pkl"
        #     )
        #     st.success("Training Completed")
        #     st.metric("MAE",round(mae,4))
        #     st.metric("RMSE",round(rmse,4))
        #     st.metric("R²",round(r2,4))
        # st.write("Rows :", len(uploaded_df))
        # st.write("Columns :", len(uploaded_df.columns))

    if st.button("Load Dataset"):

        with st.spinner("Loading Dataset..."):

            df = pd.read_csv("processed_data.csv")

        st.success("Dataset Loaded")

        st.write(df.head(100))

        st.markdown("---")

        a, b, c = st.columns(3)

        with a:

            st.metric(

                "Rows",

                f"{len(df):,}"

            )

        with b:

            st.metric(

                "Columns",

                len(df.columns)

            )

        with c:

            st.metric(

                "States",

                df["state_name"].nunique()

            )

        fig = px.histogram(

            df,

            x="actual",

            nbins=50,

            title="Rainfall Distribution"

        )

        st.plotly_chart(

            fig,

            use_container_width=True

        )

# ==========================================================
# MODEL COMPARISON
# ==========================================================

elif page == "📊 Model Comparison":

    st.title("Linear Regression vs XGBoost")

    st.dataframe(

        comparison,

        use_container_width=True

    )

    st.markdown("---")

    c1, c2 = st.columns(2)

    with c1:

        fig = px.bar(

            comparison,

            x="Model",

            y="R2",

            color="Model",

            text="R2",

            title="R² Comparison"

        )

        st.plotly_chart(

            fig,

            use_container_width=True

        )

    with c2:

        fig = px.bar(

            comparison,

            x="Model",

            y="RMSE",

            color="Model",

            text="RMSE",

            title="RMSE Comparison"

        )

        st.plotly_chart(

            fig,

            use_container_width=True

        )

    linear = comparison[
        comparison["Model"] == "Linear Regression"
    ].iloc[0]

    xgb = comparison[
        comparison["Model"] == "XGBoost"
    ].iloc[0]

    st.markdown("---")

    c1, c2 = st.columns(2)

    with c1:

        st.subheader("Linear Regression")

        st.metric("R²", round(linear["R2"],4))

        st.metric("RMSE", round(linear["RMSE"],4))

        st.metric("MAE", round(linear["MAE"],4))

    with c2:

        st.subheader("XGBoost")

        st.metric("R²", round(xgb["R2"],4))

        st.metric("RMSE", round(xgb["RMSE"],4))

        st.metric("MAE", round(xgb["MAE"],4))

    st.markdown("---")

    if xgb["R2"] > linear["R2"]:

        st.success(

            "🏆 XGBoost performs better than Linear Regression."

        )

    else:

        st.success(

            "🏆 Linear Regression performs better."

        )

# ==========================================================
# PREDICT RAINFALL
# ==========================================================

elif page == "🌦 Predict Rainfall":

    st.title("🌦 Rainfall Prediction")

    st.markdown("Select the details below and click **Predict Rainfall**.")

    col1, col2 = st.columns(2)

    with col1:

        st.info("Prediction Model : XGBoost")
        state = st.selectbox(
            "🌍 State",
            sorted(state_to_district.keys())
        )
        district = st.selectbox(
            "🏙 District",
            state_to_district[state]
        )

    with col2:

        selected_date = st.date_input(
    "📅 Select Date"
        )

        year = selected_date.year

        month = selected_date.month

        day = selected_date.day

        st.markdown("---")

    if st.button(
        "🌧 Predict Rainfall",
        use_container_width=True
    ):

        try:

            date = datetime(year, month, day)

        except ValueError:

            st.error("Invalid Date")

            st.stop()

        state_code = state_to_code[state]

        district_code = district_to_code[district]

        sample = pd.DataFrame({

            "state_code":[state_code],

            "district_code":[district_code],

            "year":[year],

            "month":[month],

            "day":[day],

            "dayofweek":[date.weekday()],

            "dayofyear":[date.timetuple().tm_yday],

            "quarter":[((month-1)//3)+1],

            "weekofyear":[date.isocalendar()[1]]

        })

        model = xgb_model

        prediction = model.predict(sample)[0]

        st.markdown("---")

        c1, c2, c3 = st.columns(3)

        with c1:

            st.metric(
                "State",
                state
            )

        with c2:

            st.metric(
                "District",
                district
            )

        with c3:
            st.metric(
                "Model",
                "XGBoost"
            )

        st.markdown("## 🌧 Predicted Rainfall")

        st.success(
            f"{prediction:.2f} mm"
        )

        if prediction < 2:

            st.info("Very Low Rainfall")

        elif prediction < 10:

            st.success("Light Rainfall")

        elif prediction < 35:

            st.warning("Moderate Rainfall")

        else:

            st.error("Heavy Rainfall")

        st.markdown("---")

        st.subheader("Prediction Summary")

        summary = pd.DataFrame({

            "State":[state],

            "District":[district],

            "Date":[date.strftime("%d %B %Y")],

            "Model":["XG_boost"],

            "Predicted Rainfall (mm)":[round(prediction,2)]

        })

        st.dataframe(
            summary,
            use_container_width=True
        )

st.sidebar.markdown("---")
st.sidebar.success("Developed using Streamlit")
