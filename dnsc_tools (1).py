
import pandas as pd


def load_data(file_path):
    """Load the coffee shop sales dataset."""
    df = pd.read_excel(file_path)
    return df


def prepare_data(df):
    """Create additional variables for sales and demand analysis."""

    df = df.copy()

    df["revenue"] = df["transaction_qty"] * df["unit_price"]

    df["transaction_date"] = pd.to_datetime(df["transaction_date"])

    df["hour"] = pd.to_datetime(
        df["transaction_time"].astype(str),
        format="%H:%M:%S"
    ).dt.hour

    df["day_of_week"] = df["transaction_date"].dt.day_name()

    df["month"] = df["transaction_date"].dt.month_name()

    df["is_weekend"] = df["transaction_date"].dt.dayofweek >= 5

    return df


def sales_summary(df):
    """Calculate key performance indicators for coffee shop sales."""

    summary = {
        "Total Revenue": df["revenue"].sum(),
        "Total Transactions": df["transaction_id"].nunique(),
        "Total Units Sold": df["transaction_qty"].sum(),
        "Average Transaction Value": (
            df["revenue"].sum() / df["transaction_id"].nunique()
        )
    }

    return summary

import matplotlib.pyplot as plt
import seaborn as sns


def plot_store_revenue(df):
    """Create a bar chart comparing revenue by store location."""

    store_sales = df.groupby("store_location")["revenue"].sum()

    store_sales = store_sales.sort_values(ascending=False)

    plt.figure(figsize=(10, 6))

    sns.barplot(
        x=store_sales.index,
        y=store_sales.values,
        color="saddlebrown"
    )

    plt.title("Total Revenue by Coffee Shop Location")
    plt.xlabel("Store Location")
    plt.ylabel("Total Revenue ($)")
    plt.tight_layout()
    plt.show()


def plot_category_revenue(df):
    """Display total revenue by product category."""

    category_sales = df.groupby("product_category")["revenue"].sum()

    category_sales = category_sales.sort_values(ascending=False)

    plt.figure(figsize=(12, 6))

    sns.barplot(
        x=category_sales.values,
        y=category_sales.index,
        color="peru"
    )

    plt.title("Total Revenue by Product Category")
    plt.xlabel("Total Revenue ($)")
    plt.ylabel("Product Category")
    plt.tight_layout()
    plt.show()


def plot_category_revenue(df):
    """Display total revenue by product category."""

    category_sales = df.groupby("product_category")["revenue"].sum()

    category_sales = category_sales.sort_values(ascending=False)

    plt.figure(figsize=(12, 6))

    sns.barplot(
        x=category_sales.values,
        y=category_sales.index,
        color="peru"
    )

    plt.title("Total Revenue by Product Category")
    plt.xlabel("Total Revenue ($)")
    plt.ylabel("Product Category")
    plt.tight_layout()
    plt.show()


def plot_hourly_demand(df):
    """Display transaction volume by hour of the day."""

    hourly_sales = df.groupby("hour")["transaction_id"].nunique()

    plt.figure(figsize=(12, 6))

    plt.plot(
        hourly_sales.index,
        hourly_sales.values,
        marker="o",
        color="saddlebrown",
        linewidth=2
    )

    plt.title("Customer Demand by Hour")
    plt.xlabel("Hour of the Day")
    plt.ylabel("Number of Transactions")
    plt.xticks(hourly_sales.index)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_daily_demand(df):
    """Display transaction volume by day of the week."""

    days = ["Monday", "Tuesday", "Wednesday", "Thursday",
            "Friday", "Saturday", "Sunday"]

    daily_sales = df.groupby("day_of_week")["transaction_id"].nunique()

    daily_sales = daily_sales.reindex(days)

    plt.figure(figsize=(12, 6))

    sns.barplot(
        x=daily_sales.index,
        y=daily_sales.values,
        color="peru"
    )

    plt.title("Customer Demand by Day of the Week")
    plt.xlabel("Day of the Week")
    plt.ylabel("Number of Transactions")
    plt.tight_layout()
    plt.show()


def plot_demand_heatmap(df):
    """Visualize transaction volume by day and hour."""

    days = ["Monday", "Tuesday", "Wednesday", "Thursday",
            "Friday", "Saturday", "Sunday"]

    demand_table = df.pivot_table(
        index="day_of_week",
        columns="hour",
        values="transaction_id",
        aggfunc="nunique",
        fill_value=0
    )

    demand_table = demand_table.reindex(days)

    plt.figure(figsize=(14, 6))

    sns.heatmap(
        demand_table,
        cmap="YlOrBr",
        annot=True,
        fmt="g"
    )

    plt.title("Customer Demand by Day and Hour")
    plt.xlabel("Hour of the Day")
    plt.ylabel("Day of the Week")
    plt.tight_layout()
    plt.show()

import plotly.express as px


def plot_monthly_revenue(df):
    """Create an interactive monthly revenue comparison."""

    monthly_sales = df.copy()

    monthly_sales["year_month"] = (
        monthly_sales["transaction_date"]
        .dt.to_period("M")
        .astype(str)
    )

    monthly_sales = monthly_sales.groupby(
        ["year_month", "store_location"]
    )["revenue"].sum().reset_index()

    fig = px.line(
        monthly_sales,
        x="year_month",
        y="revenue",
        color="store_location",
        markers=True,
        title="Monthly Revenue by Store Location",
        labels={
            "year_month": "Month",
            "revenue": "Total Revenue ($)",
            "store_location": "Store Location"
        }
    )

    fig.show()


def create_model_data(df):
    """Prepare hourly transaction data for predictive modeling."""

    model_data = df.groupby(
        ["transaction_date", "hour", "store_location"]
    )["transaction_id"].nunique().reset_index()

    model_data = model_data.rename(
        columns={"transaction_id": "demand"}
    )

    model_data["day_of_week"] = (
        model_data["transaction_date"].dt.dayofweek
    )

    model_data["month"] = (
        model_data["transaction_date"].dt.month
    )

    model_data["is_weekend"] = (
        model_data["day_of_week"] >= 5
    ).astype(int)

    model_data = model_data.sort_values(
        ["transaction_date", "hour", "store_location"]
    ).reset_index(drop=True)

    return model_data


def split_model_data(model_data):
    """Split the dataset chronologically into training and testing sets."""

    dates = sorted(model_data["transaction_date"].unique())

    split_index = int(len(dates) * 0.8)

    cutoff_date = dates[split_index]

    X = model_data[
        ["hour", "day_of_week", "month",
         "is_weekend", "store_location"]
    ]

    X = pd.get_dummies(
        X,
        columns=["store_location"],
        dtype=int
    )

    y = model_data["demand"]

    train_mask = model_data["transaction_date"] < cutoff_date

    X_train = X[train_mask]
    X_test = X[~train_mask]

    y_train = y[train_mask]
    y_test = y[~train_mask]

    return X_train, X_test, y_train, y_test

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor


def train_models(X_train, y_train):
    """Train two regression models for customer demand prediction."""

    linear_model = LinearRegression()

    linear_model.fit(X_train, y_train)

    random_forest = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    random_forest.fit(X_train, y_train)

    return linear_model, random_forest

import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def evaluate_model(y_test, predictions):
    """Calculate regression model performance metrics."""

    results = {
        "MAE": mean_absolute_error(y_test, predictions),

        "RMSE": np.sqrt(
            mean_squared_error(y_test, predictions)
        ),

        "R-squared": r2_score(y_test, predictions)
    }

    return results


def plot_model_comparison(results):
    """Compare prediction errors across regression models."""

    results[["MAE", "RMSE"]].plot(
        kind="bar",
        figsize=(10, 6),
        color=["saddlebrown", "peru"]
    )

    plt.title("Machine Learning Model Performance")
    plt.xlabel("Regression Model")
    plt.ylabel("Prediction Error (Transactions)")
    plt.xticks(rotation=0)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_model_comparison(results):
    """Compare prediction errors across regression models."""

    results[["MAE", "RMSE"]].plot(
        kind="bar",
        figsize=(10, 6),
        color=["saddlebrown", "peru"]
    )

    plt.title("Machine Learning Model Performance")
    plt.xlabel("Regression Model")
    plt.ylabel("Prediction Error (Transactions)")
    plt.xticks(rotation=0)
    plt.legend()
    plt.tight_layout()
    plt.show()


def baseline_model(y_train, y_test):
    """Predict demand using average historical transaction volume."""

    average_demand = y_train.mean()

    predictions = np.full(len(y_test), average_demand)

    return predictions


def plot_actual_predictions(y_test, predictions, model_name):
    """Compare actual demand with predicted demand."""

    plt.figure(figsize=(8, 6))

    plt.scatter(
        y_test,
        predictions,
        alpha=0.4,
        color="saddlebrown"
    )

    minimum = min(y_test.min(), predictions.min())
    maximum = max(y_test.max(), predictions.max())

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        color="red",
        linestyle="--",
        label="Perfect Prediction"
    )

    plt.title(f"Actual vs. Predicted Demand: {model_name}")
    plt.xlabel("Actual Transactions")
    plt.ylabel("Predicted Transactions")
    plt.legend()
    plt.tight_layout()
    plt.show()
