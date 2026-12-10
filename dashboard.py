
import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

st.set_page_config(page_title="Titanic EDA Dashboard", layout="wide")
st.title("Titanic Passenger Data – EDA Dashboard")
st.caption("Exploratory analysis for data preprocessing and visualization internship task.")

@st.cache_data
def load_data():
    url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
    return pd.read_csv(url)

df = load_data()
st.sidebar.header("Filters")
classes = st.sidebar.multiselect("Passenger class", sorted(df["pclass"].dropna().unique()), default=sorted(df["pclass"].dropna().unique()))
sexes = st.sidebar.multiselect("Sex", sorted(df["sex"].dropna().unique()), default=sorted(df["sex"].dropna().unique()))
view = df[df["pclass"].isin(classes) & df["sex"].isin(sexes)].copy()

c1,c2,c3 = st.columns(3)
c1.metric("Passengers in selection", f"{len(view):,}")
c2.metric("Survival rate", f"{view['survived'].mean()*100:.1f}%" if len(view) else "—")
c3.metric("Missing cells", f"{int(view.isna().sum().sum()):,}")

left,right = st.columns(2)
with left:
    st.subheader("Survival count")
    fig, ax = plt.subplots()
    sns.countplot(data=view, x="survived", ax=ax)
    ax.set_xticks([0,1], ["Did not survive","Survived"])
    st.pyplot(fig)
with right:
    st.subheader("Survival rate by passenger class")
    fig, ax = plt.subplots()
    sns.barplot(data=view, x="pclass", y="survived", errorbar=None, ax=ax)
    ax.set_ylabel("Survival rate")
    st.pyplot(fig)

st.subheader("Missing values by column")
missing = view.isna().sum().sort_values(ascending=False)
st.bar_chart(missing[missing > 0])
st.subheader("Age distribution")
fig, ax = plt.subplots()
sns.histplot(view["age"].dropna(), bins=25, kde=True, ax=ax)
st.pyplot(fig)
st.subheader("Filtered data preview")
st.dataframe(view, use_container_width=True)
