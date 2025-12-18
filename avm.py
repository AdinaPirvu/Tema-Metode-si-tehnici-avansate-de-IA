import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import streamlit.components.v1 as components  

st.set_page_config(page_title="EDA cu Streamlit", layout="wide")


def _is_numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s)

def _is_categorical(s: pd.Series) -> bool:

    return (
        pd.api.types.is_object_dtype(s)
        or pd.api.types.is_string_dtype(s)
        or pd.api.types.is_categorical_dtype(s)
        or pd.api.types.is_bool_dtype(s)
    )

def _to_numeric_series(s: pd.Series) -> pd.Series:
    """
    Încearcă să transforme o serie în numeric, robust la:
    - virgule ca separatori de mii (ex: "1,234")
    - spații
    - valori tip "NA"
    """
    if pd.api.types.is_numeric_dtype(s):
        return s

    s2 = s.astype(str).str.strip()


    s2 = s2.replace(
        {
            "": np.nan,
            "NA": np.nan,
            "N/A": np.nan,
            "nan": np.nan,
            "NaN": np.nan,
            "None": np.nan,
        }
    )

    s2 = s2.str.replace(",", "", regex=False)

    return pd.to_numeric(s2, errors="coerce")

def _is_numeric_like(s: pd.Series, threshold: float = 0.8) -> bool:
    """
    Pentru coloane object: dacă o mare parte din valori pot fi convertite la numeric,
    o considerăm numerică (de ex. Age citită ca text).
    threshold = proporția minimă (din non-null) care trebuie să fie numerică.
    """
    if pd.api.types.is_numeric_dtype(s):
        return True

    if not _is_categorical(s):
        return False

    num = _to_numeric_series(s)
    non_null = s.notna().sum()
    if non_null == 0:
        return False

    ok = num.notna().sum()
    return (ok / non_null) >= threshold

@st.cache_data(show_spinner=False)
def load_file(uploaded_file):
    name = uploaded_file.name.lower()

    if name.endswith(".csv"):
       
        encodings_to_try = ["utf-8", "utf-8-sig", "cp1252", "latin1"]
        seps_to_try = [",", ";", "\t", "|"]

        last_err = None

        for enc in encodings_to_try:
            for sep in seps_to_try:
                try:
                    uploaded_file.seek(0)
                    df = pd.read_csv(uploaded_file, encoding=enc, sep=sep, engine="python")

                   
                    if df.shape[1] == 1 and sep != ",":
                        continue

                    return df
                except Exception as e:
                    last_err = e

        raise ValueError(
            "Nu am putut citi CSV-ul. Probabil are encoding/separator neobișnuit.\n"
            f"Ultima eroare: {last_err}"
        )

    elif name.endswith(".xlsx") or name.endswith(".xls"):
        uploaded_file.seek(0)
        return pd.read_excel(uploaded_file)

    else:
        raise ValueError("Format neacceptat. Încarcă CSV sau Excel.")


def iqr_outliers(series: pd.Series) -> pd.Series:
    """Returnează mască booleană pentru outlieri IQR (True = outlier)."""
    s = series.dropna()
    if s.empty:
        return pd.Series(False, index=series.index)

    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0 or pd.isna(iqr):
        return pd.Series(False, index=series.index)

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return (series < lower) | (series > upper)


st.sidebar.title("EDA cu Streamlit")
page = st.sidebar.radio(
    "Selectează secțiunea:",
    [
        "1) Încărcare & Filtrare",
        "2) Overview & Missing",
        "3) Numeric: Histogramă + Box",
        "4) Categoric: Frecvențe",
        "5) Corelații & Outlieri (IQR)",
    ],
)

if "prev_page" not in st.session_state:
    st.session_state.prev_page = page

if page != st.session_state.prev_page:

    components.html(
        """
        <script>
        const main = window.parent.document.querySelector('section.main');
        if (main) { main.scrollTo(0, 0); }
        window.parent.scrollTo(0, 0);
        </script>
        """,
        height=0,
    )
    st.session_state.prev_page = page

# ----------------------------
# CERINȚA 1: upload + filtrare
# ----------------------------
st.sidebar.markdown("---")
uploaded = st.sidebar.file_uploader(
    "Încarcă fișier CSV/Excel",
    type=["csv", "xlsx", "xls"],
    help="CERINȚA 1: încărcare CSV sau Excel",
)

if uploaded is None:
    st.info("Încarcă un fișier CSV/Excel din sidebar ca să începi.")
    st.stop()

try:
    df = load_file(uploaded)
    st.success(f"Fișierul a fost citit corect: **{uploaded.name}**")
except Exception as e:
    st.error(f"Eroare la citirea fișierului: {e}")
    st.stop()

# Afișare primele 10 rânduri
st.subheader("Primele 10 rânduri")
st.dataframe(df.head(10), use_container_width=True)

# ----------------------------
# Identificare coloane numerice / categorice
# - numeric_cols include și coloane "numeric-like" (object convertibil)
# - cat_cols exclude numeric-like
# ----------------------------
numeric_cols = []
cat_cols = []

for c in df.columns:
    if _is_numeric(df[c]) or _is_numeric_like(df[c], threshold=0.8):
        numeric_cols.append(c)
    elif _is_categorical(df[c]):
        cat_cols.append(c)


st.subheader("Filtrare date (slidere numerice + multiselect categorice)")

df_filtered = df.copy()
rows_before = len(df_filtered)

# ----------------------------
# Slidere pentru numerice
# - min/max din datele convertite numeric
# ----------------------------
if numeric_cols:
    st.markdown("### Filtrare coloane numerice")
    with st.expander("Deschide pentru slidere numerice", expanded=True):
        for col in numeric_cols:
            col_series = _to_numeric_series(df_filtered[col])

            valid = col_series.dropna()
            if valid.empty:
                st.caption(f"{col}: nu are valori numerice valide, slider omis.")
                continue

            col_min = float(valid.min())
            col_max = float(valid.max())

            if col_min == col_max:
                st.caption(f"{col}: valoare constantă ({col_min}), slider omis.")
                continue

            rng = col_max - col_min
            step = rng / 200 if rng > 0 else 1.0
            if pd.api.types.is_integer_dtype(col_series.dropna()):
                step = max(1.0, np.floor(step))

            lo, hi = st.slider(
                f"{col} (min-max)",
                min_value=col_min,
                max_value=col_max,
                value=(col_min, col_max),
                step=float(step),
            )

            mask = col_series.isna() | col_series.between(lo, hi, inclusive="both")
            df_filtered = df_filtered[mask]


if cat_cols:
    st.markdown("### Filtrare coloane categorice")
    with st.expander("Deschide pentru filtre categorice", expanded=True):
        cat_col = st.selectbox("Alege coloana categorică:", cat_cols)
        values = sorted(df[cat_col].dropna().astype(str).unique().tolist())

        selected_values = st.multiselect(
            f"Alege valori pentru {cat_col}:",
            options=values,
            default=[],
        )

        if selected_values:
            df_filtered = df_filtered[df_filtered[cat_col].astype(str).isin(selected_values)]

rows_after = len(df_filtered)

c1, c2 = st.columns(2)
c1.metric("Rânduri înainte filtrare", rows_before)
c2.metric("Rânduri după filtrare", rows_after)

st.subheader("Dataframe filtrat")
st.dataframe(df_filtered, use_container_width=True)

work_df = df_filtered

# ----------------------------
# CERINȚA 2: overview + missing + stats
# ----------------------------
if page == "2) Overview & Missing":
    st.header("2) Overview & Missing")

    st.metric("Dimensiune (rânduri × coloane)", f"{work_df.shape[0]} × {work_df.shape[1]}")

    st.subheader("Tipuri de date pe coloane")
    dtypes_df = pd.DataFrame({"Coloană": work_df.columns, "Tip": work_df.dtypes.astype(str).values})
    st.dataframe(dtypes_df, use_container_width=True)

    st.subheader("Valori lipsă")
    missing_count = work_df.isna().sum()
    missing_pct = (missing_count / len(work_df) * 100) if len(work_df) > 0 else missing_count * 0

    miss_df = pd.DataFrame(
        {"Coloană": missing_count.index, "Lipsă": missing_count.values, "Procent (%)": missing_pct.values}
    ).sort_values("Lipsă", ascending=False)

    cols_with_missing = miss_df[miss_df["Lipsă"] > 0]
    if cols_with_missing.empty:
        st.success("Nu există valori lipsă în datele filtrate.")
    else:
        st.dataframe(cols_with_missing, use_container_width=True)

        fig = px.bar(
            cols_with_missing,
            x="Coloană",
            y="Procent (%)",
            title="Procent valori lipsă pe coloană",
            text="Lipsă",
        )
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Statistici descriptive (numerice)")
    num_df = pd.DataFrame({c: _to_numeric_series(work_df[c]) for c in numeric_cols if c in work_df.columns})

    if num_df.shape[1] == 0:
        st.warning("Nu există coloane numerice în datele filtrate.")
    else:
        desc = num_df.describe().T
        desc["median"] = num_df.median(numeric_only=True)
        cols_order = ["count", "mean", "median", "std", "min", "25%", "50%", "75%", "max"]
        desc = desc[[c for c in cols_order if c in desc.columns]]
        st.dataframe(desc, use_container_width=True)

# ----------------------------
# CERINȚA 3: numeric hist + bins + box + stats
# ----------------------------
if page == "3) Numeric: Histogramă + Box":
    st.header("3) Numeric: Histogramă + Box Plot")

    if not numeric_cols:
        st.warning("Nu există coloane numerice în datele filtrate.")
    else:
        col = st.selectbox("Selectează coloana numerică:", numeric_cols)
        bins = st.slider("Număr de bins", min_value=10, max_value=100, value=30)

        s = _to_numeric_series(work_df[col])
        tmp = work_df.copy()
        tmp[col] = s

        fig_h = px.histogram(tmp, x=col, nbins=bins, title=f"Histogramă: {col} (bins={bins})")
        st.plotly_chart(fig_h, use_container_width=True)

        fig_b = px.box(tmp, y=col, points="outliers", title=f"Box plot: {col}")
        st.plotly_chart(fig_b, use_container_width=True)

        s2 = s.dropna()
        c1, c2, c3 = st.columns(3)
        c1.metric("Medie", f"{s2.mean():.4f}" if len(s2) else "N/A")
        c2.metric("Mediană", f"{s2.median():.4f}" if len(s2) else "N/A")
        c3.metric("Deviație standard", f"{s2.std():.4f}" if len(s2) else "N/A")

# ----------------------------
# CERINȚA 4: categoric frecvențe + tabel
# ----------------------------
if page == "4) Categoric: Frecvențe":
    st.header("4) Categoric: Frecvențe")

    if not cat_cols:
        st.warning("Nu există coloane categorice în datele filtrate.")
    else:
        col = st.selectbox("Selectează coloana categorică:", cat_cols)
        s = work_df[col].astype(str).fillna("NaN")

        freq_abs = s.value_counts(dropna=False)
        freq_pct = (freq_abs / len(s) * 100).round(2) if len(s) else freq_abs * 0
        freq_df = pd.DataFrame(
            {"Categorie": freq_abs.index, "Frecvență": freq_abs.values, "Procent (%)": freq_pct.values}
        )

        fig = px.bar(freq_df, x="Categorie", y="Frecvență", title=f"Frecvențe: {col}", text="Frecvență")
        fig.update_traces(textposition="outside")
        fig.update_xaxes(tickangle=45)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Tabel frecvențe (absolute + procente)")
        st.dataframe(freq_df, use_container_width=True)

# ----------------------------
# CERINȚA 5: corelații + scatter + pearson + IQR outlieri + vizualizare
# ----------------------------
if page == "5) Corelații & Outlieri (IQR)":
    st.header("5) Corelații & Outlieri (IQR)")

    if len(numeric_cols) < 2:
        st.warning("Ai nevoie de cel puțin 2 coloane numerice pentru corelație/scatter.")
    else:
        num_df = pd.DataFrame({c: _to_numeric_series(work_df[c]) for c in numeric_cols if c in work_df.columns})

        if num_df.shape[1] < 2:
            st.warning("Nu sunt suficiente coloane numerice valide după conversie.")
        else:
            corr = num_df.corr(numeric_only=True)

            fig_hm = px.imshow(
                corr,
                text_auto=".2f",
                aspect="auto",
                title="Heatmap corelație (Pearson) - coloane numerice",
            )
            st.plotly_chart(fig_hm, use_container_width=True)

            c1, c2 = st.columns(2)
            x = c1.selectbox("Variabila X:", list(num_df.columns), index=0)
            y = c2.selectbox("Variabila Y:", list(num_df.columns), index=1)

            pearson = (
                num_df[[x, y]].dropna().corr(method="pearson").iloc[0, 1]
                if num_df[[x, y]].dropna().shape[0] > 1
                else np.nan
            )
            st.metric("Coeficient Pearson (X,Y)", f"{pearson:.4f}" if pd.notna(pearson) else "N/A")

            st.subheader("Detecție outlieri (IQR) pe coloane numerice")
            out_rows = []
            for col in num_df.columns:
                mask = iqr_outliers(num_df[col])
                n_out = int(mask.sum())
                pct_out = (n_out / len(num_df) * 100) if len(num_df) else 0.0
                out_rows.append({"Coloană": col, "Outlieri": n_out, "Procent (%)": round(pct_out, 2)})

            out_df = pd.DataFrame(out_rows).sort_values("Outlieri", ascending=False)
            st.dataframe(out_df, use_container_width=True)

            st.subheader("Vizualizare outlieri pe scatter")
            scatter_df = num_df[[x, y]].copy()
            scatter_df["Outlier_IQR"] = iqr_outliers(num_df[x]) | iqr_outliers(num_df[y])

            fig_sc = px.scatter(
                scatter_df,
                x=x,
                y=y,
                color="Outlier_IQR",
                title=f"Scatter: {x} vs {y} (Outlieri marcați prin IQR)",
                hover_data=[x, y],
            )
            st.plotly_chart(fig_sc, use_container_width=True)





