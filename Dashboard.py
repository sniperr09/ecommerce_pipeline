"""
Dashboard de monitoring - Projet Fil Rouge E-Commerce
Lit les tables 'gold' (Parquet) produites par le pipeline et affiche :
  - KPIs globaux (CA, commandes, clients)
  - Évolution des ventes journalières
  - Segmentation client (KMeans RFM)

Lancement :
    pip install streamlit pandas pyarrow plotly
    streamlit run dashboard.py

Les chemins pointent par défaut vers ./data/gold (adapter GOLD_DIR si besoin).
"""
import os
import glob
import pandas as pd
import streamlit as st
import plotly.express as px

# --- Configuration des chemins ---
# Adapte ce chemin selon l'emplacement de tes données gold sur ta machine.
GOLD_DIR = os.environ.get("GOLD_DIR", "./data/gold")
DAILY_SALES = os.path.join(GOLD_DIR, "daily_sales")
CUSTOMER_SEGMENTS = os.path.join(GOLD_DIR, "customer_segments")
RFM = os.path.join(GOLD_DIR, "rfm")

st.set_page_config(page_title="Monitoring E-Commerce", layout="wide")


def read_parquet_dir(path):
    """Lit un dossier Parquet (éventuellement partitionné) en un DataFrame pandas."""
    if not os.path.exists(path):
        return None
    # pyarrow lit nativement un dossier Parquet partitionné
    try:
        return pd.read_parquet(path)
    except Exception:
        # fallback : concat des fichiers .parquet
        files = glob.glob(os.path.join(path, "**", "*.parquet"), recursive=True)
        if not files:
            return None
        return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


# --- En-tête ---
st.title("📊 Monitoring - Pipeline E-Commerce")
st.caption("Données issues des tables gold du pipeline (medallion bronze → silver → gold)")

daily = read_parquet_dir(DAILY_SALES)
segments = read_parquet_dir(CUSTOMER_SEGMENTS)
rfm = read_parquet_dir(RFM)

if daily is None and segments is None:
    st.error(
        f"Aucune donnée trouvée dans `{GOLD_DIR}`.\n\n"
        "Vérifie que le pipeline a bien tourné et que GOLD_DIR pointe vers ton dossier data/gold."
    )
    st.stop()

# --- Section 1 : KPIs globaux ---
st.header("Indicateurs clés")
col1, col2, col3, col4 = st.columns(4)

if daily is not None:
    total_revenue = daily["revenue"].sum()
    total_invoices = daily["nb_invoices"].sum()
    col1.metric("Chiffre d'affaires total", f"£{total_revenue:,.0f}")
    col2.metric("Nombre de commandes", f"{int(total_invoices):,}")

if segments is not None:
    nb_clients = segments["CustomerID"].nunique()
    nb_segments = segments["segment"].nunique()
    col3.metric("Clients segmentés", f"{nb_clients:,}")
    col4.metric("Nombre de segments", f"{nb_segments}")

# --- Section 2 : Évolution des ventes ---
if daily is not None:
    st.header("Évolution des ventes journalières")
    daily_sorted = daily.sort_values("InvoiceDay")
    fig = px.line(daily_sorted, x="InvoiceDay", y="revenue",
                  labels={"InvoiceDay": "Date", "revenue": "Chiffre d'affaires (£)"})
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Voir le détail des ventes journalières"):
        st.dataframe(daily_sorted, use_container_width=True)

# --- Section 3 : Segmentation client ---
if segments is not None:
    st.header("Segmentation client (KMeans RFM)")

    cseg_col1, cseg_col2 = st.columns([1, 2])

    # Répartition par segment
    counts = (segments.groupby("segment")
              .size().reset_index(name="nb_clients")
              .sort_values("segment"))
    counts["segment"] = counts["segment"].astype(str)
    with cseg_col1:
        st.subheader("Taille des segments")
        fig_bar = px.bar(counts, x="segment", y="nb_clients",
                         labels={"segment": "Segment", "nb_clients": "Nb clients"},
                         color="segment")
        fig_bar.update_layout(height=350, showlegend=False)
        st.plotly_chart(fig_bar, use_container_width=True)

    # Profil moyen RFM par segment
    with cseg_col2:
        st.subheader("Profil moyen par segment")
        profile = (segments.groupby("segment")
                   .agg(Recency=("Recency", "mean"),
                        Frequency=("Frequency", "mean"),
                        Monetary=("Monetary", "mean"),
                        nb_clients=("CustomerID", "count"))
                   .reset_index().sort_values("segment"))
        profile = profile.round(1)
        st.dataframe(profile, use_container_width=True)

        st.caption(
            "R (Recency) = jours depuis le dernier achat (plus bas = plus récent). "
            "F (Frequency) = nombre de commandes. "
            "M (Monetary) = montant total dépensé."
        )

    # Nuage de points Frequency vs Monetary, coloré par segment
    st.subheader("Clients par fréquence et montant dépensé")
    seg_plot = segments.copy()
    seg_plot["segment"] = seg_plot["segment"].astype(str)
    fig_scatter = px.scatter(
        seg_plot, x="Frequency", y="Monetary", color="segment",
        hover_data=["CustomerID", "Recency"],
        labels={"Frequency": "Fréquence (nb commandes)",
                "Monetary": "Montant total (£)", "segment": "Segment"},
        opacity=0.6)
    fig_scatter.update_layout(height=450)
    st.plotly_chart(fig_scatter, use_container_width=True)

st.divider()
st.caption("Dashboard de monitoring — Projet Fil Rouge Data Engineering")