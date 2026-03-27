"""
Min/Max Inventory Simulation App
Run with: streamlit run inventory_sim_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import io
import warnings

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Min/Max Inventory Simulator", layout="wide", page_icon="📦")

REQUIRED_SHEETS = {
    "Consumed": ["ConDate", "StoreNum", "PartNum", "Consumption"],
    "Min_Max_Store_SKU": ["StoreNum", "PartNum", "Min", "Max"],
    "Part_List": ["PartNum", "PartDesc"],
    "Store_List": ["StoreNum", "StoreDesc"],
    "Store_Order_Schedule": ["StoreNum", "DayOfWeek", "OrderYes"],
}

Z_SCORES = {90: 1.28, 95: 1.65, 97.5: 1.96, 99: 2.33}

INFO_DEFAULTS = {
    "Data Window (Days)": 30,
    "Protection Days - Regular SKU": 4,
    "Protection Days - Battery SKU": 6,
    "Safety Buffer (Days of Demand)": 1,
    "Cycle Days (Order Frequency Target)": 4,
    "Min DOH (Days on Hand)": 14,
    "Max DOH (Days on Hand)": 28,
    "Service Level Target (%)": 95,
    "Demand Variability Window (Days)": 30,
    "Lead Time (Days)": 4,
    "Order Multiple": None,
}


def load_excel(file):
    xl = pd.ExcelFile(file)
    return {s: pd.read_excel(xl, sheet_name=s) for s in xl.sheet_names}


def validate_sheets(sheets):
    errors = []
    for sheet, cols in REQUIRED_SHEETS.items():
        if sheet not in sheets:
            errors.append(f"Missing sheet: {sheet}")
            continue
        missing = [c for c in cols if c not in sheets[sheet].columns]
        if missing:
            errors.append(f"Sheet '{sheet}' missing columns: {missing}")
    return errors


def parse_info_input(df):
    params = INFO_DEFAULTS.copy()
    for _, row in df.iterrows():
        for col_idx, val in enumerate(row):
            if isinstance(val, str) and val.strip() in params:
                if col_idx + 1 < len(row):
                    raw = row.iloc[col_idx + 1]
                    if pd.notna(raw):
                        try:
                            params[val.strip()] = float(raw)
                        except (ValueError, TypeError):
                            pass
    return params


def calc_demand_stats(consumed, params):
    consumed = consumed.copy()
    consumed["ConDate"] = pd.to_datetime(consumed["ConDate"])
    data_window = int(params["Data Window (Days)"])
    var_window = int(params.get("Demand Variability Window (Days)", data_window))
    max_date = consumed["ConDate"].max()
    cutoff_add = max_date - pd.Timedelta(days=data_window - 1)
    cutoff_var = max_date - pd.Timedelta(days=var_window - 1)

    results = []
    for (store, part), grp in consumed.groupby(["StoreNum", "PartNum"]):
        w = grp[grp["ConDate"] >= cutoff_add]
        total = w["Consumption"].sum()
        add = total / data_window

        v = grp[grp["ConDate"] >= cutoff_var].set_index("ConDate")["Consumption"]
        all_dates = pd.date_range(cutoff_var, max_date, freq="D")
        v = v.reindex(all_dates, fill_value=0)
        std_dev = float(v.std()) if len(v) > 1 else 0.0

        results.append({"StoreNum": store, "PartNum": part,
                        "ADD": add, "DemandStdDev": std_dev,
                        "TotalDemand_Window": total})
    return pd.DataFrame(results)


def get_z(sl):
    for k in sorted(Z_SCORES):
        if sl <= k:
            return Z_SCORES[k]
    return Z_SCORES[99]


def calc_min_max(demand_stats, min_max_table, params, mode):
    df = demand_stats.copy()
    lead = float(params.get("Lead Time (Days)", 4))
    cycle = float(params.get("Cycle Days (Order Frequency Target)", 4))
    sl = float(params.get("Service Level Target (%)", 95))
    min_doh = float(params.get("Min DOH (Days on Hand)", 14))
    max_doh = float(params.get("Max DOH (Days on Hand)", 28))
    prot = float(params.get("Protection Days - Regular SKU", 4))
    buf = float(params.get("Safety Buffer (Days of Demand)", 1))
    om = params.get("Order Multiple")
    z = get_z(sl)

    df["SafetyStock"] = 0.0
    df["CalculationMode"] = mode
    df["LeadTimeDays"] = lead
    df["ServiceLevelTarget"] = sl

    if mode == "Static":
        mm = min_max_table.set_index(["StoreNum", "PartNum"])
        rec_mins, rec_maxs = [], []
        for _, row in df.iterrows():
            key = (row["StoreNum"], row["PartNum"])
            if key in mm.index:
                rec_mins.append(mm.loc[key, "Min"])
                rec_maxs.append(mm.loc[key, "Max"])
            else:
                rmin = max(1, round(row["ADD"] * (prot + buf)))
                rec_mins.append(rmin)
                rec_maxs.append(max(rmin, round(row["ADD"] * (prot + buf + cycle))))
        df["RecommendedMin"] = rec_mins
        df["RecommendedMax"] = rec_maxs

    elif mode == "DOH":
        df["RecommendedMin"] = (df["ADD"] * min_doh).round().clip(lower=1)
        df["RecommendedMax"] = (df["ADD"] * max_doh).round().clip(lower=1)

    elif mode == "Service Level":
        df["SafetyStock"] = (z * df["DemandStdDev"] * np.sqrt(lead)).round()
        df["RecommendedMin"] = ((df["ADD"] * lead) + df["SafetyStock"]).round().clip(lower=1)
        df["RecommendedMax"] = (df["RecommendedMin"] + df["ADD"] * cycle).round()

    if om and float(om) > 0:
        om = float(om)
        df["RecommendedMax"] = np.ceil(df["RecommendedMax"] / om) * om

    df["RecommendedMax"] = df[["RecommendedMin", "RecommendedMax"]].max(axis=1)
    df["RecommendedMin"] = df["RecommendedMin"].astype(int)
    df["RecommendedMax"] = df["RecommendedMax"].astype(int)
    return df


def run_simulation(consumed, min_max_calc, order_schedule, params):
    consumed = consumed.copy()
    consumed["ConDate"] = pd.to_datetime(consumed["ConDate"])
    lead = int(params.get("Lead Time (Days)", 4))
    om = params.get("Order Multiple")
    if om:
        om = float(om)

    can_order = {}
    for _, row in order_schedule.iterrows():
        if row["OrderYes"] == 1:
            can_order.setdefault(int(row["StoreNum"]), set()).add(int(row["DayOfWeek"]))

    mm_lookup = min_max_calc.set_index(["StoreNum", "PartNum"])[
        ["RecommendedMin", "RecommendedMax"]]

    all_dates = pd.date_range(consumed["ConDate"].min(), consumed["ConDate"].max(), freq="D")

    cons_pivot = consumed.pivot_table(
        index="ConDate", columns=["StoreNum", "PartNum"],
        values="Consumption", aggfunc="sum", fill_value=0)

    combos = min_max_calc[["StoreNum", "PartNum"]].drop_duplicates().values.tolist()
    records = []

    for store, part in combos:
        key = (store, part)
        if key not in mm_lookup.index:
            continue
        rec_min = int(mm_lookup.loc[key, "RecommendedMin"])
        rec_max = int(mm_lookup.loc[key, "RecommendedMax"])
        inv = 0
        pending = {}
        order_days = can_order.get(int(store), set())

        for date in all_dates:
            received = pending.pop(date, 0)
            inv += received

            try:
                c = int(cons_pivot.loc[date, key]) if (
                    date in cons_pivot.index and key in cons_pivot.columns) else 0
            except KeyError:
                c = 0

            if inv >= c:
                missed, inv = 0, inv - c
            else:
                missed, inv = c - inv, 0

            ordered = 0
            outstanding = sum(pending.values())
            if inv + outstanding <= rec_min and date.isoweekday() in order_days:
                qty = rec_max - inv - outstanding
                if om and om > 0:
                    qty = int(np.ceil(qty / om) * om)
                if qty > 0:
                    ordered = qty
                    receipt = date + pd.Timedelta(days=lead)
                    pending[receipt] = pending.get(receipt, 0) + qty

            records.append({
                "ConDate": date, "StoreNum": store, "PartNum": part,
                "Consumption": c, "InventoryOH": inv,
                "Ordered": ordered, "Received": received, "MissedRepairs": missed,
            })

    return pd.DataFrame(records)


def generate_recommendations(min_max_calc, sim_data, min_max_table,
                             part_list, store_list, params):
    sl_target = float(params.get("Service Level Target (%)", 95)) / 100

    agg = sim_data.groupby(["StoreNum", "PartNum"]).agg(
        TotalDemand=("Consumption", "sum"),
        TotalMissedRepairs=("MissedRepairs", "sum"),
        AvgInventory=("InventoryOH", "mean"),
        TotalOrders=("Ordered", lambda x: (x > 0).sum()),
    ).reset_index()
    agg["FillRate"] = np.where(
        agg["TotalDemand"] > 0,
        (agg["TotalDemand"] - agg["TotalMissedRepairs"]) / agg["TotalDemand"], 1.0)

    result = min_max_calc.merge(agg, on=["StoreNum", "PartNum"], how="left")
    result = result.merge(
        min_max_table.rename(columns={"Min": "CurrentMin", "Max": "CurrentMax"}),
        on=["StoreNum", "PartNum"], how="left")
    result = result.merge(part_list.drop_duplicates("PartNum"), on="PartNum", how="left")
    result = result.merge(store_list.drop_duplicates("StoreNum"), on="StoreNum", how="left")

    def reason(row):
        demand = row.get("TotalDemand", 0) or 0
        if demand == 0:
            return "No demand in period; review before applying recommendation"
        if demand < 3:
            return "Low demand item; review before applying recommendation"
        if not pd.notna(row.get("CurrentMin")):
            return "No current Min/Max found; recommendation based on demand history"
        fill = row.get("FillRate", 1.0) or 1.0
        avg_inv = row.get("AvgInventory", 0) or 0
        total_orders = row.get("TotalOrders", 0) or 0
        if fill < sl_target - 0.05:
            return "Increase Min to reduce missed repairs"
        if avg_inv > demand * 0.5 and total_orders < 3:
            return "Lower Max to reduce excess inventory"
        if total_orders > 20:
            return "Increase Max to reduce order frequency"
        return "Current settings appear sufficient"

    result["RecommendationReason"] = result.apply(reason, axis=1)

    cols = ["StoreNum", "PartNum", "StoreDesc",
            "CurrentMin", "CurrentMax", "RecommendedMin", "RecommendedMax",
            "CalculationMode", "ADD", "DemandStdDev", "SafetyStock",
            "LeadTimeDays", "ServiceLevelTarget",
            "TotalDemand", "TotalMissedRepairs", "FillRate",
            "AvgInventory", "TotalOrders", "RecommendationReason"]
    for c in cols:
        if c not in result.columns:
            result[c] = None
    return result[cols].copy()


def compute_summary(sim_data, rec_table):
    total_demand = sim_data["Consumption"].sum()
    total_missed = sim_data["MissedRepairs"].sum()
    return {
        "Total Demand": int(total_demand),
        "Total Missed Repairs": int(total_missed),
        "Fill Rate": (total_demand - total_missed) / total_demand if total_demand > 0 else 1.0,
        "Total Order Events": int((sim_data["Ordered"] > 0).sum()),
        "Avg Inventory OH": round(float(sim_data["InventoryOH"].mean()), 1),
        "SKUs with Recommended Changes": int(
            rec_table["RecommendationReason"].str.contains("Increase|Lower", na=False).sum()),
        "Low-Velocity Items Flagged": int(
            rec_table["RecommendationReason"].str.contains("Low demand|No demand", na=False).sum()),
    }


def csv_dl(df, label, fname):
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    st.download_button(label, buf.getvalue(), fname, "text/csv")


def main():
    st.title("📦 Min/Max Inventory Simulation")
    st.markdown("Upload your Excel file, pick a simulation mode, and run the sim.")

    uploaded = st.file_uploader("Upload Excel file (.xlsx)", type=["xlsx"])
    if not uploaded:
        st.info("Upload your Min_Max_SIM.xlsx to get started.")
        return

    sheets = load_excel(uploaded)
    errors = validate_sheets(sheets)
    if errors:
        for e in errors:
            st.error(e)
        return
    st.success(f"✅ File loaded — {len(sheets)} sheets detected.")

    params = parse_info_input(sheets.get("Info_Input", pd.DataFrame()))

    with st.sidebar:
        st.header("⚙️ Settings")
        mode = st.selectbox("Simulation Mode", ["Static", "DOH", "Service Level"])
        st.markdown("---")
        st.subheader("Parameter Overrides")
        params["Data Window (Days)"] = st.number_input(
            "Data Window (Days)", value=int(params["Data Window (Days)"]), min_value=1)
        params["Lead Time (Days)"] = st.number_input(
            "Lead Time (Days)", value=int(params.get("Lead Time (Days)", 4)), min_value=1)
        params["Safety Buffer (Days of Demand)"] = st.number_input(
            "Safety Buffer (Days)", value=int(params["Safety Buffer (Days of Demand)"]), min_value=0)
        params["Min DOH (Days on Hand)"] = st.number_input(
            "Min DOH", value=int(params["Min DOH (Days on Hand)"]), min_value=1)
        params["Max DOH (Days on Hand)"] = st.number_input(
            "Max DOH", value=int(params["Max DOH (Days on Hand)"]), min_value=1)
        params["Service Level Target (%)"] = st.selectbox(
            "Service Level %", [90, 95, 97.5, 99], index=1)
        om = st.number_input("Order Multiple (0=none)", value=0, min_value=0)
        params["Order Multiple"] = om if om > 0 else None

    consumed = sheets["Consumed"].copy()
    consumed["ConDate"] = pd.to_datetime(consumed["ConDate"])
    min_max_table = sheets["Min_Max_Store_SKU"].copy()
    part_list = sheets["Part_List"].drop_duplicates("PartNum")
    store_list = sheets["Store_List"].drop_duplicates("StoreNum")
    order_schedule = sheets["Store_Order_Schedule"].copy()

    tab1, tab2, tab3, tab4 = st.tabs(
        ["📊 Demand Analysis", "🔁 Simulation", "🗂 Recommendations", "📈 Charts"])

    # TAB 1 ────────────────────────────────
    with tab1:
        st.subheader("Demand Statistics per Store / SKU")
        with st.spinner("Calculating..."):
            demand_stats = calc_demand_stats(consumed, params)
            mm_calc = calc_min_max(demand_stats, min_max_table, params, mode)

        st.session_state["mm_calc"] = mm_calc

        disp = (mm_calc
                .merge(part_list, on="PartNum", how="left")
                .merge(store_list, on="StoreNum", how="left"))

        all_stores = sorted(disp["StoreNum"].unique())
        all_parts = sorted(disp["PartNum"].unique())
        c1, c2 = st.columns(2)
        sf = c1.multiselect("Store", all_stores,
                             default=st.session_state.get("filter_stores", all_stores), key="d_s")
        pf = c2.multiselect("Part", all_parts,
                             default=st.session_state.get("filter_parts", all_parts[:20]), key="d_p")
        st.session_state["filter_stores"] = sf
        st.session_state["filter_parts"] = pf

        filt = disp[disp["StoreNum"].isin(sf) & disp["PartNum"].isin(pf)]
        cols_show = ["StoreDesc", "StoreNum", "PartNum", "ADD", "DemandStdDev",
                     "SafetyStock", "RecommendedMin", "RecommendedMax", "CalculationMode"]
        st.dataframe(filt[[c for c in cols_show if c in filt.columns]].round(2),
                     use_container_width=True, height=420)
        csv_dl(filt, "⬇ Download Demand Stats CSV", "demand_stats.csv")

    # TAB 2 ────────────────────────────────
    with tab2:
        st.subheader("Run Inventory Simulation")
        mm_calc = st.session_state.get("mm_calc")
        if mm_calc is None:
            st.warning("Open the Demand Analysis tab first.")
        else:
            st.info(f"Mode: **{mode}** | Lead: {int(params['Lead Time (Days)'])}d | "
                    f"Window: {int(params['Data Window (Days)'])}d | "
                    f"SL: {params['Service Level Target (%)']}%")

            if st.button("▶ Run Simulation", type="primary"):
                with st.spinner("Simulating inventory across all stores and SKUs..."):
                    sim_data = run_simulation(consumed, mm_calc, order_schedule, params)
                    rec = generate_recommendations(mm_calc, sim_data, min_max_table,
                                                   part_list, store_list, params)
                    summary = compute_summary(sim_data, rec)
                st.session_state.update(
                    {"sim_data": sim_data, "rec_table": rec, "summary": summary})
                st.success("✅ Simulation complete!")

            if "summary" in st.session_state:
                s = st.session_state["summary"]
                a, b, c, d = st.columns(4)
                a.metric("Total Demand", f"{s['Total Demand']:,}")
                b.metric("Missed Repairs", f"{s['Total Missed Repairs']:,}")
                c.metric("Fill Rate", f"{s['Fill Rate']:.1%}")
                d.metric("Avg Inventory OH", f"{s['Avg Inventory OH']:,.1f}")
                e, f_, g = st.columns(3)
                e.metric("Total Order Events", f"{s['Total Order Events']:,}")
                f_.metric("SKUs with Changes", s["SKUs with Recommended Changes"])
                g.metric("Low-Velocity Flagged", s["Low-Velocity Items Flagged"])

                st.markdown("---")
                sim = st.session_state["sim_data"]
                synced_stores = st.session_state.get("filter_stores", sorted(sim["StoreNum"].unique()))
                synced_parts = st.session_state.get("filter_parts", sorted(sim["PartNum"].unique())[:10])
                c1, c2 = st.columns(2)
                s2 = c1.multiselect("Store", sorted(sim["StoreNum"].unique()),
                                    default=[s for s in synced_stores if s in sim["StoreNum"].unique()], key="s2")
                p2 = c2.multiselect("Part", sorted(sim["PartNum"].unique()),
                                    default=[p for p in synced_parts if p in sim["PartNum"].unique()], key="p2")
                st.session_state["filter_stores"] = s2
                st.session_state["filter_parts"] = p2
                filt = sim[sim["StoreNum"].isin(s2) & sim["PartNum"].isin(p2)]

                # Filtered metrics
                f_demand = int(filt["Consumption"].sum())
                f_missed = int(filt["MissedRepairs"].sum())
                f_fill = (f_demand - f_missed) / f_demand if f_demand > 0 else 1.0
                f_avg_inv = filt["InventoryOH"].mean()
                f_orders = int((filt["Ordered"] > 0).sum())
                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Total Demand", f"{f_demand:,}")
                m2.metric("Missed Repairs", f"{f_missed:,}")
                m3.metric("Fill Rate", f"{f_fill:.1%}")
                m4.metric("Avg Inventory OH", f"{f_avg_inv:,.1f}")
                m5.metric("Order Events", f"{f_orders:,}")

                st.dataframe(filt.round(2), use_container_width=True, height=420)
                csv_dl(filt, "⬇ Download Sim Data CSV", "sim_data.csv")

    # TAB 3 ────────────────────────────────
    with tab3:
        st.subheader("Recommended Min/Max")
        if "rec_table" not in st.session_state:
            st.warning("Run the simulation first.")
        else:
            rec = st.session_state["rec_table"]
            synced_stores = st.session_state.get("filter_stores", sorted(rec["StoreNum"].unique()))
            synced_parts = st.session_state.get("filter_parts", sorted(rec["PartNum"].unique())[:20])
            c1, c2, c3, c4 = st.columns(4)
            rs = c1.multiselect("Store", sorted(rec["StoreNum"].unique()),
                                default=[s for s in synced_stores if s in rec["StoreNum"].unique()], key="r_s")
            rp = c2.multiselect("Part", sorted(rec["PartNum"].unique()),
                                default=[p for p in synced_parts if p in rec["PartNum"].unique()], key="r_p")
            st.session_state["filter_stores"] = rs
            st.session_state["filter_parts"] = rp
            chg = c3.checkbox("Changes Only")
            lv = c4.checkbox("Low-Velocity Only")

            filt = rec[rec["StoreNum"].isin(rs) & rec["PartNum"].isin(rp)]
            if chg:
                filt = filt[filt["RecommendationReason"].str.contains("Increase|Lower", na=False)]
            if lv:
                filt = filt[filt["RecommendationReason"].str.contains("Low demand|No demand", na=False)]

            # Filtered metrics
            r_demand = int(filt["TotalDemand"].sum()) if "TotalDemand" in filt.columns else 0
            r_missed = int(filt["TotalMissedRepairs"].sum()) if "TotalMissedRepairs" in filt.columns else 0
            r_fill = (r_demand - r_missed) / r_demand if r_demand > 0 else 1.0
            r_avg_inv = filt["AvgInventory"].mean() if "AvgInventory" in filt.columns else 0
            r_orders = int(filt["TotalOrders"].sum()) if "TotalOrders" in filt.columns else 0
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Total Demand", f"{r_demand:,}")
            m2.metric("Missed Repairs", f"{r_missed:,}")
            m3.metric("Fill Rate", f"{r_fill:.1%}")
            m4.metric("Avg Inventory OH", f"{r_avg_inv:,.1f}")
            m5.metric("Total Orders", f"{r_orders:,}")

            st.dataframe(filt.round(3), use_container_width=True, height=500)
            csv_dl(filt, "⬇ Download Recommendations CSV", "recommended_min_max.csv")

    # TAB 4 ────────────────────────────────
    with tab4:
        st.subheader("Charts")
        if "sim_data" not in st.session_state:
            st.warning("Run the simulation first.")
        else:
            sim = st.session_state["sim_data"]
            rec = st.session_state["rec_table"]

            st.markdown("#### 📉 Inventory on Hand Over Time")
            cs = st.selectbox("Store", sorted(sim["StoreNum"].unique()), key="cs")
            sp = sorted(sim[sim["StoreNum"] == cs]["PartNum"].unique())
            cp = st.multiselect("Parts", sp, default=sp[:3], key="cp")
            if cp:
                inv_df = sim[
                    (sim["StoreNum"] == cs) & (sim["PartNum"].isin(cp))
                ].pivot_table(index="ConDate", columns="PartNum",
                              values="InventoryOH", aggfunc="sum")
                st.line_chart(inv_df)

            st.markdown("#### 🔴 Total Missed Repairs Per Day")
            st.area_chart(sim.groupby("ConDate")["MissedRepairs"].sum())

            st.markdown("#### ✅ Fill Rate by Store")
            fr = (rec.groupby("StoreDesc")
                    .apply(lambda x: (x["TotalDemand"].sum() - x["TotalMissedRepairs"].sum()) /
                           x["TotalDemand"].sum() if x["TotalDemand"].sum() > 0 else 1.0)
                    .rename("FillRate").reset_index().sort_values("FillRate"))
            st.bar_chart(fr.set_index("StoreDesc"))

            st.markdown("#### 🔥 Top 15 Items by Missed Repairs")
            top = (rec[["PartNum", "TotalMissedRepairs"]]
                   .sort_values("TotalMissedRepairs", ascending=False).head(15).copy())
            top["Label"] = top["PartNum"].astype(str)
            st.bar_chart(top.set_index("Label")["TotalMissedRepairs"])

            st.markdown("#### 📦 Total Orders Placed Per Day")
            st.bar_chart(sim.groupby("ConDate")["Ordered"].sum())


if __name__ == "__main__":
    main()
