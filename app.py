
import streamlit as st
import pandas as pd
import plotly.express as px
from io import BytesIO
import optimizer as opt

st.set_page_config(page_title="Sinter Burden Control", page_icon="⚙", layout="wide")

# ------------------------- STYLE -------------------------
st.markdown("""
<style>
.stApp { background:#0a1015; color:#e8eef1; }
.block-container { max-width:1800px; padding:1rem 1.25rem 2rem; }
section[data-testid="stSidebar"] { width:205px !important; min-width:205px !important; background:#0d151b; }
section[data-testid="stSidebar"] > div { width:205px !important; }
section[data-testid="stSidebar"] .block-container { padding:.8rem .65rem; }
h1,h2,h3 { letter-spacing:.02em; }
.hero { background:linear-gradient(120deg,#111d25,#0c151b); border:1px solid #263740; border-radius:12px; padding:1rem 1.1rem; }
.hero-title { font-size:1.35rem; font-weight:900; letter-spacing:.08em; }
.hero-sub { color:#91a3ac; font-size:.74rem; margin-top:.25rem; }
.section { margin:.9rem 0 .45rem; font-size:.78rem; font-weight:900; letter-spacing:.09em; color:#cbd8dd; }
.panel { background:#111a21; border:1px solid #263740; border-radius:10px; padding:.7rem; }
.panel-title { font-size:.72rem; font-weight:900; letter-spacing:.07em; color:#dce7eb; margin-bottom:.5rem; }
.notice { background:#101c23; border:1px solid #2b414c; border-radius:8px; padding:.55rem .7rem; font-size:.72rem; color:#c9d6db; }
.good { border-color:#2b6750; background:#0f2019; }
.warn { border-color:#725b32; background:#211c11; }
.bad { border-color:#703838; background:#211313; }
.kpi { background:#111a21; border:1px solid #263740; border-radius:9px; padding:.65rem .7rem; min-height:92px; }
.kpi-label { color:#8fa1aa; font-size:.62rem; font-weight:900; letter-spacing:.07em; }
.kpi-value { font-size:1.3rem; font-weight:900; margin-top:.22rem; }
.kpi-sub { color:#71848d; font-size:.62rem; margin-top:.15rem; }
.alt { border-left:3px solid #d59d43; }
.small { color:#80939c; font-size:.66rem; }
</style>
""", unsafe_allow_html=True)

GROUP_LABEL = {"Iron_ore":"Iron Ore","Flux":"Flux","Recycle":"Recycle","Fuel":"Fuel"}

if "df" not in st.session_state:
    st.session_state.df = opt.get_default_chemistry().copy()
    st.session_state.primary = list(st.session_state.df.index)
    st.session_state.alts = []
    st.session_state.alt_on = {}
    st.session_state.source = "Built-in v24.0 master"
    st.session_state.result = None
    st.session_state.changed = False
    st.session_state.production = 1000.0
    st.session_state.page = "Dashboard"
    st.session_state.run_no = 0

def targets():
    return {
        "Fe_min":54.0, "SiO2_max":5.8, "Al2O3_max":4.5,
        "Al2O3_SiO2_max":0.98, "Basicity_min":1.9, "Basicity_max":2.0,
        "MgO_min":2.2, "MgO_max":2.4, "CaO_min":10.5, "CaO_max":11.5
    }

def load_master(file):
    df = pd.read_excel(file)
    required = ["Material","Group","Fe","SiO2","Al2O3","CaO","MgO","LOI",
                "Tech_Min","Tech_Max","Available_Tonnes","Price_Rs_t"]
    missing = [c for c in required if c not in df.columns]
    if missing: raise ValueError("Missing columns: " + ", ".join(missing))
    df["Material"] = df["Material"].astype(str).str.strip()
    df = df.set_index("Material")
    for c in required[2:]:
        df[c] = pd.to_numeric(df[c], errors="raise")
    for m in df[df.Group=="Recycle"].index:
        df.loc[m,"Tech_Max"] = df.loc[m,"Tech_Min"]
    if "LIME_POWDER" in df.index:
        df = df.drop("LIME_POWDER")
    return df

def add_alt_from_excel(file):
    df = load_master(file)
    df["Group"] = "Iron_ore"
    return df

def active_df():
    df = st.session_state.df.copy()
    # Alternative ores are excluded unless explicitly enabled.
    for m in st.session_state.alts:
        if not st.session_state.alt_on.get(m, False):
            df = df.drop(index=m, errors="ignore")
    return df

def run():
    df = active_df()
    res = opt.solve_blend_with_compensation(
        df, float(st.session_state.production), targets(),
        baseline_blend=None
    )
    st.session_state.result = {
        "status":res[0], "blend":res[1], "cost":res[2],
        "achieved":res[3], "df":df, "diagnostics":res[4],
        "fallback":res[5]
    }
    st.session_state.changed = False
    st.session_state.run_no += 1

def breakdown():
    r=st.session_state.result
    if not r or not r["blend"]: return pd.DataFrame()
    rows=[]
    total=sum(r["blend"].values())
    cost=0
    for m,q in r["blend"].items():
        rr=r["df"].loc[m]
        c=q*rr["Price_Rs_t"]/1000
        cost += c
        rows.append({
            "Material":m,"Group":GROUP_LABEL.get(rr["Group"],rr["Group"]),
            "kg/t":q,"% Burden":q/total*100 if total else 0,
            "Price ₹/t":rr["Price_Rs_t"],"Cost ₹/t":c
        })
    rows.append({"Material":"TOTAL","Group":"","kg/t":total,"% Burden":100,
                 "Price ₹/t":None,"Cost ₹/t":cost})
    return pd.DataFrame(rows)

def quality_ok(a):
    if not a: return False
    t=targets()
    return (
        opt.FE_LOWER-.01 <= a["Fe"] <= opt.FE_UPPER+.01 and
        a["SiO2"] <= t["SiO2_max"]+.01 and
        a["Al2O3"] <= t["Al2O3_max"]+.01 and
        a["Al2O3/SiO2"] <= t["Al2O3_SiO2_max"]+.005 and
        t["Basicity_min"]-.01 <= a["Basicity"] <= t["Basicity_max"]+.01 and
        t["MgO_min"]-.01 <= a["MgO"] <= t["MgO_max"]+.01 and
        t["CaO_min"]-.01 <= a["CaO"] <= t["CaO_max"]+.01
    )

def apply_primary_editor(ed):
    for _,r in ed.iterrows():
        m=r["Material"]
        st.session_state.df.loc[m,"Price_Rs_t"]=float(r["Price (₹/t)"])
        st.session_state.df.loc[m,"Available_Tonnes"]=float(r["RM Stock (t)"])
        st.session_state.df.loc[m,"Tech_Max"]=float(r["Tech Max (t/d)"])
        st.session_state.df.loc[m,"Fe"]=float(r["Fe"])
        st.session_state.df.loc[m,"SiO2"]=float(r["SiO₂"])
        st.session_state.df.loc[m,"Al2O3"]=float(r["Al₂O₃"])
        st.session_state.df.loc[m,"CaO"]=float(r["CaO"])
        st.session_state.df.loc[m,"MgO"]=float(r["MgO"])
        st.session_state.df.loc[m,"LOI"]=float(r["LOI"])
    st.session_state.changed=True

def primary_table():
    rows=[]
    for m in st.session_state.primary:
        r=st.session_state.df.loc[m]
        rows.append({
            "Material":m,"Group":GROUP_LABEL.get(r["Group"],r["Group"]),
            "Fe":r["Fe"],"SiO₂":r["SiO2"],"Al₂O₃":r["Al2O3"],
            "CaO":r["CaO"],"MgO":r["MgO"],"LOI":r["LOI"],
            "Price (₹/t)":r["Price_Rs_t"],"RM Stock (t)":r["Available_Tonnes"],
            "Tech Max (t/d)":r["Tech_Max"]
        })
    return pd.DataFrame(rows)

def primary_editor():
    ed=st.data_editor(
        primary_table(), hide_index=True, use_container_width=True,
        height=max(180,44*(len(st.session_state.primary)+1)),
        key="primary_master",
        disabled=["Material","Group"],
        column_config={
            "Fe":st.column_config.NumberColumn("Fe ✎",step=.01,format="%.2f"),
            "SiO₂":st.column_config.NumberColumn("SiO₂ ✎",step=.01,format="%.2f"),
            "Al₂O₃":st.column_config.NumberColumn("Al₂O₃ ✎",step=.01,format="%.2f"),
            "CaO":st.column_config.NumberColumn("CaO ✎",step=.01,format="%.2f"),
            "MgO":st.column_config.NumberColumn("MgO ✎",step=.01,format="%.2f"),
            "LOI":st.column_config.NumberColumn("LOI ✎",step=.01,format="%.2f"),
            "Price (₹/t)":st.column_config.NumberColumn("Price ₹/t ✎",step=1),
            "RM Stock (t)":st.column_config.NumberColumn("RM Stock t ✎",step=100),
            "Tech Max (t/d)":st.column_config.NumberColumn("Tech Max t/d ✎",step=1)
        }
    )
    apply_primary_editor(ed)

def alternative_editor():
    if not st.session_state.alts:
        st.info("No alternative ores loaded. Upload them below.")
        return
    rows=[]
    for m in st.session_state.alts:
        r=st.session_state.df.loc[m]
        rows.append({
            "Material":m,"Include in Mix":st.session_state.alt_on.get(m,False),
            "Fe":r.Fe,"SiO₂":r.SiO2,"Al₂O₃":r.Al2O3,"CaO":r.CaO,
            "MgO":r.MgO,"LOI":r.LOI,"Price (₹/t)":r.Price_Rs_t,
            "RM Stock (t)":r.Available_Tonnes,"Tech Max (t/d)":r.Tech_Max
        })
    ed=st.data_editor(
        pd.DataFrame(rows),hide_index=True,use_container_width=True,
        height=max(100,44*(len(rows)+1)),key="alt_master",
        disabled=["Material"],
        column_config={"Include in Mix":st.column_config.CheckboxColumn(
            "Include in Mix",help="ON = eligible, not forced."),
            "Fe":st.column_config.NumberColumn("Fe ✎",step=.01),
            "SiO₂":st.column_config.NumberColumn("SiO₂ ✎",step=.01),
            "Al₂O₃":st.column_config.NumberColumn("Al₂O₃ ✎",step=.01),
            "CaO":st.column_config.NumberColumn("CaO ✎",step=.01),
            "MgO":st.column_config.NumberColumn("MgO ✎",step=.01),
            "LOI":st.column_config.NumberColumn("LOI ✎",step=.01),
            "Price (₹/t)":st.column_config.NumberColumn("Price ₹/t ✎",step=1),
            "RM Stock (t)":st.column_config.NumberColumn("RM Stock t ✎",step=100),
            "Tech Max (t/d)":st.column_config.NumberColumn("Tech Max t/d ✎",step=1)})
    for _,r in ed.iterrows():
        m=r.Material
        st.session_state.alt_on[m]=bool(r["Include in Mix"])
        for a,b in [("Fe","Fe"),("SiO₂","SiO2"),("Al₂O₃","Al2O3"),("CaO","CaO"),("MgO","MgO"),("LOI","LOI")]:
            st.session_state.df.loc[m,b]=float(r[a])
        st.session_state.df.loc[m,"Price_Rs_t"]=float(r["Price (₹/t)"])
        st.session_state.df.loc[m,"Available_Tonnes"]=float(r["RM Stock (t)"])
        st.session_state.df.loc[m,"Tech_Max"]=float(r["Tech Max (t/d)"])
    st.session_state.changed=True

def donuts():
    r=st.session_state.result
    if not r or not r["blend"]: return
    bd=breakdown()
    base=bd[bd.Material!="TOTAL"]
    burden={g:base.loc[base.Group==GROUP_LABEL[g],"kg/t"].sum() for g in GROUP_LABEL}
    cost={g:base.loc[base.Group==GROUP_LABEL[g],"Cost ₹/t"].sum() for g in GROUP_LABEL}
    c1,c2=st.columns(2)
    for col,data,title,unit in [(c1,burden,"BURDEN COMPOSITION","kg/t"),(c2,cost,"COST COMPOSITION","₹/t")]:
        with col:
            fig=px.pie(pd.DataFrame({"Group":list(data.keys()),"Value":list(data.values())}),
                       names="Group",values="Value",hole=.68)
            fig.update_layout(height=330,margin=dict(l=5,r=5,t=5,b=5),
                              paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                              font=dict(color="#dfe8ed",size=10))
            fig.update_traces(textinfo="percent")
            center=sum(data.values())
            fig.add_annotation(text=f"<b>{center:,.1f}</b><br>{unit}",x=.5,y=.5,showarrow=False)
            st.markdown(f'<div class="panel"><div class="panel-title">{title}</div>',unsafe_allow_html=True)
            st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False})
            st.markdown("</div>",unsafe_allow_html=True)

def dashboard():
    st.markdown('<div class="hero"><div class="hero-title">SINTER BURDEN CONTROL</div><div class="hero-sub">v24.0 optimization engine • editable master • contingency alternative ores</div></div>',unsafe_allow_html=True)

    st.markdown('<div class="section">MASTER EXCEL</div>',unsafe_allow_html=True)
    c1,c2,c3=st.columns([2.3,1,1.2])
    with c1:
        f=st.file_uploader("Upload master Excel",type=["xlsx"],key="master_upload",label_visibility="collapsed")
    with c2:
        if f and st.button("LOAD MASTER",type="primary",use_container_width=True):
            try:
                df=load_master(f)
                st.session_state.df=df
                st.session_state.primary=list(df.index)
                st.session_state.alts=[]
                st.session_state.alt_on={}
                st.session_state.source=f.name
                st.session_state.result=None
                st.session_state.changed=True
                st.rerun()
            except Exception as e: st.error(str(e))
    with c3:
        st.markdown(f'<div class="notice">ACTIVE<br><b>{st.session_state.source}</b></div>',unsafe_allow_html=True)

    st.markdown('<div class="section">RUN CONTROLS</div>',unsafe_allow_html=True)
    c1,c2,c3,c4=st.columns([1.1,1,1.2,2.1])
    with c1:
        st.session_state.production=st.number_input("Production (t)",min_value=1.,value=float(st.session_state.production),step=100.)
    with c2:
        if st.button("RUN OPTIMIZER",type="primary",use_container_width=True):
            with st.spinner("Running v24.0 optimizer..."):
                run()
            st.rerun()
    with c3:
        if st.button("CLEAR RESULT",use_container_width=True):
            st.session_state.result=None; st.rerun()
    with c4:
        msg="Inputs changed — run optimizer." if st.session_state.changed else "Working inputs synchronized with latest result."
        st.markdown(f'<div class="notice {"warn" if st.session_state.changed else "good"}">{msg}</div>',unsafe_allow_html=True)

    r=st.session_state.result
    st.markdown('<div class="section">KPI BOARD</div>',unsafe_allow_html=True)
    if r and r["achieved"]:
        a=r["achieved"]; bd=breakdown()
        cost=float(bd["Cost ₹/t"].sum()); total=float(bd["kg/t"].sum())
        altused=[m for m in st.session_state.alts if r["blend"].get(m,0)>0]
        cards=[
            ("OPTIMIZED COST",f"₹{cost:,.2f}/t","Material cost"),
            ("TOTAL BURDEN",f"{total:,.1f} kg/t","Raw burden"),
            ("Fe",f"{a['Fe']:.2f}%","54.0 ± 0.3% hard"),
            ("QUALITY","PASS" if quality_ok(a) else "REVIEW","Backend targets"),
            ("ALT ORE","USED" if altused else "NOT USED",", ".join(altused) if altused else "Contingency"),
            ("RUN",f"#{st.session_state.run_no}",r["status"])
        ]
    else:
        cards=[("OPTIMIZED COST","—","Run optimizer"),("TOTAL BURDEN","—","Run optimizer"),
               ("Fe","—","54.0 ± 0.3% hard"),("QUALITY","READY","Awaiting run"),
               ("ALT ORE","OFF","User controlled"),("RUN","#0","No result")]
    cols=st.columns(6)
    for col,(lab,val,sub) in zip(cols,cards):
        col.markdown(f'<div class="kpi"><div class="kpi-label">{lab}</div><div class="kpi-value">{val}</div><div class="kpi-sub">{sub}</div></div>',unsafe_allow_html=True)

    # Full-width editable chemistry and commercial data.
    st.markdown('<div class="section">RAW MATERIAL CHEMISTRY + COMMERCIAL MASTER — EDITABLE</div>',unsafe_allow_html=True)
    primary_editor()

    # Alternative workspace directly below master.
    st.markdown('<div class="section">ALTERNATIVE ORES — CONTINGENCY ONLY</div>',unsafe_allow_html=True)
    a,b=st.columns([2.2,1])
    with a:
        af=st.file_uploader("Upload alternative ore Excel",type=["xlsx"],key="alt_upload",label_visibility="collapsed")
        st.markdown('<div class="small">Same master schema. Every uploaded row is treated as Iron_ore. ON makes it eligible; it does not force usage.</div>',unsafe_allow_html=True)
        if af and st.button("ADD ALTERNATIVE ORES",type="primary",use_container_width=True):
            try:
                ad=add_alt_from_excel(af)
                for m,row in ad.iterrows():
                    name=m
                    if name in st.session_state.df.index:
                        raise ValueError(f"Material already exists: {name}")
                    st.session_state.df.loc[name]=row
                    st.session_state.alts.append(name)
                    st.session_state.alt_on[name]=False
                st.session_state.changed=True
                st.rerun()
            except Exception as e: st.error(str(e))
    with b:
        st.markdown('<div class="notice alt"><b>RULE</b><br>OFF = excluded completely.<br>ON = eligible only.<br>The optimizer decides whether it is economical/chemically useful.</div>',unsafe_allow_html=True)
    alternative_editor()

    # Requested adjacent tables.
    st.markdown('<div class="section">RAW MATERIAL INPUTS ↔ OPTIMIZED OUTPUT</div>',unsafe_allow_html=True)
    l,rcol=st.columns(2)
    with l:
        st.markdown('<div class="panel"><div class="panel-title">RAW MATERIAL INPUTS</div>',unsafe_allow_html=True)
        st.dataframe(primary_table()[["Material","Group","Price (₹/t)","RM Stock (t)","Tech Max (t/d)"]],hide_index=True,use_container_width=True,height=max(180,43*(len(st.session_state.primary)+1)))
        st.markdown('</div>',unsafe_allow_html=True)
    with rcol:
        st.markdown('<div class="panel"><div class="panel-title">BURDEN COMPOSITION + COST</div>',unsafe_allow_html=True)
        bd=breakdown()
        if bd.empty: st.info("Run optimizer to generate output.")
        else: st.dataframe(bd.round(2),hide_index=True,use_container_width=True,height=max(180,43*(len(bd)+1)))
        st.markdown('</div>',unsafe_allow_html=True)

    st.markdown('<div class="section">ACHIEVED CHEMISTRY</div>',unsafe_allow_html=True)
    if r and r["achieved"]:
        a=r["achieved"]; t=targets()
        vals=[
            ("Fe",a["Fe"],f"{opt.FE_LOWER:.1f}–{opt.FE_UPPER:.1f}%"),
            ("SiO₂",a["SiO2"],f"≤ {t['SiO2_max']}%"),
            ("Al₂O₃",a["Al2O3"],f"≤ {t['Al2O3_max']}%"),
            ("Al₂O₃/SiO₂",a["Al2O3/SiO2"],f"≤ {t['Al2O3_SiO2_max']}"),
            ("Basicity",a["Basicity"],f"{t['Basicity_min']}–{t['Basicity_max']}"),
            ("MgO",a["MgO"],f"{t['MgO_min']}–{t['MgO_max']}%"),
            ("CaO",a["CaO"],f"{t['CaO_min']}–{t['CaO_max']}%"),
        ]
        cols=st.columns(7)
        for col,(lab,val,target) in zip(cols,vals):
            col.markdown(f'<div class="kpi"><div class="kpi-label">{lab}</div><div class="kpi-value">{val:.3f}</div><div class="kpi-sub">{target}</div></div>',unsafe_allow_html=True)
    else:
        st.info("Achieved chemistry appears after optimization.")

    st.markdown('<div class="section">COMPOSITION</div>',unsafe_allow_html=True)
    donuts()

    if r and r["diagnostics"]:
        with st.expander("Backend diagnostics"):
            for x in r["diagnostics"]: st.write(x)

# ------------------------- NAV -------------------------
with st.sidebar:
    st.markdown("### SINTER CONTROL")
    st.caption("v24.0 decision-support dashboard")
    pages=["Dashboard","Optimization Results","Alternative Ores","What-If / Risk","Manual Burden","Reports"]
    for p in pages:
        if st.button(p,use_container_width=True,key="nav_"+p):
            st.session_state.page=p
            st.rerun()
    st.divider()
    st.caption(f"Primary: {len(st.session_state.primary)}")
    st.caption(f"Alternative: {len(st.session_state.alts)}")
    st.caption(f"Enabled: {sum(st.session_state.alt_on.values())}")

if st.session_state.page=="Dashboard":
    dashboard()
elif st.session_state.page=="Optimization Results":
    st.title("Optimization Results")
    if st.session_state.result and st.session_state.result["blend"]:
        st.dataframe(breakdown().round(2),hide_index=True,use_container_width=True)
    else: st.info("Run optimizer first.")
elif st.session_state.page=="Alternative Ores":
    st.title("Alternative Ores")
    st.info("Use the Dashboard workspace to upload and edit alternative ores.")
    alternative_editor()
elif st.session_state.page=="What-If / Risk":
    st.title("What-If / Risk")
    r=st.session_state.result
    if not r: st.info("Run optimizer first.")
    else:
        st.write("Use the backend's what_if_analysis() for shortage scenarios.")
        if st.button("RUN SHORTAGE SCENARIOS",type="primary"):
            try:
                # Current v24 backend exposes the scenario analysis in the notebook UI,
                # so this page is intentionally a diagnostic placeholder until that
                # routine is exported as a clean callable.
                st.warning("The v24 backend contains scenario logic, but it is embedded in the notebook UI rather than exposed as a standalone function.")
            except Exception as e: st.error(str(e))
elif st.session_state.page=="Manual Burden":
    st.title("Manual Burden Control")
    st.info("Manual redistribution remains available in the v24 backend; the Streamlit interface will be added after the core optimizer is validated.")
elif st.session_state.page=="Reports":
    st.title("Reports")
    if st.session_state.result and st.session_state.result["blend"]:
        bd=breakdown()
        st.dataframe(bd.round(2),hide_index=True,use_container_width=True)
        st.download_button("DOWNLOAD CSV",bd.to_csv(index=False).encode(),"sinter_optimization.csv","text/csv")
    else: st.info("Run optimizer first.")
