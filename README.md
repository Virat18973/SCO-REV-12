# Sinter Burden Control — v24.0 Final Dashboard

This package uses the newly uploaded v24.0 backend as `optimizer.py`.

Run:
    pip install -r requirements.txt
    streamlit run app.py

Master Excel columns:
Material, Group, Fe, SiO2, Al2O3, CaO, MgO, LOI,
Tech_Min, Tech_Max, Available_Tonnes, Price_Rs_t

Primary chemistry and commercial inputs are editable in the dashboard.
Alternative ores can be uploaded through the same schema, are treated as Iron_ore,
and remain excluded until Include in Mix is turned ON.

## Runtime fix

The backend is packaged as a normal Python module. The notebook-only import
layer has been restored with pandas, NumPy, PuLP and BytesIO, and the target
dictionary is exposed for the Streamlit application.
